// src/models/inkling2/safetensors_load.cpp - GPU upload & non-ExpertTier expert repack wiring for direct HF inkling2.
#include "models/inkling2/safetensors_load.hpp"

#include "models/inkling2/safetensors_layout.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

using basalt::core::Conv;
using basalt::core::LoadItem;
using basalt::core::LoadPlan;
using basalt::core::PeerExperts;
using basalt::core::RepackExpertSpec;
using basalt::core::SafetensorsDir;
using basalt::core::SafetensorsExpertSource;
using basalt::core::SafetensorsLoadBatch;
using basalt::core::ShardTensor;
using basalt::core::StDtype;

bool open_st_inkling_experts(const SafetensorsDir& dir, const Geometry& g,
                             std::unique_ptr<SafetensorsExpertSource>& out, std::string& err) {
    std::vector<std::vector<RepackExpertSpec>> specs;
    if (!build_st_expert_specs(dir, g.n_layers, g.n_expert, g.n_embd, g.n_ff_exp, specs, err)) return false;
    auto src = std::make_unique<SafetensorsExpertSource>();
    if (!src->open_repacked(dir, g.n_embd, g.n_ff_exp, specs, err)) return false;
    out = std::move(src);
    return true;
}

bool queue_st_bf16(const SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                   uint64_t expected_elems, uint8_t* dev_dst, uint8_t* host_dst, int device,
                   Conv conv, LoadPlan& reads, std::string& err) {
    const std::string hf = hf_tensor_name(dir, g.n_layers, g.swa, gguf_name);
    const ShardTensor* st = hf.empty() ? nullptr : dir.find_raw(hf);
    if (!st || st->shard_idx < 0 || (size_t) st->shard_idx >= dir.shard_paths().size() ||
        st->dtype != StDtype::BF16) {
        err = "inkling2: BF16 tensor '" + gguf_name + "' (" + hf + ") missing or wrong dtype";
        return false;
    }
    const uint64_t want_bytes = expected_elems * 2ull;
    const bool is_vocab = (gguf_name == "token_embd.weight" || gguf_name == "output.weight");
    if (is_vocab) {
        if (st->shape.size() != 2 || (int64_t) st->shape[1] != g.n_embd ||
            (int64_t) st->shape[0] < g.n_vocab || st->nbytes < want_bytes) {
            err = "inkling2: vocab tensor '" + hf + "' shape smaller than unpadded_vocab_size";
            return false;
        }
    } else if (st->nbytes != want_bytes) {
        err = "inkling2: BF16 tensor '" + hf + "' byte size mismatch";
        return false;
    }
    LoadItem it;
    it.file = reads.file(dir.shard_paths()[(size_t) st->shard_idx]);
    it.off = st->data_offset;
    it.bytes = want_bytes;
    it.dev = dev_dst;
    it.host = host_dst;
    it.device = device;
    it.conv = conv;
    reads.add(it);
    return true;
}

bool queue_st_proj_slice(const SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                         uint64_t elems, uint8_t* q8_dst, uint8_t* bf16_dst, int device,
                         LoadPlan& reads, std::string& err) {
    if (!queue_st_bf16(dir, g, gguf_name, elems, q8_dst, nullptr, device, Conv::Bf16ToQ8_0, reads, err)) return false;
    return !bf16_dst || queue_st_bf16(dir, g, gguf_name, elems, bf16_dst, nullptr, device, Conv::Copy, reads, err);
}

bool queue_st_f32(const SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                  uint64_t expected_floats, float* dev_dst, int device,
                  SafetensorsLoadBatch& batch, std::string& err) {
    if (!dev_dst || expected_floats == 0) {
        err = "inkling2: invalid F32 upload target for " + gguf_name;
        return false;
    }
    const SafetensorsDir* dir_ptr = &dir;
    const std::vector<bool> swa = g.swa;
    const int ls = g.loop_start, le = g.loop_end, h = g.n_embd, ck = g.conv;
    batch.add_transform(dev_dst, expected_floats * 4ull, device,
                        [dir_ptr, swa, ls, le, h, ck, gguf_name, expected_floats](uint8_t* out, std::string& e) -> bool {
                            return read_st_f32_tensor(*dir_ptr, swa, ls, le, h, ck, gguf_name, expected_floats,
                                                      reinterpret_cast<float*>(out), e);
                        });
    return true;
}

bool queue_st_inkling_experts(const SafetensorsExpertSource& src, const Geometry& g,
                              const std::vector<LayerWeights>& layers, const SpillPlan& spill,
                              PeerExperts* peer, const std::vector<int32_t>& peer_slot,
                              const std::vector<uint8_t*>& spill_arena,
                              const std::function<int(int)>& card_device_of_layer, int main_device,
                              LoadPlan& reads, std::string& err) {
    auto resolve = [&](int l, int e, uint8_t*& host_dst, uint8_t*& dev_dst, int& dev_id) {
        host_dst = nullptr;
        dev_dst = nullptr;
        dev_id = main_device;
        const LayerWeights& w = layers[(size_t) l];
        const bool spilled_layer = !spill.slot.empty() && !spill.slot[(size_t) l].empty();
        if (!spilled_layer) {
            dev_dst = w.experts + (uint64_t) e * w.expert_stride;
            dev_id = card_device_of_layer(l);
            return;
        }
        const int keep = g.n_expert - spill.n_spill[(size_t) l];
        const int s = spill.slot[(size_t) l][(size_t) e];
        if (s < keep) {
            dev_dst = w.experts + (uint64_t) s * w.expert_stride;
            dev_id = main_device;
            return;
        }
        const size_t pair = (size_t) l * (size_t) g.n_expert + (size_t) e;
        if (peer && pair < peer_slot.size() && peer_slot[pair] >= 0) {
            dev_dst = peer->slot_ptr(peer_slot[pair]);
            dev_id = peer->device();
            return;
        }
        host_dst = spill_arena[(size_t) l] + (uint64_t) (s - keep) * w.expert_stride;
    };
    return src.queue_tier_experts(g.n_layers, g.n_expert, resolve, reads, err);
}

}  // namespace basalt::models::inkling2
