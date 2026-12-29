// src/models/museglimmer/safetensors_load.cpp - GPU upload wiring for direct HF NVFP4 museglimmer checkpoints.
#include "models/museglimmer/safetensors_load.hpp"

#include "models/museglimmer/safetensors_layout.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

namespace nvfp4p = basalt::kernels::nvfp4p;
using basalt::core::LoadItem;
using basalt::core::LoadPlan;
using basalt::core::SafetensorsDir;
using basalt::core::SafetensorsLoadBatch;
using basalt::core::ShardTensor;
using basalt::core::StDtype;

bool queue_scalar_f32(const SafetensorsDir& dir, const std::string& hf_name, int device,
                      LoadPlan& reads, const DevAllocFn& alloc_fn, const float*& out_dev, std::string& err) {
    const ShardTensor* st = dir.find_raw(hf_name);
    if (!st || st->shard_idx < 0 || (size_t) st->shard_idx >= dir.shard_paths().size() ||
        st->dtype != StDtype::F32 || st->nbytes != 4ull) {
        err = "museglimmer: scalar '" + hf_name + "' missing or not F32[1]";
        return false;
    }
    void* p = alloc_fn(4ull);
    if (!p) {
        err = "out of device memory loading " + hf_name;
        return false;
    }
    LoadItem it;
    it.file = reads.file(dir.shard_paths()[(size_t) st->shard_idx]);
    it.off = st->data_offset;
    it.bytes = 4ull;
    it.dev = p;
    it.device = device;
    reads.add(it);
    out_dev = static_cast<const float*>(p);
    return true;
}

bool queue_nvfp4_mat(const SafetensorsDir& dir, const std::string& log_name,
                     const std::vector<std::string>& hf_bases, const std::vector<int64_t>& part_rows,
                     int64_t padded_rows, int64_t K, int device, LoadPlan& reads, SafetensorsLoadBatch& batch,
                     const DevAllocFn& alloc_fn, Mat& out_mat, uint64_t& weight_bytes, std::string& err) {
    if (hf_bases.empty() || hf_bases.size() != part_rows.size() || !nvfp4p::fits(padded_rows, K)) {
        err = "museglimmer: invalid NVFP4 matrix plan for " + log_name;
        return false;
    }
    int64_t logical_rows = 0;
    float s2_ref = 0.0f;
    for (size_t i = 0; i < hf_bases.size(); ++i) {
        const std::string& base = hf_bases[i];
        const int64_t r = part_rows[i];
        logical_rows += r;
        const ShardTensor* rw = dir.find_raw(base + ".weight");
        const ShardTensor* rs = dir.find_raw(base + ".weight_scale");
        if (!rw || rw->shard_idx < 0 || rw->dtype != StDtype::U8 || rw->shape.size() != 2 ||
            (int64_t) rw->shape[0] != r || (int64_t) rw->shape[1] != K / 2 ||
            rw->nbytes != (uint64_t) r * (uint64_t) (K / 2)) {
            err = "museglimmer: '" + base + ".weight' missing or wrong NVFP4 E2M1 shape";
            return false;
        }
        if (!rs || rs->shard_idx < 0 || rs->dtype != StDtype::F8_E4M3 || rs->shape.size() != 2 ||
            (int64_t) rs->shape[0] != r || (int64_t) rs->shape[1] != K / 16 ||
            rs->nbytes != (uint64_t) r * (uint64_t) (K / 16)) {
            err = "museglimmer: '" + base + ".weight_scale' missing or wrong UE4M3 shape";
            return false;
        }
        float s2 = 0.0f;
        if (!dir.read_raw_scalar_f32(base + ".weight_scale_2", s2, err)) return false;
        if (!std::isfinite(s2) || s2 <= 0.0f) {
            err = "museglimmer: '" + base + ".weight_scale_2' must be finite and positive";
            return false;
        }
        if (i == 0) s2_ref = s2;
        else if (s2 != s2_ref) {
            err = "museglimmer: " + log_name + " has mismatched weight_scale_2 across stacked projections";
            return false;
        }
    }
    if (logical_rows > padded_rows) {
        err = "museglimmer: " + log_name + " logical rows exceed padded rows";
        return false;
    }

    const uint64_t total_bytes = (uint64_t) nvfp4p::bytes(padded_rows, K);
    void* dev_buf = alloc_fn(total_bytes);
    if (!dev_buf) {
        err = "out of device memory loading " + log_name;
        return false;
    }

    // Fast lane: stream contiguous E2M1 code planes directly from shards into [0, logical_rows * K / 2).
    uint64_t code_off = 0;
    for (size_t i = 0; i < hf_bases.size(); ++i) {
        const ShardTensor* rw = dir.find_raw(hf_bases[i] + ".weight");
        LoadItem it;
        it.file = reads.file(dir.shard_paths()[(size_t) rw->shard_idx]);
        it.off = rw->data_offset;
        it.bytes = rw->nbytes;
        it.dev = static_cast<uint8_t*>(dev_buf) + code_off;
        it.device = device;
        reads.add(it);
        code_off += rw->nbytes;
    }
    if (padded_rows > logical_rows) {
        const uint64_t pad_bytes = (uint64_t) (padded_rows - logical_rows) * (uint64_t) (K / 2);
        batch.add_zero_fill(static_cast<uint8_t*>(dev_buf) + code_off, pad_bytes, device);
    }

    // Transform lane: validate UE4M3 scales, zero-pad to padded_rows, tile into 128x4 blocks, upload to scale plane.
    void* scale_dst = static_cast<uint8_t*>(dev_buf) + nvfp4p::scale_offset(padded_rows, K);
    const uint64_t scale_bytes = (uint64_t) padded_rows * (uint64_t) (K / 16);
    const SafetensorsDir* dir_ptr = &dir;
    batch.add_transform(scale_dst, scale_bytes, device,
                        [dir_ptr, hf_bases, part_rows, K, padded_rows](uint8_t* out, std::string& e) -> bool {
                            float s2_unused = 0.0f;
                            return build_nvfp4_tiled_scales(*dir_ptr, hf_bases, part_rows, K, padded_rows,
                                                            out, s2_unused, e);
                        });

    const float* scale_dev = nullptr;
    if (!queue_scalar_f32(dir, hf_bases[0] + ".weight_scale_2", device, reads, alloc_fn, scale_dev, err)) return false;

    out_mat.w = static_cast<const uint8_t*>(dev_buf);
    out_mat.scale = scale_dev;
    out_mat.rows = padded_rows;
    out_mat.K = K;
    weight_bytes += total_bytes;
    return true;
}

}  // namespace

bool plan_st_globals(const SafetensorsDir& dir, const Geometry& g, int device,
                     LoadPlan& reads, const DevAllocFn& alloc_fn,
                     Mat& embd, Mat& head, uint64_t& weight_bytes, std::string& err) {
    const int64_t E = g.n_embd, Vr = g.vocab_rows();
    const std::string& p = dir.layer_prefix();
    SafetensorsLoadBatch global_batch("museglimmer-global");
    if (!queue_nvfp4_mat(dir, "token_embd", {p + "embed_tokens"}, {g.n_vocab}, Vr, E, device,
                         reads, global_batch, alloc_fn, embd, weight_bytes, err))
        return false;
    if (!queue_nvfp4_mat(dir, "output", {"lm_head"}, {g.n_vocab}, Vr, E, device,
                         reads, global_batch, alloc_fn, head, weight_bytes, err))
        return false;
    global_batch.attach(reads);
    return true;
}

bool plan_st_layer(const SafetensorsDir& dir, const Geometry& g, int layer_idx, int device,
                   LoadPlan& layer_reads, SafetensorsLoadBatch& layer_batch,
                   const DevAllocFn& alloc_fn, LayerWeights& w, uint64_t& weight_bytes, std::string& err) {
    const int64_t E = g.n_embd, FF = g.n_ff;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const std::string lp = dir.layer_prefix() + "layers." + std::to_string(layer_idx) + ".";
    const std::string b = "blk." + std::to_string(layer_idx) + ".";

    const std::vector<std::string> qgkv_bases = {
        lp + "self_attn.q_proj",
        lp + "self_attn.gate_proj",
        lp + "self_attn.k_proj",
        lp + "self_attn.v_proj",
    };
    if (!queue_nvfp4_mat(dir, b + "attn_qgkv", qgkv_bases, {qd, qd, kd, kd}, 2 * qd + 2 * kd, E, device,
                         layer_reads, layer_batch, alloc_fn, w.qgkv, weight_bytes, err) ||
        !queue_nvfp4_mat(dir, b + "attn_output", {lp + "self_attn.o_proj"}, {E}, E, qd, device,
                         layer_reads, layer_batch, alloc_fn, w.o, weight_bytes, err) ||
        !queue_nvfp4_mat(dir, b + "ffn_gate", {lp + "mlp.gate_proj"}, {FF}, FF, E, device,
                         layer_reads, layer_batch, alloc_fn, w.gate, weight_bytes, err) ||
        !queue_nvfp4_mat(dir, b + "ffn_up", {lp + "mlp.up_proj"}, {FF}, FF, E, device,
                         layer_reads, layer_batch, alloc_fn, w.up, weight_bytes, err) ||
        !queue_nvfp4_mat(dir, b + "ffn_down", {lp + "mlp.down_proj"}, {E}, E, FF, device,
                         layer_reads, layer_batch, alloc_fn, w.down, weight_bytes, err)) {
        return false;
    }

    float gate_up_in = 0.0f, down_in = 0.0f;
    if (!validate_layer_mlp_scales(dir, lp, gate_up_in, down_in, err)) return false;
    if (!queue_scalar_f32(dir, lp + "mlp.gate_proj.input_scale", device, layer_reads, alloc_fn, w.in_gate_up, err) ||
        !queue_scalar_f32(dir, lp + "mlp.down_proj.input_scale", device, layer_reads, alloc_fn, w.in_down, err)) {
        return false;
    }
    return true;
}

}  // namespace basalt::models::museglimmer
