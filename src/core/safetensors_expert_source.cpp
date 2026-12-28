// src/core/safetensors_expert_source.cpp - per-expert SliceSpec[2..6] source over raw HF .safetensors shards.
#include "basalt/core/safetensors_expert_source.hpp"

#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

namespace basalt::core {

namespace {

size_t float_dtype_bytes(StDtype dt) {
    if (dt == StDtype::F32) return 4;
    if (dt == StDtype::BF16 || dt == StDtype::F16) return 2;
    return 0;
}

uint64_t shape_numel(const SmallShape& s) {
    uint64_t n = 1;
    for (uint64_t d : s) {
        if (d == 0 || d > std::numeric_limits<uint64_t>::max() / n) return 0;
        n *= d;
    }
    return n;
}

float f16_bits_to_f32(uint16_t b) {
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    if (e == 0 && m != 0) {
        const float v = std::ldexp((float) m, -24);
        return s ? -v : v;
    }
    const uint32_t u = s | (e == 0 ? 0u : e == 31 ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

struct ScaleReq {
    uint64_t off;
    uint32_t li, ei;
    int shard_idx;
    StDtype dt;
    uint8_t role, recip;
};

bool read_nvfp4_scales_batch(const SafetensorsDir& dir, const std::vector<LayerExpertsMeta>& layers,
                             std::vector<std::vector<ExpertEntry>>& entries, int n_layers, int li_begin, int li_end,
                             const std::string& lp, std::string& err) {
    static constexpr const char* kRoles[3] = {"gate_proj", "up_proj", "down_proj"};
    const auto& shards = dir.shard_paths();
    size_t est = 0;
    for (int li = li_begin; li < li_end; ++li) {
        if (layers[(size_t) li].kind == ExpertLayoutKind::Nvfp4Split6) est += entries[(size_t) li].size() * 3;
    }
    std::vector<ScaleReq> reqs;
    reqs.reserve(est);
    std::string key;
    key.reserve(128);
    for (int li = li_begin; li < li_end; ++li) {
        if (layers[(size_t) li].kind != ExpertLayoutKind::Nvfp4Split6) continue;
        key.clear();
        if (li == n_layers) {
            key.append("mtp.layers.0.mlp.experts.");
        } else {
            key.append(lp);
            key.append("layers.");
            key.append(std::to_string(li));
            key.append(".mlp.experts.");
        }
        const size_t lbase_len = key.size();
        for (size_t ei = 0; ei < entries[(size_t) li].size(); ++ei) {
            key.resize(lbase_len);
            key.append(std::to_string(ei));
            key.push_back('.');
            const size_t ebase_len = key.size();
            for (uint8_t m = 0; m < 3; ++m) {
                key.resize(ebase_len);
                key.append(kRoles[m]);
                const size_t rbase_len = key.size();
                key.append(".weight_scale_2");
                const ShardTensor* st = dir.find_raw(key);
                uint8_t recip = 0;
                if (!st) {
                    key.resize(rbase_len);
                    key.append(".weight_global_scale");
                    st = dir.find_raw(key);
                    recip = 1;
                }
                if (!st) continue;
                const size_t db = float_dtype_bytes(st->dtype);
                if (st->shard_idx < 0 || (size_t) st->shard_idx >= shards.size() || db == 0 ||
                    shape_numel(st->shape) != 1ull || st->nbytes != db) {
                    err = "safetensors_expert_source: invalid NVFP4 scalar scale '" + key + "'";
                    return false;
                }
                reqs.push_back({st->data_offset, (uint32_t) li, (uint32_t) ei, st->shard_idx, st->dtype, m, recip});
            }
        }
    }
    std::sort(reqs.begin(), reqs.end(), [](const ScaleReq& a, const ScaleReq& b) {
        return a.shard_idx < b.shard_idx || (a.shard_idx == b.shard_idx && a.off < b.off);
    });
    int cur_shard = -1, cur_fd = -1;
    struct FdGuard { int& fd; ~FdGuard() { if (fd >= 0) platform::close_fd(fd); } } guard{cur_fd};
    for (const ScaleReq& r : reqs) {
        if (r.shard_idx != cur_shard) {
            if (cur_fd >= 0) {
                platform::close_fd(cur_fd);
                cur_fd = -1;
            }
            cur_fd = platform::open_fd_utf8(shards[(size_t) r.shard_idx]);
            if (cur_fd < 0) {
                err = "cannot open shard " + shards[(size_t) r.shard_idx];
                return false;
            }
            cur_shard = r.shard_idx;
        }
        const size_t db = float_dtype_bytes(r.dt);
        uint8_t buf[4]{};
        if (!platform::pread_all(cur_fd, buf, db, r.off)) {
            err = "short read on expert scale";
            return false;
        }
        float v = 1.0f;
        if (r.dt == StDtype::F32) {
            std::memcpy(&v, buf, 4);
        } else {
            uint16_t b = 0;
            std::memcpy(&b, buf, 2);
            v = (r.dt == StDtype::BF16) ? bf16_bits_to_f32(b) : f16_bits_to_f32(b);
        }
        entries[(size_t) r.li][(size_t) r.ei].ws2[r.role] =
            r.recip ? (v != 0.0f ? (float) (1.0 / (double) v) : 0.0f) : v;
    }
    return true;
}

}  // namespace

void mask_variable_expert_logits(float* logits, int ld, int n_tokens, int e_max, int e_layer) {
    if (!logits || e_layer >= e_max || n_tokens <= 0) return;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const int lo = std::max(0, e_layer);
    for (int t = 0; t < n_tokens; ++t) {
        float* row = logits + (size_t) t * (size_t) ld;
        for (int e = lo; e < e_max; ++e) row[e] = neg_inf;
    }
}

bool SafetensorsExpertSource::open(const SafetensorsDir& dir, std::string& err) {
    auto reset_state = [&]() {
        mapped_override_ = -1;
        dir_ = nullptr;
        n_layers_ = max_experts_ = hidden_ = ff_ = 0;
        has_mtp_experts_ = false;
        layers_.clear();
        entries_.clear();
    };
    reset_state();
    dir_ = &dir;
    n_layers_ = dir.n_layers();
    max_experts_ = dir.n_experts();
    hidden_ = dir.n_embd();
    ff_ = dir.moe_ff();
    if (n_layers_ <= 0 || max_experts_ <= 0 || hidden_ <= 0 || ff_ <= 0) {
        reset_state();
        err = "safetensors_expert_source: model has no routed experts";
        return false;
    }
    const std::string& lp = dir.layer_prefix();
    for (int l = 0; l < n_layers_; ++l) {
        if (!index_layer(dir, l, lp + "layers." + std::to_string(l) + ".", false, err)) {
            reset_state();
            return false;
        }
    }
    if (!dir.metadata_only() &&
        !read_nvfp4_scales_batch(dir, layers_, entries_, n_layers_, 0, n_layers_, lp, err)) {
        reset_state();
        return false;
    }
    if (dir.has_mtp()) {
        std::string mtp_err;
        if (index_layer(dir, n_layers_, "mtp.layers.0.", true, mtp_err)) {
            if (!dir.metadata_only() &&
                !read_nvfp4_scales_batch(dir, layers_, entries_, n_layers_, n_layers_, n_layers_ + 1, lp, mtp_err)) {
                layers_.resize((size_t) n_layers_);
                entries_.resize((size_t) n_layers_);
            } else {
                has_mtp_experts_ = true;
            }
        }
    }
    return true;
}

bool SafetensorsExpertSource::index_layer(const SafetensorsDir& dir, int layer_id, const std::string& prefix,
                                          bool is_mtp, std::string& err) {
    const std::string fused_gu = prefix + "mlp.experts.gate_up_proj";
    const std::string fused_dn = prefix + "mlp.experts.down_proj";
    const ShardTensor* r_fgu = dir.find_raw(fused_gu);
    const ShardTensor* r_fdn = dir.find_raw(fused_dn);

    LayerExpertsMeta meta;
    meta.layer_id = layer_id;
    meta.is_mtp = is_mtp;
    std::vector<ExpertEntry> list;

    if (r_fgu && r_fdn) {
        // 3D-fused BF16 experts: gate_up_proj [E, 2*I, H] (or [E, H, 2*I]) & down_proj [E, H, I] (or [E, I, H])
        const uint64_t raw_el = (!r_fgu->shape.empty() && r_fgu->shape[0] > 0) ? r_fgu->shape[0] : (uint64_t) max_experts_;
        if (raw_el == 0 || raw_el > (uint64_t) std::numeric_limits<int>::max()) {
            err = "safetensors_expert_source: invalid fused expert count at " + prefix; return false;
        }
        const int el = (int) raw_el;
        const uint64_t dn_b = (uint64_t) hidden_ * (uint64_t) ff_ * 2ull;
        const uint64_t gu_b = 2ull * dn_b;
        if (!dir.metadata_only() && (gu_b == 0 || raw_el > std::numeric_limits<uint64_t>::max() / gu_b ||
                                     r_fdn->nbytes != raw_el * dn_b || r_fgu->nbytes != raw_el * gu_b)) {
            err = "safetensors_expert_source: fused expert byte size mismatch at " + prefix; return false;
        }
        meta.n_experts = el;
        meta.kind = ExpertLayoutKind::Bf16Fused2;
        meta.dtype = r_fgu->dtype != StDtype::Unknown ? r_fgu->dtype : StDtype::BF16;
        const bool fgu_t = r_fgu->shape.size() == 3 && r_fgu->shape[1] == (uint64_t) hidden_ && r_fgu->shape[2] == 2ull * (uint64_t) ff_;
        const bool fdn_t = r_fdn->shape.size() == 3 && r_fdn->shape[1] == (uint64_t) ff_ && r_fdn->shape[2] == (uint64_t) hidden_;
        meta.transposed_3d = (hidden_ != 2 * ff_) ? fgu_t : fdn_t;
        meta.tail_offset = dn_b + gu_b;
        meta.blob_bytes = (meta.tail_offset + 15ull) & ~15ull;
        list.resize((size_t) el);
        for (int e = 0; e < el; ++e) {
            ExpertEntry& ent = list[(size_t) e];
            ent.kind = ExpertLayoutKind::Bf16Fused2;
            ent.n_slices = 2;
            ent.slices[0] = {r_fdn->shard_idx, r_fdn->data_offset + (uint64_t) e * dn_b, 0, dn_b};
            ent.slices[1] = {r_fgu->shard_idx, r_fgu->data_offset + (uint64_t) e * gu_b, dn_b, gu_b};
        }
        layers_.push_back(meta);
        entries_.push_back(std::move(list));
        return true;
    }

    // Per-expert tensors: probe e = 0 .. max_experts_ - 1 (supports C-20a variable E_l <= max_experts_)
    auto find_w = [&](const std::string& base) -> const ShardTensor* {
        if (const ShardTensor* t = dir.find_raw(base + ".weight")) return t;
        return dir.find_raw(base + ".weight_packed");
    };
    const std::string e0_base = prefix + "mlp.experts.0.";
    const ShardTensor* g0 = find_w(e0_base + "gate_proj");
    const ShardTensor* u0 = find_w(e0_base + "up_proj");
    const ShardTensor* d0 = find_w(e0_base + "down_proj");
    if (!g0 || !u0 || !d0) {
        err = "safetensors_expert_source: missing experts at " + prefix;
        return false;
    }

    const bool has_nvfp4_scales = dir.find_raw(e0_base + "gate_proj.weight_scale") != nullptr &&
                                  (dir.find_raw(e0_base + "gate_proj.weight_scale_2") != nullptr ||
                                   dir.find_raw(e0_base + "gate_proj.weight_global_scale") != nullptr);
    const bool is_nvfp4 = (g0->dtype == StDtype::U8) || (dir.metadata_only() && has_nvfp4_scales);
    if (!is_nvfp4 && !dir.metadata_only() && g0->dtype != StDtype::BF16 && g0->dtype != StDtype::F16 && g0->dtype != StDtype::F32) {
        err = "safetensors_expert_source: unsupported expert dtype at " + prefix;
        return false;
    }
    const uint64_t pc = (uint64_t) hidden_ * (uint64_t) ff_ / 2ull;
    const uint64_t ps = (uint64_t) hidden_ * (uint64_t) ff_ / 16ull;
    const uint64_t bf_mat = (uint64_t) hidden_ * (uint64_t) ff_ * (g0->dtype == StDtype::F32 ? 4ull : 2ull);

    meta.kind = is_nvfp4 ? ExpertLayoutKind::Nvfp4Split6 : ExpertLayoutKind::Bf16Split3;
    meta.dtype = g0->dtype != StDtype::Unknown ? g0->dtype : (is_nvfp4 ? StDtype::U8 : StDtype::BF16);
    if (is_nvfp4) {
        meta.tail_offset = kernels::moe::tail_offset(kernels::moe::kTypeNvfp4Split, hidden_, ff_);
        meta.blob_bytes = kernels::moe::blob_bytes(kernels::moe::kTypeNvfp4Split, hidden_, ff_);
    } else {
        meta.tail_offset = 3ull * bf_mat;
        meta.blob_bytes = (meta.tail_offset + 15ull) & ~15ull;
    }

    int actual_e = 0;
    for (int e = 0; e < max_experts_; ++e) {
        const std::string ep = prefix + "mlp.experts." + std::to_string(e) + ".";
        const ShardTensor* gw = find_w(ep + "gate_proj");
        const ShardTensor* uw = find_w(ep + "up_proj");
        const ShardTensor* dw = find_w(ep + "down_proj");
        if (!gw || !uw || !dw) break;

        ExpertEntry ent;
        ent.kind = meta.kind;
        if (is_nvfp4) {
            const ShardTensor* gs = dir.find_raw(ep + "gate_proj.weight_scale");
            const ShardTensor* us = dir.find_raw(ep + "up_proj.weight_scale");
            const ShardTensor* ds = dir.find_raw(ep + "down_proj.weight_scale");
            if (!gs || !us || !ds) {
                err = "safetensors_expert_source: missing NVFP4 weight_scale at " + ep;
                return false;
            }
            if (!dir.metadata_only() && (dw->nbytes != pc || gw->nbytes != pc || uw->nbytes != pc ||
                                         ds->nbytes != ps || gs->nbytes != ps || us->nbytes != ps)) {
                err = "safetensors_expert_source: NVFP4 slice byte size mismatch at " + ep;
                return false;
            }
            // Flat split slab: [dw | gw | uw | ds | gs | us | tail]
            ent.n_slices = 6;
            ent.slices[0] = {dw->shard_idx, dw->data_offset, 0, pc};
            ent.slices[1] = {gw->shard_idx, gw->data_offset, pc, pc};
            ent.slices[2] = {uw->shard_idx, uw->data_offset, 2 * pc, pc};
            ent.slices[3] = {ds->shard_idx, ds->data_offset, 3 * pc, ps};
            ent.slices[4] = {gs->shard_idx, gs->data_offset, 3 * pc + ps, ps};
            ent.slices[5] = {us->shard_idx, us->data_offset, 3 * pc + 2 * ps, ps};
        } else {
            if (!dir.metadata_only() && (dw->nbytes != bf_mat || gw->nbytes != bf_mat || uw->nbytes != bf_mat)) {
                err = "safetensors_expert_source: BF16 slice byte size mismatch at " + ep;
                return false;
            }
            ent.n_slices = 3;
            ent.slices[0] = {dw->shard_idx, dw->data_offset, 0, bf_mat};
            ent.slices[1] = {gw->shard_idx, gw->data_offset, bf_mat, bf_mat};
            ent.slices[2] = {uw->shard_idx, uw->data_offset, 2 * bf_mat, bf_mat};
        }
        list.push_back(ent);
        ++actual_e;
    }
    if (actual_e == 0) {
        err = "safetensors_expert_source: layer " + std::to_string(layer_id) + " has 0 experts";
        return false;
    }
    meta.n_experts = actual_e;
    layers_.push_back(meta);
    entries_.push_back(std::move(list));
    return true;
}

int SafetensorsExpertSource::layer_expert_count(int layer) const {
    const LayerExpertsMeta* m = layer_meta(layer);
    return m ? m->n_experts : 0;
}

const LayerExpertsMeta* SafetensorsExpertSource::layer_meta(int layer) const {
    if (layer < 0 || (size_t) layer >= layers_.size()) return nullptr;
    return &layers_[(size_t) layer];
}

const ExpertEntry* SafetensorsExpertSource::expert(int layer, int e) const {
    if (layer < 0 || (size_t) layer >= entries_.size()) return nullptr;
    if (e < 0 || (size_t) e >= entries_[(size_t) layer].size()) return nullptr;
    return &entries_[(size_t) layer][(size_t) e];
}

uint64_t SafetensorsExpertSource::blob_bytes(int layer) const {
    const LayerExpertsMeta* m = layer_meta(layer);
    return m ? m->blob_bytes : 0;
}

bool SafetensorsExpertSource::read_expert_blob(int layer, int e, uint8_t* dst, std::string& err) const {
    const LayerExpertsMeta* meta = layer_meta(layer);
    const ExpertEntry* ent = expert(layer, e);
    if (!dir_ || !meta || !ent || !dst) {
        err = "safetensors_expert_source: invalid expert read request";
        return false;
    }
    if (dir_->metadata_only()) {
        err = "safetensors_expert_source: cannot read blob from metadata-only checkpoint";
        return false;
    }
    std::memset(dst, 0, (size_t) meta->blob_bytes);
    const auto& shards = dir_->shard_paths();
    int cur_shard = -1, cur_fd = -1;
    struct FdGuard { int& fd; ~FdGuard() { if (fd >= 0) platform::close_fd(fd); } } guard{cur_fd};
    for (uint8_t si = 0; si < ent->n_slices; ++si) {
        const SliceSpec& s = ent->slices[si];
        if (s.shard_idx < 0 || (size_t) s.shard_idx >= shards.size()) {
            err = "safetensors_expert_source: invalid shard index";
            return false;
        }
        if (s.shard_idx != cur_shard) {
            if (cur_fd >= 0) { platform::close_fd(cur_fd); cur_fd = -1; }
            cur_fd = platform::open_fd_utf8(shards[(size_t) s.shard_idx]);
            if (cur_fd < 0) { err = "cannot open shard " + shards[(size_t) s.shard_idx]; return false; }
            cur_shard = s.shard_idx;
        }
        if (!platform::pread_all(cur_fd, dst + s.dst_offset, s.bytes, s.file_offset)) {
            err = "short read on expert slice";
            return false;
        }
    }
    if (ent->kind == ExpertLayoutKind::Nvfp4Split6)
        std::memcpy(dst + meta->tail_offset, ent->ws2, 16);
    return true;
}

bool SafetensorsExpertSource::queue_layer_to_device(int layer, uint8_t* dev_base, int device, LoadPlan& plan,
                                                    std::string& err) const {
    const LayerExpertsMeta* meta = layer_meta(layer);
    if (!dir_ || !meta || !dev_base) {
        err = "safetensors_expert_source: invalid layer queue request";
        return false;
    }
    if (dir_->metadata_only()) {
        err = "safetensors_expert_source: metadata-only checkpoint has no shard weights";
        return false;
    }
    const auto& shards = dir_->shard_paths();
    std::vector<int> fids(shards.size(), -1);
    for (size_t i = 0; i < shards.size(); ++i) fids[i] = plan.file(shards[i]);

    const auto& list = entries_[(size_t) layer];
    auto tails = std::make_shared<std::vector<float>>((size_t) meta->n_experts * 4ull, 0.0f);
    for (int e = 0; e < meta->n_experts; ++e) {
        const ExpertEntry& ent = list[(size_t) e];
        uint8_t* eb = dev_base + (uint64_t) e * meta->blob_bytes;
        for (uint8_t si = 0; si < ent.n_slices; ++si) {
            const SliceSpec& s = ent.slices[si];
            LoadItem it;
            it.file = fids[(size_t) s.shard_idx];
            it.off = s.file_offset;
            it.bytes = s.bytes;
            it.dev = eb + s.dst_offset;
            it.device = device;
            plan.add(it);
        }
        if (ent.kind == ExpertLayoutKind::Nvfp4Split6)
            std::memcpy(tails->data() + (size_t) e * 4ull, ent.ws2, 16);
    }
    if (meta->kind == ExpertLayoutKind::Nvfp4Split6) {
        const uint64_t bsz = meta->blob_bytes, toff = meta->tail_offset;
        const int ne = meta->n_experts;
        plan.after_reads([dev_base, device, bsz, toff, ne, tails](std::string& e_out) -> bool {
            int prev_dev = -1;
            const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            struct Restore { int d; ~Restore() { if (d >= 0) (void) cudaSetDevice(d); } } guard{have_prev ? prev_dev : -1};
            if (cudaSetDevice(device) != cudaSuccess) { e_out = "cudaSetDevice failed for expert tails"; return false; }
            for (int e = 0; e < ne; ++e) {
                if (cudaMemcpy(dev_base + (uint64_t) e * bsz + toff, tails->data() + (size_t) e * 4ull, 16,
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    e_out = "cudaMemcpy failed for expert ws2 tail";
                    return false;
                }
            }
            return true;
        });
    }
    return true;
}

bool SafetensorsExpertSource::queue_tier_experts(
    int n_layers, int n_experts,
    const std::function<void(int, int, uint8_t*&, uint8_t*&, int&)>& resolve,
    LoadPlan& plan, std::string& err) const {
    if (!dir_) { err = "safetensors_expert_source: not opened"; return false; }
    if (dir_->metadata_only()) { err = "safetensors_expert_source: metadata-only checkpoint has no shard weights"; return false; }
    const auto& shards = dir_->shard_paths();
    std::vector<int> fids(shards.size(), -1);
    for (size_t i = 0; i < shards.size(); ++i) fids[i] = plan.file(shards[i]);
    struct TailCopy { uint8_t* dst; int dev; float ws2[4]; };
    auto dev_tails = std::make_shared<std::vector<TailCopy>>();
    for (int l = 0; l < n_layers; ++l) {
        const LayerExpertsMeta* meta = layer_meta(l);
        if (!meta) continue;
        for (int e = 0; e < n_experts; ++e) {
            const ExpertEntry* ent = expert(l, e);
            if (!ent) continue;
            uint8_t *host_dst = nullptr, *dev_dst = nullptr;
            int dev_id = 0;
            resolve(l, e, host_dst, dev_dst, dev_id);
            if (!host_dst && !dev_dst) continue;
            auto enqueue = [&](uint8_t* h, uint8_t* d, int dev) {
                for (uint8_t si = 0; si < ent->n_slices; ++si) {
                    const SliceSpec& s = ent->slices[si];
                    LoadItem it;
                    it.file = fids[(size_t) s.shard_idx];
                    it.off = s.file_offset;
                    it.bytes = s.bytes;
                    it.host = h ? h + s.dst_offset : nullptr;
                    it.dev = d ? d + s.dst_offset : nullptr;
                    it.device = dev;
                    plan.add(it);
                }
                if (ent->kind == ExpertLayoutKind::Nvfp4Split6) {
                    if (h) std::memcpy(h + meta->tail_offset, ent->ws2, 16);
                    else dev_tails->push_back({d + meta->tail_offset, dev, {ent->ws2[0], ent->ws2[1], ent->ws2[2], ent->ws2[3]}});
                }
            };
            if (host_dst) enqueue(host_dst, nullptr, 0);
            if (dev_dst) enqueue(nullptr, dev_dst, dev_id);
        }
    }
    if (!dev_tails->empty()) {
        plan.after_reads([dev_tails](std::string& e_out) -> bool {
            int prev_dev = -1;
            const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
            struct Restore { int d; ~Restore() { if (d >= 0) (void) cudaSetDevice(d); } } guard{have_prev ? prev_dev : -1};
            for (const TailCopy& tc : *dev_tails) {
                if (cudaSetDevice(tc.dev) != cudaSuccess ||
                    cudaMemcpy(tc.dst, tc.ws2, 16, cudaMemcpyHostToDevice) != cudaSuccess) {
                    e_out = "cudaMemcpy failed for expert ws2 tail";
                    return false;
                }
            }
            return true;
        });
    }
    return true;
}

}  // namespace basalt::core
