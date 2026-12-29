// src/models/qwen4exp/load/safetensors_experts.cpp - direct HF .safetensors expert arena and backend builder for qwen4exp.
#include "safetensors_experts.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/memory.hpp"
#include "models/qwen4exp/safetensors_layout.hpp"
#include "models/qwen4exp/safetensors_quant.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {
using namespace core;

struct Ws2Req {
    int shard = -1;
    uint64_t off = 0;
    int layer = 0, expert = 0, role = 0;
};

}  // namespace

bool build_qwen4exp_st_expert_source(const SafetensorsDir& dir, const ModelGeometry& g,
                                     std::unique_ptr<SafetensorsExpertSource>& out, std::string& err) {
    out.reset();
    if (dir.metadata_only()) { err = "qwen4exp: metadata-only safetensors checkpoint has no weight shards"; return false; }
    Qwen4ExpSpec sp;
    int expert_type = 0;
    bool has_csf = false;
    if (!parse_qwen4exp_spec(dir.config(), dir, sp, err, true) ||
        !detect_st_expert_kind(dir, sp, expert_type, has_csf, err))
        return false;
    if (sp.layers != g.n_layers || sp.experts != g.n_expert || sp.hidden != g.n_embd || sp.moe_ff != g.n_ff) {
        err = "qwen4exp: safetensors expert geometry does not match loaded model geometry";
        return false;
    }
    const int h = (int) sp.hidden, ff = (int) sp.moe_ff;
    static constexpr const char* kRoles[3] = {"gate_proj", "up_proj", "down_proj"};
    const int dims[3][2] = {{ff, h}, {ff, h}, {h, ff}};

    std::vector<std::vector<RepackExpertSpec>> specs((size_t) sp.layers, std::vector<RepackExpertSpec>((size_t) sp.experts));
    std::vector<Ws2Req> ws2_reqs;
    if (expert_type == 40) ws2_reqs.reserve((size_t) sp.layers * (size_t) sp.experts * 3u);

    std::string key;
    key.reserve(160);
    for (int64_t l = 0; l < sp.layers; ++l) {
        const std::string lp = sp.prefix + "layers." + std::to_string(l) + ".mlp.experts.";
        for (int64_t e = 0; e < sp.experts; ++e) {
            RepackExpertSpec& es = specs[(size_t) l][(size_t) e];
            es.repack.hidden = h;
            es.repack.ff = ff;
            es.repack.fused_gu = false;
            const std::string ep = lp + std::to_string(e) + ".";
            if (expert_type == 40) {
                uint8_t csf_mask = 0;
                uint64_t raw_off = 0;
                uint8_t ns = 0;
                for (int r = 0; r < 3; ++r) {
                    const int rows = dims[r][0], cols = dims[r][1];
                    const std::string rp = ep + kRoles[r] + ".";
                    const ShardTensor* w = dir.find_raw(rp + "weight");
                    const ShardTensor* ws2 = dir.find_raw(rp + "weight_scale_2");
                    const ShardTensor* cf = dir.find_raw(rp + "weight_scale.nvfp4_csf_fixed");
                    const ShardTensor* ce = dir.find_raw(rp + "weight_scale.nvfp4_csf_exceptions");
                    const uint64_t c_bytes = (uint64_t) rows * (uint64_t) (cols / 2);
                    if (!w || w->dtype != StDtype::U8 || w->shape.size() != 2 || (int) w->shape[0] != rows ||
                        (int) w->shape[1] != cols / 2 || w->nbytes != c_bytes) {
                        err = "qwen4exp: invalid NVFP4 expert codes on " + rp + "weight";
                        return false;
                    }
                    if (!ws2 || ws2->dtype != StDtype::F32 || ws2->nbytes != 4ull) {
                        err = "qwen4exp: invalid NVFP4 weight_scale_2 on " + rp;
                        return false;
                    }
                    ws2_reqs.push_back({ws2->shard_idx, ws2->data_offset, (int) l, (int) e, r});
                    es.slices[ns++] = {w->shard_idx, w->data_offset, raw_off, c_bytes};
                    raw_off += c_bytes;
                    if ((cf != nullptr) != (ce != nullptr)) {
                        err = "qwen4exp: incomplete CSF stream on " + rp;
                        return false;
                    }
                    if (cf != nullptr) {
                        const uint64_t f_bytes = (uint64_t) (rows / 16) * (uint64_t) (16 + cols / 2);
                        if (rows % 16 != 0 || cf->dtype != StDtype::U8 || cf->shape.size() != 2 ||
                            (int) cf->shape[0] != rows / 16 || (int) cf->shape[1] != 16 + cols / 2 || cf->nbytes != f_bytes ||
                            ce->dtype != StDtype::U32 || ce->shape.size() != 1 || ce->nbytes != ce->shape[0] * 4ull) {
                            err = "qwen4exp: malformed CSF tensors on " + rp;
                            return false;
                        }
                        csf_mask |= (uint8_t) (1u << r);
                        es.repack.csf_exc_counts[r] = (uint32_t) ce->shape[0];
                        es.slices[ns++] = {cf->shard_idx, cf->data_offset, raw_off, f_bytes};
                        raw_off += f_bytes;
                        if (ce->nbytes > 0) {
                            es.slices[ns++] = {ce->shard_idx, ce->data_offset, raw_off, ce->nbytes};
                            raw_off += ce->nbytes;
                        }
                    } else {
                        const ShardTensor* ws = dir.find_raw(rp + "weight_scale");
                        const uint64_t s_bytes = (uint64_t) rows * (uint64_t) (cols / 16);
                        if (!ws || ws->dtype != StDtype::F8_E4M3 || ws->shape.size() != 2 ||
                            (int) ws->shape[0] != rows || (int) ws->shape[1] != cols / 16 || ws->nbytes != s_bytes) {
                            err = "qwen4exp: invalid NVFP4 expert weight_scale on " + rp;
                            return false;
                        }
                        es.slices[ns++] = {ws->shard_idx, ws->data_offset, raw_off, s_bytes};
                        raw_off += s_bytes;
                    }
                }
                es.repack.mode = csf_mask != 0 ? RepackMode::Nvfp4Type40Csf : RepackMode::Nvfp4Type40;
                es.repack.csf_mask = csf_mask;
                es.repack.ws2[3] = 0.0f;
                es.n_slices = ns;
                es.raw_bytes = raw_off;
                es.blob_bytes = repack_blob_bytes(es.repack);
            } else {
                es.repack.mode = RepackMode::Mxfp8Type46;
                es.repack.per_expert_scale = 1.0f;
                uint64_t raw_off = 0;
                uint8_t ns = 0;
                for (int r = 0; r < 3; ++r) {
                    const int rows = dims[r][0], cols = dims[r][1];
                    const std::string rp = ep + kRoles[r] + ".";
                    const ShardTensor* w = dir.find_raw(rp + "weight");
                    const ShardTensor* ws = dir.find_raw(rp + "weight_scale");
                    const uint64_t c_bytes = (uint64_t) rows * (uint64_t) cols;
                    const uint64_t s_bytes = (uint64_t) rows * (uint64_t) (cols / 32);
                    if (!w || w->dtype != StDtype::F8_E4M3 || w->shape.size() != 2 || (int) w->shape[0] != rows ||
                        (int) w->shape[1] != cols || w->nbytes != c_bytes || !ws ||
                        (ws->dtype != StDtype::U8 && ws->dtype != StDtype::F8_E8M0) || ws->shape.size() != 2 ||
                        (int) ws->shape[0] != rows || (int) ws->shape[1] != cols / 32 || ws->nbytes != s_bytes) {
                        err = "qwen4exp: invalid MXFP8 expert tensors on " + rp;
                        return false;
                    }
                    es.slices[ns++] = {w->shard_idx, w->data_offset, raw_off, c_bytes};
                    raw_off += c_bytes;
                    es.slices[ns++] = {ws->shard_idx, ws->data_offset, raw_off, s_bytes};
                    raw_off += s_bytes;
                }
                es.n_slices = ns;
                es.raw_bytes = raw_off;
                es.blob_bytes = repack_blob_bytes(es.repack);
            }
        }
    }

    if (!ws2_reqs.empty()) {
        std::sort(ws2_reqs.begin(), ws2_reqs.end(), [](const Ws2Req& a, const Ws2Req& b) {
            return a.shard < b.shard || (a.shard == b.shard && a.off < b.off);
        });
        StShardCache cache(dir);
        for (const Ws2Req& r : ws2_reqs) {
            float v = 0.0f;
            if (!cache.pread(r.shard, &v, 4, r.off, err)) return false;
            if (!std::isfinite(v) || v <= 0.0f) {
                err = "qwen4exp: non-finite or non-positive expert weight_scale_2";
                return false;
            }
            specs[(size_t) r.layer][(size_t) r.expert].repack.ws2[r.role] = v;
        }
    }

    auto src = std::make_unique<SafetensorsExpertSource>();
    if (!src->open_repacked(dir, h, ff, specs, err)) return false;
    out = std::move(src);
    return true;
}

SafetensorsExpertArena::~SafetensorsExpertArena() { close(); }

bool SafetensorsExpertArena::open(const SafetensorsDir& dir, const ModelGeometry& g, int threads, std::string& err) {
    close();
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (lay.n_layers != g.n_layers || lay.n_expert != g.n_expert || lay.total == 0) {
        err = "SafetensorsExpertArena: expert layout mismatch";
        return false;
    }
    const uint64_t want = lay.total, max_blob = lay.max_blob;
    if (platform::HostMemory hm; platform::host_available_memory(hm)) {
        const uint64_t need = want + max_blob;
        const double gib = 1073741824.0;
        char buf[320];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf, "SafetensorsExpertArena: needs %.2f GiB RAM, cgroup limit %.2f GiB; use --resident-experts or --mmap-experts",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf; return false;
        }
        bool known = false;
        const uint64_t budget = platform::ram_budget(&known);
        if ((known && need > budget) || hm.pinnable < need) {
            std::snprintf(buf, sizeof buf, "the experts need %.1f GiB of RAM, %.1f GiB can be pinned; use --resident-experts or --mmap-experts",
                          (double) need / gib, (double) (known ? std::min(budget, hm.pinnable) : hm.pinnable) / gib);
            err = buf; return false;
        }
    }
    std::unique_ptr<SafetensorsExpertSource> st_src;
    if (!build_qwen4exp_st_expert_source(dir, g, st_src, err)) return false;

    std::vector<uint64_t> bounds, loff((size_t) g.n_layers), lblob((size_t) g.n_layers);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        loff[(size_t) l] = lay.layer_offset(l);
        lblob[(size_t) l] = lay.blob_bytes(l);
        bounds.push_back(loff[(size_t) l]);
    }
    bounds.push_back(want);

    auto* a = new PinnedArena(want + max_blob, bounds);
    (void) cudaGetLastError();
    if (!a->valid()) {
        err = "SafetensorsExpertArena: arena reservation failed" + (a->note.empty() ? std::string{} : ": " + a->note);
        delete a; return false;
    }
    std::vector<std::pair<int, int>> pairs;
    std::vector<uint8_t*> dsts;
    pairs.reserve((size_t) (g.n_layers * g.n_expert));
    dsts.reserve((size_t) (g.n_layers * g.n_expert));
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e) {
            pairs.emplace_back((int) l, (int) e);
            dsts.push_back(a->data() + loff[(size_t) l] + (uint64_t) e * lblob[(size_t) l]);
        }
    const auto t0 = std::chrono::steady_clock::now();
    LoadPlan plan;
    Loader loader(std::max(threads, 1));
    if (!st_src->queue_host_repack(pairs, dsts, plan, err) || !loader.run(plan, err)) {
        delete a; return false;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    slice_bytes_ = a->slice_bytes;
    dev_slice_.clear();
    if (a->registered_bytes > 0) {
        const std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    layer_offsets_ = std::move(loff);
    layer_blob_bytes_ = std::move(lblob);
    n_layers_ = g.n_layers;
    n_expert_ = g.n_expert;
    reads_ = 0;
    note_ = a->note + " (direct .safetensors repack)";
    gib_per_s_ = secs > 0.0 ? (double) want / 1073741824.0 / secs : 0.0;
    return true;
}

void SafetensorsExpertArena::close() {
    if (arena_ != nullptr) { delete static_cast<PinnedArena*>(arena_); arena_ = nullptr; }
    base_ = nullptr; dev_slice_.clear(); layer_offsets_.clear(); layer_blob_bytes_.clear();
    slice_bytes_ = pinned_bytes_ = 0; n_layers_ = n_expert_ = reads_ = 0;
}

const uint8_t* SafetensorsExpertArena::resident_blob(int64_t layer, int64_t expert) const {
    if (!base_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return nullptr;
    return base_ + layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
}

const uint8_t* SafetensorsExpertArena::blob(int64_t layer, int64_t expert) {
    const uint8_t* p = resident_blob(layer, expert);
    if (p != nullptr) ++reads_;
    return p;
}

bool SafetensorsExpertArena::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* p = resident_blob(layer, expert);
    if (p == nullptr || dst == nullptr) return false;
    std::memcpy(dst, p, (size_t) layer_blob_bytes_[(size_t) layer]);
    return true;
}

bool SafetensorsExpertArena::pinned(int64_t layer, int64_t expert) const {
    if (!base_ || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return false;
    const uint64_t off = layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
    return off + layer_blob_bytes_[(size_t) layer] <= pinned_bytes_;
}

const uint8_t* SafetensorsExpertArena::device_alias(int64_t layer, int64_t expert) const {
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const uint64_t off = layer_offsets_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
    if (slice_bytes_ == 0) return dev_slice_[0] + off;
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (uint64_t) expert * layer_blob_bytes_[(size_t) layer];
}

}  // namespace basalt::models::qwen4exp
