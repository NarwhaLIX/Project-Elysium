// src/dense/moe_tier_prompt.cpp - Layer-Outer offloaded prefill and 0-ULP staged MoE prompt chunk execution.
#include "forward_ops.hpp"
#include "moe_tier.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/expert_tier_alias.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/layer_outer_prefill.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/dense/cpu_mtp_drafter.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::dense {

static_assert(LayerOuterOpts{}.tau == core::kLayerOuterTau, "LayerOuterOpts default tau must match kLayerOuterTau");

namespace {

void prompt_fail(const char* what, const std::string& msg) {
    basalt::log::error("basalt dense", "%s: %s", what, msg.c_str());
    std::abort();
}

bool ck_cu(cudaError_t ce, const char* what, std::string& err) {
    if (ce == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(ce);
    return false;
}

uint64_t align256(uint64_t n) { return (n + 255ull) & ~uint64_t(255u); }

int max_offloaded(const core::ExpertTier& tier, int n_layers, int E) {
    int mx = 0;
    for (int l = 0; l < n_layers; ++l) {
        int off = 0;
        for (int e = 0; e < E; ++e) off += tier.locate(l, e).dev == nullptr ? 1 : 0;
        mx = std::max(mx, off);
    }
    return mx;
}

// Stages one offloaded expert blob (layer, e) into dst_dev on stream s and tallies expert I/O bytes.
bool stage_expert_blob(Model& m, int layer, int e, uint64_t blob_b, uint8_t* dst_dev, cudaStream_t s, std::string& err) {
    core::ExpertTier& tier = *m.tier;
    MoeTierScratch& ts = *m.tier_scratch;
    const core::ExpertTier::Source src = tier.locate(layer, e);
    if (src.dev != nullptr) return true;
    if (src.peer != nullptr) {
        const int c = tier.home_card(layer, e), pdev = c >= 0 ? tier.peers()[(size_t) c]->device() : -1;
        if (pdev >= 0) {
            if (!ck_cu(cudaMemcpyPeerAsync(dst_dev, m.dev, src.peer, pdev, (size_t) blob_b, s), "moe_tier peer", err)) return false;
            m.last_prefill_expert_io_bytes += blob_b;
            return true;
        }
    }
    if (const uint8_t* pin = tier.pinned_blob(layer, e)) {
        if (!ck_cu(cudaMemcpyAsync(dst_dev, pin, (size_t) blob_b, cudaMemcpyHostToDevice, s), "moe_tier pinned", err)) return false;
        m.last_prefill_expert_io_bytes += blob_b;
        return true;
    }
    if (!ck_cu(cudaStreamSynchronize(s), "moe_tier bounce sync", err)) return false;
    if (const uint8_t* hb = tier.host_backing_blob(layer, e)) std::memcpy(ts.h_stage_bounce, hb, (size_t) blob_b);
    else if (tier.reads_open()) {
        if (!tier.read_prefill_blob(layer, e, ts.h_stage_bounce, err)) return false;
    } else if (const core::SafetensorsExpertSource* st_src = tier.safetensors_source()) {
        if (!st_src->read_expert_blob(layer, e, ts.h_stage_bounce, err)) return false;
    } else { err = "moe_tier prefill: no source for layer " + std::to_string(layer) + " expert " + std::to_string(e); return false; }
    if (!ck_cu(cudaMemcpyAsync(dst_dev, ts.h_stage_bounce, (size_t) blob_b, cudaMemcpyHostToDevice, s), "moe_tier bounce H2D", err) ||
        !ck_cu(cudaStreamSynchronize(s), "moe_tier bounce done", err)) return false;
    m.last_prefill_expert_io_bytes += blob_b;
    return true;
}

void run_ozaki_range(const Model& m, const MoeScratch& ms, const MoeTierScratch& ts, int n, int pairs,
                     int e0, int e1, uint64_t blob_b, cudaStream_t s, bool type40 = false) {
    namespace fp4 = prefill::fp4;
    const int H = m.g.n_embd, F = m.g.moe_ff, m_exp = e1 - e0;
    const bool full = (e0 == 0 && e1 == m.g.moe_experts);
    const int r_lo = full ? 0 : ts.h_bounds[e0], range_rows = full ? pairs : (ts.h_bounds[e1] - r_lo);
    if (range_rows <= 0) return;

    const bool small_m = (int64_t) range_rows <= (int64_t) m_exp * 12;
    fp4::ozaki_plan_blocks(ms.bounds + e0, m_exp, ms.blk_off, small_m, s);
    auto* h_bf16 = reinterpret_cast<uint16_t*>(ms.gu);

    fp4::OzakiMoeArgs p{};
    p.stride = (size_t) blob_b; p.blobs = ts.d_blobs + e0; p.bounds = ms.bounds + e0; p.blk_off = ms.blk_off;
    p.ids = ms.tok; p.n_experts = m_exp; p.hidden = H; p.ff = F;
    p.blocks = fp4::ozaki_max_blocks(range_rows, m_exp, small_m);
    p.w_rows = 2 * F; p.w_cols = H; p.a4 = ms.a4x; p.a4_rows = n;
    p.dst_bf16 = h_bf16; p.ld_dst = F; p.swiglu = true; p.small_m = small_m;
    if (type40) { p.tail_off = kernels::moe::tail_offset(H, F); fp4::ozaki_moe_type40(p, s); }
    else fp4::ozaki_moe_split(p, s);

    if (full) {
        if (type40) fp4::ozaki_quantize_type40_bf16(h_bf16, nullptr, pairs, F, F, ms.a4h, s);
        else fp4::ozaki_quantize_bf16(h_bf16, nullptr, pairs, F, F, ms.a4h, s);
    } else {
        if (type40) fp4::ozaki_quantize_type40_bf16(h_bf16 + (size_t) r_lo * (size_t) F, nullptr, range_rows, F, F, ms.a4h, s);
        else fp4::ozaki_quantize_bf16(h_bf16 + (size_t) r_lo * (size_t) F, nullptr, range_rows, F, F, ms.a4h, s);
        for (int j = 0; j <= m_exp; ++j) ts.h_mask_bounds[j] = ts.h_bounds[e0 + j] - r_lo;
        cudaMemcpyAsync(ts.d_mask_bounds, ts.h_mask_bounds, (size_t) (m_exp + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    fp4::OzakiMoeArgs d = p;
    d.swiglu = false; d.ids = nullptr; d.bounds = full ? ms.bounds : ts.d_mask_bounds;
    d.dst_ids = full ? ms.dst : (ms.dst + r_lo); d.w_rows = H; d.w_cols = F;
    d.a4 = ms.a4h; d.a4_rows = full ? pairs : range_rows; d.dst_bf16 = nullptr; d.dst_f32 = ms.y; d.ld_dst = H;
    if (type40) { d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36); fp4::ozaki_moe_type40(d, s); }
    else fp4::ozaki_moe_split(d, s);
}

void run_w4a16_range(const Model& m, const Layer& L, const MoeScratch& ms, const MoeTierScratch& ts, const float* x,
                     int n, int pairs, uint64_t blob_b, cudaStream_t s) {
    const int H = m.g.n_embd, E = m.g.moe_experts, K = m.g.moe_used, F = m.g.moe_ff;
    const kernels::moe::Experts ex{nullptr, (size_t) blob_b, E, H, F, L.experts_type};
    kernels::moe_plan(ms.idx, n, K, E, ts.d_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
    const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, pairs};
    kernels::moe::gate_up_tile(ex, tp, x, n, ms.xh, ms.h16, s);
    kernels::moe::down_tile(ex, tp, ms.h16, ms.y, s);
}

bool ensure_chunk_stage_fallback(Model& m, uint64_t blob_aligned, std::string& err) {
    MoeTierScratch& ts = *m.tier_scratch;
    if (ts.chunk_stage_dev && ts.chunk_stage_slots > 0) return true;
    int slots = std::min(m.g.moe_experts, 8);
    if (m.lo_opts.stage_cap_bytes > 0)
        slots = std::max(1, (int) std::min<uint64_t>((uint64_t) slots, m.lo_opts.stage_cap_bytes / blob_aligned));
    while (slots >= 1) {
        if (cudaMalloc((void**) &ts.chunk_stage_dev, (size_t) slots * (size_t) blob_aligned) == cudaSuccess) { ts.chunk_stage_slots = slots; return true; }
        (void) cudaGetLastError(); slots /= 2;
    }
    err = m.o.arch + ": out of device memory for offloaded chunk expert staging";
    return false;
}

}  // namespace

void moe_apply_tier_chunk(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                          cudaStream_t s, cudaEvent_t shared_ready) {
    namespace fp4 = prefill::fp4;
    if (static std::atomic<bool> warned{false}; m.o.lossy_fp4_prefill && !warned.exchange(true, std::memory_order_relaxed))
        basalt::log::warn("basalt elysium", "--lossy-fp4-prefill ignored on offloaded routed experts; lossless prefill path stays active");
    const Geometry& g = m.g;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const uint64_t blob_b = kernels::moe::blob_bytes(L.experts_type, H, F), blob_aligned = align256(blob_b);
    std::string err;
    if (L.layer_id < 0) prompt_fail("moe_tier_chunk", "layer_id unset");
    if (!m.ensure_moe_chunk(std::min(T, m.chunk), err) || !ensure_prefill_tier_scratch(m, blob_b, err))
        prompt_fail("moe_tier_chunk scratch", err);

    MoeScratch& ms = m.moe;
    MoeTierScratch& ts = *m.tier_scratch;
    core::ExpertTier& tier = *m.tier;
    TierPrefillStage* stg = ts.active_stage;
    const bool full_staged = stg && stg->full_layer_staged && stg->staged_layer == L.layer_id;

    uint8_t* stage_buf = nullptr;
    int stage_slots = 0;
    if (!full_staged) {
        if (stg && stg->stage_buf && stg->stage_slots > 0) { stage_buf = stg->stage_buf; stage_slots = stg->stage_slots; }
        else if (ensure_chunk_stage_fallback(m, blob_aligned, err)) { stage_buf = ts.chunk_stage_dev; stage_slots = ts.chunk_stage_slots; }
        else prompt_fail("moe_tier_chunk stage", err);
    }

    const bool type40_ozaki = (L.experts_type == kernels::moe::kTypeNvfp4) && !m.o.diag_w4a16_prefill && (((H | F) & 127) == 0);
    const bool use_ozaki = !m.o.diag_w4a16_prefill && ((L.experts_type == kTypeNvfp4Split) || type40_ozaki);
    const int pair_cap = use_ozaki ? 32768 : kernels::kPlanMaxPairs;
    const int tile_cap = std::min(m.moe_tile_rows > 0 ? m.moe_tile_rows : kMoeTile, std::max(1, pair_cap / K));
    for (int t0 = 0; t0 < T; t0 += tile_cap) {
        const int n = std::min(tile_cap, T - t0), pairs = n * K;
        const float* x = xn + (size_t) t0 * H;
        kernels::bf16_rows_dot(x, L.router, ms.logits, n, ld, H, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);

        if (full_staged) {
            if (use_ozaki) {
                kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
                if (type40_ozaki) fp4::ozaki_quantize_type40_f32(x, nullptr, n, H, H, ms.a4x, s);
                else fp4::ozaki_quantize_f32(x, nullptr, n, H, H, ms.a4x, s);
                run_ozaki_range(m, ms, ts, n, pairs, 0, E, blob_b, s, type40_ozaki);
            } else run_w4a16_range(m, L, ms, ts, x, n, pairs, blob_b, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
            continue;
        }
        kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
        if (use_ozaki) {
            if (type40_ozaki) fp4::ozaki_quantize_type40_f32(x, nullptr, n, H, H, ms.a4x, s);
            else fp4::ozaki_quantize_f32(x, nullptr, n, H, H, ms.a4x, s);
        }
        if (!ck_cu(cudaMemcpyAsync(ts.h_bounds, ms.bounds, (size_t) (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, s), "moe_tier bounds", err) ||
            !ck_cu(cudaStreamSynchronize(s), "moe_tier bounds sync", err)) prompt_fail("moe_tier_chunk bounds", err);

        for (int e0 = 0; e0 < E;) {
            while (e0 < E && ts.h_bounds[e0 + 1] == ts.h_bounds[e0]) ++e0;
            if (e0 >= E) break;
            std::memset(ts.h_blobs, 0, (size_t) E * sizeof(unsigned long long));
            int used_slots = 0, e1 = e0;
            while (e1 < E) {
                if (ts.h_bounds[e1 + 1] == ts.h_bounds[e1]) { ++e1; continue; }
                const core::ExpertTier::Source src = tier.locate(L.layer_id, e1);
                if (src.dev != nullptr) { ts.h_blobs[e1] = (unsigned long long) (uintptr_t) src.dev; ++e1; continue; }
                if (used_slots >= stage_slots) break;
                uint8_t* dst = stage_buf + (size_t) used_slots * (size_t) blob_aligned;
                const bool cached = stg && stg->staged_layer == L.layer_id &&
                                    (int) stg->slot_expert.size() == stage_slots && stg->slot_expert[(size_t) used_slots] == e1;
                if (!cached) {
                    if (!stage_expert_blob(m, L.layer_id, e1, blob_b, dst, s, err)) prompt_fail("moe_tier_chunk stage", err);
                    if (stg && stg->staged_layer == L.layer_id && (int) stg->slot_expert.size() == stage_slots)
                        stg->slot_expert[(size_t) used_slots] = e1;
                }
                ts.h_blobs[e1] = (unsigned long long) (uintptr_t) dst;
                ++used_slots; ++e1;
            }
            if (!ck_cu(cudaMemcpyAsync(ts.d_blobs, ts.h_blobs, (size_t) E * sizeof(unsigned long long), cudaMemcpyHostToDevice, s),
                       "moe_tier blobs H2D", err)) prompt_fail("moe_tier_chunk blobs", err);
            if (use_ozaki) run_ozaki_range(m, ms, ts, n, pairs, e0, e1, blob_b, s, type40_ozaki);
            else run_w4a16_range(m, L, ms, ts, x, n, pairs, blob_b, s);
            e0 = e1;
            if (e0 < E && !ck_cu(cudaStreamSynchronize(s), "moe_tier batch sync", err)) prompt_fail("moe_tier_chunk sync", err);
        }
        if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
        kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
    }
}

bool prefill_layer_outer(Model& m, SessionState& st, const model::PrefillRequest& r, std::string& err,
                         const LayerOuterOpts* opts) {
    if (!m.tier || m.g.moe_experts <= 0) { err = "prefill_layer_outer requires an offloaded routed-expert model"; return false; }
    const LayerOuterOpts opt = opts ? *opts : m.lo_opts;
    const Geometry& g = m.g;
    const int H = g.n_embd, E = g.moe_experts, F = g.moe_ff;
    const int base_tau = std::clamp(opt.tau, 64, kMoeTile);
    const int sat_tau = (opt.stage_cap_bytes == 0 && opt.tau == core::kLayerOuterTau && g.moe_used > 0)
        ? std::clamp(((E * 32 / g.moe_used + 63) / 64) * 64, base_tau, std::min(1024, kMoeTile))
        : base_tau;
    auto clear_dead_moe = [&]() { if (m.moe_arena.size() == 0) { m.moe = {}; m.moe_tile_rows = 0; } };
    auto ensure_chunk_lo = [&](int rows) {
        clear_dead_moe();
        if ((m.chunk_ready && m.chunk >= rows) || m.ensure_chunk_sized(rows, err)) return true;
        clear_dead_moe(); return false;
    };
    auto ensure_moe = [&](int rows) {
        clear_dead_moe();
        if ((m.moe_tile_rows >= rows && m.moe.n_groups != nullptr) || m.ensure_moe_chunk(rows, err)) return true;
        clear_dead_moe(); return false;
    };
    if (!ensure_chunk_lo(base_tau)) return false;
    if (m.chunk < 64) { err = m.o.arch + ": out of device memory for 64-token layer-outer chunk"; return false; }
    const int init_moe = std::min(base_tau, m.chunk);
    if (!ensure_moe(init_moe)) return false;
    if (m.moe_tile_rows < 64) { err = m.o.arch + ": out of device memory for 64-token layer-outer expert scratch"; return false; }

    const int ety = m.w.layers.empty() ? kernels::moe::kTypeNvfp4 : m.w.layers[0].experts_type;
    const uint64_t blob_b = kernels::moe::blob_bytes(ety, H, F), blob_aligned = align256(blob_b);
    if (!ensure_prefill_tier_scratch(m, blob_b, err)) return false;

    m.last_prefill_expert_io_bytes = 0; m.last_prefill_spilled = false;
    m.tier->settle();

    const size_t row_bytes = (size_t) H * sizeof(uint16_t);
    const uint64_t full_tape = 2ull * (uint64_t) r.n_tokens * (uint64_t) row_bytes;
    const uint64_t tape_need = align256(full_tape <= opt.tape_cap_bytes
                                            ? full_tape : 2ull * (uint64_t) std::min(r.n_tokens, sat_tau) * (uint64_t) row_bytes);
    int max_off = max_offloaded(*m.tier, g.n_layers, E);
    uint64_t stage_want = (uint64_t) max_off * blob_aligned;
    if (opt.stage_cap_bytes > 0 && stage_want > 0) stage_want = std::max(blob_aligned, std::min(stage_want, opt.stage_cap_bytes));

    core::ComputeBufferAlias alias;
    const uint64_t small_stage = std::min<uint64_t>(stage_want, 16ull * blob_aligned);
    if (tape_need + stage_want > 0 && !alias.acquire(*m.tier, tape_need + stage_want) &&
        (small_stage == 0 || !alias.acquire(*m.tier, tape_need + small_stage)) &&
        !alias.acquire(*m.tier, tape_need) && small_stage > 0)
        (void) alias.acquire(*m.tier, small_stage);

    TierPrefillStage stg;

    uint8_t *vram_loan = nullptr, *stage_buf = nullptr, *owned_stage = nullptr;
    uint64_t vram_loan_bytes = 0, stage_bytes = 0;
    if (alias.active()) {
        if (alias.bytes() >= tape_need + blob_aligned) {
            vram_loan = alias.data(); vram_loan_bytes = tape_need;
            stage_buf = alias.data() + tape_need; stage_bytes = alias.bytes() - tape_need;
        } else if (alias.bytes() >= blob_aligned) { stage_buf = alias.data(); stage_bytes = alias.bytes(); }
    }
    max_off = max_offloaded(*m.tier, g.n_layers, E);
    const uint64_t full_stage = (uint64_t) max_off * blob_aligned;
    const uint64_t desired_stage = opt.stage_cap_bytes > 0 ? std::min(full_stage, std::max(blob_aligned, opt.stage_cap_bytes)) : full_stage;
    if (max_off > 0 && stage_bytes < desired_stage) {
        size_t free_b = 0, tot_b = 0;
        const bool have_room = core::gpu_mem_info(&free_b, &tot_b) == cudaSuccess && free_b > desired_stage + (256ull << 20);
        uint64_t want = have_room ? desired_stage : (stage_bytes < blob_aligned ? std::min<uint64_t>(desired_stage, 32ull * blob_aligned) : 0);
        while (want >= blob_aligned) {
            if (cudaMalloc((void**) &owned_stage, (size_t) want) == cudaSuccess) { stage_buf = owned_stage; stage_bytes = want; break; }
            (void) cudaGetLastError();
            want = (want / blob_aligned / 2) * blob_aligned;
        }
        if (stage_bytes < blob_aligned) { err = m.o.arch + ": out of device memory for layer-outer expert staging"; return false; }
    }
    if (opt.stage_cap_bytes > 0 && stage_bytes > 0) stage_bytes = std::max(blob_aligned, std::min(stage_bytes, opt.stage_cap_bytes));

    stg.stage_buf = stage_buf;
    stg.stage_slots = stage_buf ? (int) (stage_bytes / blob_aligned) : 0;
    if (opt.stage_cap_bytes > 0 && stg.stage_slots > 0)
        stg.stage_slots = std::max(1, (int) std::min<uint64_t>((uint64_t) stg.stage_slots, opt.stage_cap_bytes / blob_aligned));
    stg.blob_bytes = blob_b; stg.blob_aligned = blob_aligned;
    stg.slot_expert.assign((size_t) std::max(stg.stage_slots, 0), -1);

    MoeTierScratch& ts = *m.tier_scratch;
    struct StageGuard {
        MoeTierScratch& ts; uint8_t*& owned; cudaStream_t s;
        ~StageGuard() { ts.active_stage = nullptr; if (owned) { (void) cudaStreamSynchronize(s); cudaFree(owned); owned = nullptr; } }
    } stage_guard{ts, owned_stage, st.stream};

    int eff_tau = std::min(base_tau, m.chunk);
    const bool can_full_stage = (max_off == 0) || (stg.stage_slots >= max_off);
    const uint64_t cur_pre = m.pre_arena.size(), cur_moe = m.moe_arena.size();
    if (m.chunk >= base_tau && sat_tau > base_tau && can_full_stage && cur_pre > 0 && cur_moe > 0) {
        size_t free_b = 0, tot_b = 0;
        const bool have_mem = core::gpu_mem_info(&free_b, &tot_b) == cudaSuccess;
        const uint64_t own_tape = (vram_loan == nullptr) ? tape_need : 0ull;
        const int cur_chunk = std::max(1, m.chunk), cur_moe_r = std::max(1, m.moe_tile_rows);
        const int cands[2] = {sat_tau, sat_tau > 512 ? 512 : 0};
        for (int cand : cands) {
            if (cand <= base_tau || cand > sat_tau) continue;
            const uint64_t mode_b_need = 2ull * (uint64_t) std::min(r.n_tokens, cand) * (uint64_t) row_bytes;
            if (vram_loan != nullptr && full_tape > opt.tape_cap_bytes && vram_loan_bytes < mode_b_need) continue;
            const uint64_t need_pre = cur_chunk >= cand ? cur_pre
                : ((cur_pre * (uint64_t) cand + (uint64_t) cur_chunk - 1) / (uint64_t) cur_chunk + (64ull << 10));
            const uint64_t need_moe = cur_moe_r >= cand ? cur_moe
                : ((cur_moe * (uint64_t) cand + (uint64_t) cur_moe_r - 1) / (uint64_t) cur_moe_r + (64ull << 10));
            const bool already_sized = (cur_chunk >= cand) && (cur_moe_r >= cand);
            if (already_sized || (have_mem && (uint64_t) free_b + cur_pre + cur_moe >= need_pre + need_moe + own_tape + (256ull << 20))) {
                eff_tau = cand;
                break;
            }
        }
    }
    if (!ensure_chunk_lo(eff_tau)) return false;
    if (m.chunk < 64) { err = m.o.arch + ": out of device memory for 64-token layer-outer chunk"; return false; }
    eff_tau = (std::min(eff_tau, m.chunk) / 64) * 64;
    if (!ensure_moe(eff_tau)) return false;
    if (m.moe_tile_rows < 64) { err = m.o.arch + ": out of device memory for 64-token layer-outer expert scratch"; return false; }
    eff_tau = (std::min(eff_tau, std::min(m.chunk, m.moe_tile_rows)) / 64) * 64;
    ts.active_stage = &stg;

    const cudaStream_t s = st.stream;
    const bool want_cpu_mtp = m.o.cpu_mtp && m.cpu_mtp != nullptr && st.cpu_mtp != nullptr && !m.cpu_mtp->out_norm.empty();
    const bool last_read = st.mtp_kc != nullptr || want_cpu_mtp;
    std::vector<int32_t> pos3;
    auto fill_pos3 = [&](int64_t p, int n) {
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) pos3[(size_t) t * 3] = pos3[(size_t) t * 3 + 1] = pos3[(size_t) t * 3 + 2] = (int32_t) (p + t + st.rope_delta);
    };

    core::LayerOuterConfig cfg{g.n_layers, r.n_tokens, r.pos, eff_tau, row_bytes, vram_loan, vram_loan_bytes, opt.tape_cap_bytes, s};
    core::LayerOuterCallbacks cb;
    cb.embed_chunk = [&](int c0, int n, uint8_t* dst_dev, std::string& e) -> bool {
        if (!ck_cu(cudaMemcpyAsync(m.cs.tok, r.tokens + c0, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, s),
                   "layer_outer embed tok", e)) return false;
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, m.cs.tok, n, H, m.cs.tmp, s);
        kernels::to_bf16(m.cs.tmp, reinterpret_cast<uint16_t*>(dst_dev), (int64_t) n * H, s);
        return cuda_ok("layer_outer embed", e);
    };
    cb.begin_layer = [&](int l, std::string& e) -> bool {
        if (!ck_cu(cudaStreamSynchronize(s), "layer_outer begin sync", e)) return false;
        stg.staged_layer = l; stg.full_layer_staged = false;
        std::fill(stg.slot_expert.begin(), stg.slot_expert.end(), -1);
        if (l == g.n_layers - 1 && !last_read) return true;
        int n_off = 0;
        for (int ex = 0; ex < E; ++ex) n_off += m.tier->locate(l, ex).dev == nullptr ? 1 : 0;
        if (n_off > stg.stage_slots) return true;
        int slot = 0;
        for (int ex = 0; ex < E; ++ex) {
            const core::ExpertTier::Source src = m.tier->locate(l, ex);
            if (src.dev != nullptr) { ts.h_blobs[ex] = (unsigned long long) (uintptr_t) src.dev; continue; }
            uint8_t* dst = stg.stage_buf + (size_t) slot++ * (size_t) stg.blob_aligned;
            if (!stage_expert_blob(m, l, ex, blob_b, dst, s, e)) return false;
            ts.h_blobs[ex] = (unsigned long long) (uintptr_t) dst;
        }
        if (!ck_cu(cudaMemcpyAsync(ts.d_blobs, ts.h_blobs, (size_t) E * sizeof(unsigned long long), cudaMemcpyHostToDevice, s), "layer_outer blobs", e)) return false;
        stg.full_layer_staged = true;
        return true;
    };
    cb.run_layer_chunk = [&](int l, int c0, int n, const uint8_t* in_dev, uint8_t* out_dev, std::string& e) -> bool {
        const int64_t p = r.pos + c0;
        const int32_t bounds[2] = {0, n};
        fill_pos3(p, n);
        if (!ck_cu(cudaMemcpyAsync(m.cs.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s), "layer_outer bounds", e) ||
            !ck_cu(cudaMemcpyAsync(m.cs.pos, pos3.data(), pos3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s), "layer_outer pos3", e) ||
            !ck_cu(cudaMemcpyAsync(residual(m.cs), in_dev, (size_t) n * row_bytes, cudaMemcpyDeviceToDevice, s), "layer_outer in", e)) return false;
        const Layer& L = m.w.layers[(size_t) l];
        const bool unread = l == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) chunk_gdn(m, st, L, m.gdn_index[(size_t) l], n, s);
        else {
            const int ai = m.attn_index[(size_t) l];
            if (m.stage.at < p && !unread) stage_prefetch(m, st.far_kv[(size_t) ai], p, s);
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], n, p, s, st.kq[(size_t) ai], unread, st.far_kv[(size_t) ai]);
        }
        if (!unread) chunk_ffn(m, L, n, s);
        return ck_cu(cudaMemcpyAsync(out_dev, residual(m.cs), (size_t) n * row_bytes, cudaMemcpyDeviceToDevice, s), "layer_outer out", e) &&
               cuda_ok("layer_outer layer", e);
    };
    if (st.mtp_kc != nullptr || want_cpu_mtp) {
        cb.finish_chunk = [&](int c0, int n, const uint8_t* src_dev, std::string& e) -> bool {
            if (st.mtp_kc != nullptr) {
                fill_pos3(r.pos + c0, n);
                if (!ck_cu(cudaMemcpyAsync(m.cs.tok, r.tokens + c0, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, s),
                           "layer_outer mtp tok", e) ||
                    !ck_cu(cudaMemcpyAsync(residual(m.cs), src_dev, (size_t) n * row_bytes, cudaMemcpyDeviceToDevice, s),
                           "layer_outer mtp resid", e))
                    return false;
                kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, m.cs.tok, n, H, m.cs.cat, s);
                if (!chunk_finish(m, st, n, r.pos + c0, e, pos3.data())) return false;
            }
            if (want_cpu_mtp) {
                const int skip = std::max(0, (r.n_tokens - st.cpu_mtp->kv().window_cap()) - c0);
                if (skip < n) {
                    const int take = n - skip;
                    std::vector<uint16_t> h_bf16((size_t) take * (size_t) H);
                    if (!ck_cu(cudaMemcpyAsync(h_bf16.data(), src_dev + (size_t) skip * row_bytes,
                                               (size_t) take * row_bytes, cudaMemcpyDeviceToHost, s), "layer_outer cpu_mtp", e) ||
                        !ck_cu(cudaStreamSynchronize(s), "layer_outer cpu_mtp sync", e)) return false;
                    for (int j = 0; j < take; ++j)
                        st.cpu_mtp->record_bf16_hidden(r.pos + c0 + skip + j, r.tokens[c0 + skip + j],
                                                       h_bf16.data() + (size_t) j * (size_t) H);
                }
            }
            return true;
        };
    }
    cb.progress = r.progress; cb.stop = r.stop;

    core::LayerOuterStats stats{};
    const bool ok = core::run_layer_outer_prefill(cfg, cb, &stats, err);
    m.last_prefill_spilled = stats.spilled_to_host;
    if (!ok && alias.active()) (void) cudaStreamSynchronize(s);
    std::string rel_err;
    const bool released = alias.release(rel_err, /*restore=*/true);
    if (!ok) return false;
    if (!released) { err = rel_err; return false; }
    return true;
}

}  // namespace basalt::dense
