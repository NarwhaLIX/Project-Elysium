// src/dense/moe_tier.cpp - offloaded routed-expert decode dispatch and GPU-resident moe_apply extraction.
#include "moe_tier.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"
#include "basalt/spec/leaf_shedding.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::dense {

MoeTierScratch::~MoeTierScratch() {
    if (h_idx) cudaFreeHost(h_idx);
    if (h_xn) cudaFreeHost(h_xn);
    if (h_cpu_y) cudaFreeHost(h_cpu_y);
    if (h_ptr) cudaFreeHost(h_ptr);
    if (h_start) cudaFreeHost(h_start);
    if (h_dst) cudaFreeHost(h_dst);
    if (h_tok) cudaFreeHost(h_tok);
    if (h_ng) cudaFreeHost(h_ng);
    if (d_blobs) cudaFree(d_blobs);
    if (h_blobs) cudaFreeHost(h_blobs);
    if (h_bounds) cudaFreeHost(h_bounds);
    if (d_mask_bounds) cudaFree(d_mask_bounds);
    if (h_mask_bounds) cudaFreeHost(h_mask_bounds);
    if (h_stage_bounce) cudaFreeHost(h_stage_bounce);
    if (chunk_stage_dev) cudaFree(chunk_stage_dev);
}

void MoeTierScratchDeleter::operator()(MoeTierScratch* p) const { delete p; }

bool init_moe_tier_scratch(Model& m, std::string& err) {
    if (!m.tier || m.g.moe_experts <= 0) return true;
    const int H = m.g.n_embd, E = m.g.moe_experts, K = m.g.moe_used, F = m.g.moe_ff;
    const int max_r = std::min(m.rows, core::ExpertTier::kMaxRows);
    const int max_p = max_r * K;
    const int ty = m.w.layers.empty() ? kernels::moe::kTypeNvfp4 : m.w.layers[0].experts_type;
    std::unique_ptr<MoeTierScratch, MoeTierScratchDeleter> sc(new MoeTierScratch());
    sc->max_rows = max_r;
    sc->max_pairs = max_p;
    sc->hidden = H;
    sc->n_experts = E;
    sc->blob_bytes = kernels::moe::blob_bytes(ty, H, F);
    constexpr unsigned kPin = cudaHostAllocPortable;
    constexpr unsigned kMap = cudaHostAllocPortable | cudaHostAllocMapped;
    const bool ok =
        cudaHostAlloc((void**) &sc->h_idx, (size_t) max_p * sizeof(int32_t), kPin) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_xn, (size_t) max_r * (size_t) H * sizeof(float), kMap) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_cpu_y, (size_t) max_p * (size_t) H * sizeof(float), kMap) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_ptr, (size_t) max_p * sizeof(unsigned long long), kPin) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_start, (size_t) (max_p + 2) * sizeof(int32_t), kPin) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_dst, (size_t) max_p * sizeof(int32_t), kPin) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_tok, (size_t) max_p * sizeof(int32_t), kPin) == cudaSuccess &&
        cudaHostAlloc((void**) &sc->h_ng, sizeof(int32_t), kPin) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of page-locked memory for the expert tier staging";
        return false;
    }
    m.tier_scratch = std::move(sc);
    return true;
}

bool ensure_prefill_tier_scratch(Model& m, uint64_t blob_bytes, std::string& err) {
    if (!m.tier_scratch && !init_moe_tier_scratch(m, err)) return false;
    MoeTierScratch& ts = *m.tier_scratch;
    const int E = m.g.moe_experts;
    constexpr unsigned kPin = cudaHostAllocPortable;
    if (!ts.d_blobs && cudaMalloc((void**) &ts.d_blobs, (size_t) E * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of device memory for prefill expert blob table";
        return false;
    }
    if (!ts.h_blobs && cudaHostAlloc((void**) &ts.h_blobs, (size_t) E * sizeof(unsigned long long), kPin) != cudaSuccess) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of pinned memory for prefill expert blob table";
        return false;
    }
    if (!ts.h_bounds && cudaHostAlloc((void**) &ts.h_bounds, (size_t) (E + 1) * sizeof(int32_t), kPin) != cudaSuccess) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of pinned memory for prefill expert bounds";
        return false;
    }
    if (!ts.d_mask_bounds && cudaMalloc((void**) &ts.d_mask_bounds, (size_t) (E + 1) * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of device memory for prefill expert relative bounds";
        return false;
    }
    if (!ts.h_mask_bounds && cudaHostAlloc((void**) &ts.h_mask_bounds, (size_t) (E + 1) * sizeof(int32_t), kPin) != cudaSuccess) {
        (void) cudaGetLastError();
        err = m.o.arch + ": out of pinned memory for prefill expert relative bounds";
        return false;
    }
    if (ts.h_stage_bounce_bytes < (size_t) blob_bytes) {
        if (ts.h_stage_bounce) {
            cudaFreeHost(ts.h_stage_bounce);
            ts.h_stage_bounce = nullptr;
            ts.h_stage_bounce_bytes = 0;
        }
        if (cudaHostAlloc((void**) &ts.h_stage_bounce, (size_t) blob_bytes, kPin) != cudaSuccess) {
            (void) cudaGetLastError();
            err = m.o.arch + ": out of pinned memory for prefill expert bounce buffer";
            return false;
        }
        ts.h_stage_bounce_bytes = (size_t) blob_bytes;
    }
    return true;
}

namespace {

void moe_fail(const char* what, const std::string& msg) {
    basalt::log::error("basalt dense", "%s: %s", what, msg.c_str());
    std::abort();
}

void moe_check_cuda(cudaError_t ce, const char* what) {
    if (ce != cudaSuccess) {
        basalt::log::error("basalt dense", "%s: %s", what, cudaGetErrorString(ce));
        std::abort();
    }
}

void moe_apply_resident_decode(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                               cudaStream_t s, cudaEvent_t shared_ready) {
    const Geometry& g = m.g;
    MoeScratch& ms = m.wmoe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(L.experts_type, H, F), E, H, F, L.experts_type};
    for (int t0 = 0; t0 < T; t0 += kMoeTile) {
        const int n = std::min(kMoeTile, T - t0);
        const float* x = xn + (size_t) t0 * H;
        kernels::moe::router(x, L.router, n, H, ld, ms.logits, ld, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        kernels::moe_plan(ms.idx, n, K, E, L.expert_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
        const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, n * K};
        kernels::moe::decode_experts_tile(ex, tp, x, n, ms.xh, ms.h16, ms.h_repro, ms.y, m.o.diag_residency_exact, s);
        if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
        kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
    }
}

// Deduplicates h_idx[0..n*K-1] into ascending expert order uniq[0..nu-1] and builds CSR arrays start/tok_idx/out_row.
int group_host_routes(const int32_t* h_idx, int n, int K, int E, int32_t* uniq, int* start, int* tok_idx, int* out_row) {
    const int cap = std::min(E, core::ExpertTier::kMaxK);
    std::array<int, core::ExpertTier::kMaxK> cnt{};
    const int pairs = n * K;
    for (int p = 0; p < pairs; ++p) {
        const int e = h_idx[p];
        if (e >= 0 && e < cap) ++cnt[(size_t) e];
    }
    std::array<int, core::ExpertTier::kMaxK> pos{};
    int nu = 0, total = 0;
    for (int e = 0; e < cap; ++e) {
        if (cnt[(size_t) e] == 0) continue;
        uniq[nu] = e;
        start[nu] = total;
        pos[(size_t) e] = total;
        total += cnt[(size_t) e];
        ++nu;
    }
    start[nu] = total;
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < K; ++k) {
            const int p = t * K + k;
            const int e = h_idx[p];
            if (e < 0 || e >= cap) continue;
            const int at = pos[(size_t) e]++;
            tok_idx[at] = t;
            out_row[at] = p;
        }
    }
    return nu;
}

struct TokenSpan {
    int min_tok = 31;
    uint32_t mask = 0u;
};

TokenSpan group_token_span(const int* tok_idx, int s0, int s1) {
    TokenSpan sp;
    for (int j = s0; j < s1; ++j) {
        sp.min_tok = std::min(sp.min_tok, tok_idx[j]);
        if (tok_idx[j] >= 0 && tok_idx[j] < 32) sp.mask |= (1u << tok_idx[j]);
    }
    return sp;
}

uint32_t apply_ssd_leaf_shedding(Model& m, core::ExpertTier& tier, int layer_id, int32_t* h_idx, int n, int K, int E) {
    uint32_t active = (n >= 32) ? ~0u : ((1u << n) - 1u);
    if (tier.file_homes() <= 0 || n <= 1 || m.active_shed == nullptr) return active;
    const int pairs = n * K;
    std::vector<uint8_t> tok_tier((size_t) pairs, spec::kTierRam);
    for (int p = 0; p < pairs; ++p) {
        const int e = h_idx[p];
        if (e < 0 || e >= E) { tok_tier[(size_t) p] = spec::kTierDropped; continue; }
        const auto src = tier.locate(layer_id, e);
        tok_tier[(size_t) p] = src.dev ? spec::kTierVram : src.peer ? spec::kTierPeer
                             : src.pinned ? spec::kTierRam : spec::kTierSsd;
    }
    active = spec::shed_ssd_leaves(*m.active_shed, {m.g.n_layers, (double) K * 2.0, 0.5},
                                   layer_id, h_idx, tok_tier.data(), K);
    for (int t = 0; t < n; ++t)
        if (((active >> t) & 1u) == 0u)
            for (int k = 0; k < K; ++k) h_idx[t * K + k] = -1;
    if (m.active_st) {
        m.active_st->verify_active_mask = active;
        m.active_st->verify_shed_count = m.active_shed->shed_count;
    }
    return active;
}

void sort_ssd_route_groups(const core::ExpertTier& tier, int layer_id, int32_t* uniq, int* start, int nu,
                           std::vector<int>& tok_idx, std::vector<int>& out_row) {
    if (tier.file_homes() <= 0 || nu <= 1) return;
    std::vector<spec::SsdMissKey> keys((size_t) nu);
    const core::SafetensorsExpertSource* st_src = tier.safetensors_source();
    for (int i = 0; i < nu; ++i) {
        const TokenSpan sp = group_token_span(tok_idx.data(), start[i], start[i + 1]);
        const core::ExpertEntry* ent = st_src ? st_src->expert(layer_id, uniq[i]) : nullptr;
        keys[(size_t) i] = {uniq[i], sp.min_tok, ent ? ent->slices[0].shard_idx : 0,
                            ent ? ent->slices[0].file_offset : (uint64_t) uniq[i], i};
    }
    spec::sort_ssd_misses(keys.data(), nu);
    std::vector<int32_t> u2((size_t) nu);
    std::vector<int> s2((size_t) nu + 1, 0), t2(tok_idx.size()), r2(out_row.size());
    int cur = 0;
    for (int i = 0; i < nu; ++i) {
        const int o = keys[(size_t) i].orig_idx;
        u2[(size_t) i] = uniq[o];
        s2[(size_t) i] = cur;
        for (int j = start[o]; j < start[o + 1]; ++j) {
            t2[(size_t) cur] = tok_idx[(size_t) j];
            r2[(size_t) cur++] = out_row[(size_t) j];
        }
    }
    s2[(size_t) nu] = cur;
    std::copy_n(u2.data(), nu, uniq);
    std::copy_n(s2.data(), nu + 1, start);
    tok_idx.swap(t2);
    out_row.swap(r2);
}

void stage_quarantine_reads(spec::SpecQuarantineRing* quarantine, int layer_id, const int32_t* uniq, const int* start,
                            const int* tok_idx, const core::ExpertTier::Lookup& lk, int nu) {
    if (!quarantine) return;
    for (int i = 0; i < nu; ++i) {
        if (!lk.reading[i]) continue;
        const TokenSpan sp = group_token_span(tok_idx, start[i], start[i + 1]);
        if (sp.min_tok >= 1) quarantine->stage(layer_id, uniq[i], sp.min_tok, sp.mask);
    }
}

void fill_safetensors_misses(core::ExpertTier& tier, MoeTierScratch& ts, int layer_id, int E, uint64_t blob_b,
                             const int32_t* uniq, int nu, const int* start, const int* tok_idx,
                             core::ExpertTier::Lookup& lk, spec::SpecQuarantineRing* quarantine) {
    const core::SafetensorsExpertSource* st_src = tier.safetensors_source();
    if (!st_src) return;
    const auto& ram_tab = tier.ram_table();
    const size_t base = (size_t) layer_id * (size_t) E;
    std::vector<spec::SsdMissKey> keys;
    for (int i = 0; i < nu; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i]) continue;
        const size_t idx = base + (size_t) uniq[i];
        if (idx < ram_tab.size() && ram_tab[idx] >= 0) continue;
        const TokenSpan sp = group_token_span(tok_idx, start[i], start[i + 1]);
        const core::ExpertEntry* ent = st_src->expert(layer_id, uniq[i]);
        keys.push_back({uniq[i], sp.min_tok, ent ? ent->slices[0].shard_idx : 0,
                        ent ? ent->slices[0].file_offset : 0ull, i});
        if (quarantine && sp.min_tok >= 1) quarantine->stage(layer_id, uniq[i], sp.min_tok, sp.mask);
    }
    if (keys.empty()) return;
    spec::sort_ssd_misses(keys.data(), (int) keys.size());
    const size_t need_bytes = keys.size() * (size_t) blob_b;
    if (ts.st_scratch.size() < need_bytes) ts.st_scratch.resize(need_bytes);
    std::string err;
    for (size_t slot = 0; slot < keys.size(); ++slot) {
        const int i = keys[slot].orig_idx;
        uint8_t* dst = ts.st_scratch.data() + slot * (size_t) blob_b;
        if (!st_src->read_expert_blob(layer_id, uniq[i], dst, err)) moe_fail("safetensors expert decode read", err);
        lk.host[i] = dst;
    }
}

void moe_apply_tier_decode(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                           cudaStream_t s, cudaEvent_t shared_ready) {
    const Geometry& g = m.g;
    MoeScratch& ms = m.wmoe;
    MoeTierScratch& ts = *m.tier_scratch;
    core::ExpertTier& tier = *m.tier;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    if (L.layer_id < 0) moe_fail("moe_tier decode", "layer_id unset");
    if (L.layer_id == m.lb || L.layer_id == g.n_layers) tier.begin_token(T);

    const uint64_t blob_b = kernels::moe::blob_bytes(L.experts_type, H, F);
    const kernels::moe::Experts ex{nullptr, (size_t) blob_b, E, H, F, L.experts_type};
    const int step = std::min({kMoeTile, core::ExpertTier::kMaxRows, ts.max_rows});
    const bool has_peers = !tier.peers().empty();

    std::array<int32_t, core::ExpertTier::kMaxK> uniq{};
    std::array<int, core::ExpertTier::kMaxK + 1> start{};
    std::vector<int> tok_idx((size_t) step * (size_t) K);
    std::vector<int> out_row((size_t) step * (size_t) K);
    std::vector<uint8_t> upload_mask((size_t) step * (size_t) K);
    std::vector<int32_t> peer_kind;
    if (has_peers) peer_kind.resize((size_t) step * (size_t) K);

    std::string err;
    for (int t0 = 0; t0 < T; t0 += step) {
        const int n = std::min(step, T - t0);
        const int pairs = n * K;
        const float* x = xn + (size_t) t0 * H;

        kernels::moe::router(x, L.router, n, H, ld, ms.logits, ld, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        moe_check_cuda(cudaMemcpyAsync(ts.h_idx, ms.idx, (size_t) pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, s),
                       "moe_tier idx D2H");
        moe_check_cuda(cudaMemcpyAsync(ts.h_xn, x, (size_t) n * (size_t) H * sizeof(float), cudaMemcpyDeviceToHost, s),
                       "moe_tier x D2H");
        moe_check_cuda(cudaStreamSynchronize(s), "moe_tier route sync");

        const uint32_t shed_act_m = apply_ssd_leaf_shedding(m, tier, L.layer_id, ts.h_idx, n, K, E);
        const int nu = group_host_routes(ts.h_idx, n, K, E, uniq.data(), start.data(), tok_idx.data(), out_row.data());
        if (n > 1) sort_ssd_route_groups(tier, L.layer_id, uniq.data(), start.data(), nu, tok_idx, out_row);
        core::ExpertTier::Lookup lk;
        if (!tier.lookup(L.layer_id, uniq.data(), nu, lk, err)) moe_fail("moe_tier lookup", err);
        TierDecodeReadsGuard reads_guard{tier, s, m.active_quarantine};
        stage_quarantine_reads(m.active_quarantine, L.layer_id, uniq.data(), start.data(), tok_idx.data(), lk, nu);

        // Fetch pinned misses into VRAM (non-evicting scratch / LRU slots) BEFORE lazy safetensors fallback.
        const int fetched = tier.fetch_rows(L.layer_id, lk, start.data());
        if (has_peers) {
            // Peer-fetched entries require armed peer execution; fall back to CPU via lk.host[i] when not armed.
            for (int i = 0; i < nu; ++i)
                if (lk.peer[i] && lk.fetched[i]) lk.peer[i] = nullptr;
        }
        fill_safetensors_misses(tier, ts, L.layer_id, E, blob_b, uniq.data(), nu, start.data(), tok_idx.data(), lk, m.active_quarantine);

        // Overlap: start CPU misses first while launching peer GPU(s) and main GPU TilePlan.
        tier.start_cpu_rows(L.layer_id, ts.h_xn, lk, start.data(), tok_idx.data(), out_row.data(), ts.h_cpu_y, false);

        std::vector<core::PeerExperts*> launched_peers;
        if (has_peers) {
            const auto& f = tier.fmt(L.layer_id);
            const kernels::NativeExpertLayout lay = kernels::native_expert_layout(f.gu_type, f.d_type, H, F);
            for (size_t c = 0; c < tier.peers().size(); ++c) {
                core::PeerExperts* pc = tier.peers()[c].get();
                if (!pc) continue;
                std::fill(peer_kind.begin(), peer_kind.begin() + pairs, 0);
                bool any_c = false;
                for (int i = 0; i < nu; ++i) {
                    if (!lk.peer[i] || tier.home_card(L.layer_id, uniq[i]) != (int) c) continue;
                    for (int j = start[i]; j < start[i + 1]; ++j) peer_kind[(size_t) out_row[(size_t) j]] = 2;
                    any_c = true;
                }
                if (any_c) {
                    if (!pc->launch_layout(L.layer_id, lay, ts.h_xn, ts.h_idx, n, K, peer_kind.data(), err, ts.h_cpu_y))
                        moe_fail("moe_tier peer launch", err);
                    launched_peers.push_back(pc);
                }
            }
        }

        int g_groups = 0, g_entries = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            ts.h_ptr[g_groups] = (unsigned long long) (uintptr_t) lk.dev[i];
            ts.h_start[g_groups] = g_entries;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                ts.h_dst[g_entries] = out_row[(size_t) j];
                ts.h_tok[g_entries] = tok_idx[(size_t) j];
                ++g_entries;
            }
            ++g_groups;
        }
        ts.h_start[g_groups] = g_entries;
        ts.h_start[g_groups + 1] = g_entries;
        *ts.h_ng = g_groups;

        if (fetched > 0 && !tier.await_fetch(s, err)) moe_fail("moe_tier await_fetch", err);
        if (g_groups > 0) {
            moe_check_cuda(cudaMemcpyAsync(ms.ptr, ts.h_ptr, (size_t) g_groups * sizeof(unsigned long long),
                                           cudaMemcpyHostToDevice, s), "moe_tier ptr H2D");
            moe_check_cuda(cudaMemcpyAsync(ms.start, ts.h_start, (size_t) (g_groups + 2) * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s), "moe_tier start H2D");
            moe_check_cuda(cudaMemcpyAsync(ms.n_groups, ts.h_ng, sizeof(int32_t), cudaMemcpyHostToDevice, s),
                           "moe_tier ng H2D");
            moe_check_cuda(cudaMemcpyAsync(ms.dst, ts.h_dst, (size_t) g_entries * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s), "moe_tier dst H2D");
            moe_check_cuda(cudaMemcpyAsync(ms.tok, ts.h_tok, (size_t) g_entries * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, s), "moe_tier tok H2D");
            const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, g_entries};
            kernels::moe::decode_experts_tile(ex, tp, x, n, ms.xh, ms.h16, ms.h_repro, ms.y, m.o.diag_residency_exact, s);
        }
        if (fetched > 0) tier.release_fetch(s);

        tier.finish_cpu();
        bool any_reading = false;
        for (int i = 0; i < nu; ++i) any_reading = any_reading || lk.reading[i];
        if (any_reading && !tier.run_reading_cpu(L.layer_id, ts.h_xn, lk, start.data(), tok_idx.data(), out_row.data(),
                                                 ts.h_cpu_y, err))
            moe_fail("moe_tier reading cpu", err);
        reads_guard.done = true;
        for (core::PeerExperts* pc : launched_peers)
            if (!pc->finish(ts.h_cpu_y, err)) moe_fail("moe_tier peer finish", err);

        // Upload strictly CPU/peer/dropped/shed output rows to ms.y without touching GPU-computed rows.
        std::fill(upload_mask.begin(), upload_mask.begin() + pairs, 0);
        for (int t = 0; t < n; ++t) {
            if (((shed_act_m >> t) & 1u) != 0u) continue;
            for (int k = 0; k < K; ++k) {
                const int r = t * K + k;
                std::memset(ts.h_cpu_y + (size_t) r * (size_t) H, 0, (size_t) H * sizeof(float));
                upload_mask[(size_t) r] = 1;
            }
        }
        for (int i = 0; i < nu; ++i) {
            if (lk.dev[i]) continue;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                const int r = out_row[(size_t) j];
                if (lk.dropped[i]) std::memset(ts.h_cpu_y + (size_t) r * (size_t) H, 0, (size_t) H * sizeof(float));
                upload_mask[(size_t) r] = 1;
            }
        }
        for (int p0 = 0; p0 < pairs;) {
            if (!upload_mask[(size_t) p0]) {
                ++p0;
                continue;
            }
            int p1 = p0 + 1;
            while (p1 < pairs && upload_mask[(size_t) p1]) ++p1;
            moe_check_cuda(cudaMemcpyAsync(ms.y + (size_t) p0 * (size_t) H, ts.h_cpu_y + (size_t) p0 * (size_t) H,
                                           (size_t) (p1 - p0) * (size_t) H * sizeof(float), cudaMemcpyHostToDevice, s),
                           "moe_tier cpu_y H2D");
            p0 = p1;
        }

        if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
        kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        tier.mark_gap(s);
        tier.promote(L.layer_id, lk);
        tier.pump(-1, 2);
    }
}

}  // namespace

void moe_apply_dispatch(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                        bool chunk, cudaStream_t s, cudaEvent_t shared_ready) {
    if (chunk) {
        if (m.tier && L.experts == nullptr) moe_apply_tier_chunk(m, L, resid, xn, shared, T, s, shared_ready);
        else moe_apply_chunk(m, L, resid, xn, shared, T, s, shared_ready);
        return;
    }
    if (!m.tier || L.experts != nullptr) {
        moe_apply_resident_decode(m, L, resid, xn, shared, T, s, shared_ready);
        return;
    }
    moe_apply_tier_decode(m, L, resid, xn, shared, T, s, shared_ready);
}

}  // namespace basalt::dense
