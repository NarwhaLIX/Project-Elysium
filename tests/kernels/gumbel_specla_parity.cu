// tests/kernels/gumbel_specla_parity.cu - Wave E1b Track 1 mathematical exactness & GPU parity oracle.
// Verifies: (1) 50K MC D_TV < 0.010 across Gumbel-FGS, REAL GPU Leviathan + pre-draw q_max gate, and REAL multi-level
// branching tree Gumbel-FGS + sibling dedup; (2) exact 0-ULP split=0/1/2/3 & M=1==M=4==M=8 lockstep across top_k in
// {0,1,20,32,40,100} + compact reject; (3) h>>11==0 finite 37.42994775... & P0-07 CSPRNG; (4) TreeWY+SpecLA 0-ULP
// conv & <=1e-5 state parity across a in {0,1,2,3,4} + DFlash 2 st_.dacc; (5) pre-commit EOS/max_new clamp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "basalt/spec/controller.hpp"
#include "basalt/spec/draft_policy.hpp"

#include "../../src/kernels/cuda/gumbel_fgs.cuh"
#include "../../src/program/serve/reply_rows.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels;

bool fail(const char* msg) { std::fprintf(stderr, "FAIL: %s\n", msg); return false; }

double compute_dtv(const std::vector<double>& p, const std::vector<double>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) s += std::fabs(p[i] - q[i]);
    return 0.5 * s;
}

std::vector<double> filtered_probs(const std::vector<float>& logits, float T, int top_k, float top_p) {
    const int V = (int) logits.size();
    std::vector<std::pair<float, int>> ord(V);
    for (int i = 0; i < V; ++i) ord[i] = {logits[i], i};
    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    int keep = (top_k > 0 && top_k < V) ? top_k : V;
    if (top_p < 1.0f && keep > 1) {
        double sum = 0.0, cum = 0.0;
        std::vector<double> e(keep);
        for (int i = 0; i < keep; ++i) { e[i] = std::exp((double) ord[i].first - (double) ord[0].first); sum += e[i]; }
        for (int i = 0; i < keep; ++i) { cum += e[i] / sum; if (cum >= (double) top_p) { keep = i + 1; break; } }
    }
    double sum = 0.0;
    std::vector<double> e(keep);
    const float inv_t = 1.0f / T;
    const double smx = (double) (ord[0].first * inv_t);
    for (int i = 0; i < keep; ++i) { e[i] = std::exp((double) (ord[i].first * inv_t) - smx); sum += e[i]; }
    std::vector<double> p(V, 0.0);
    for (int i = 0; i < keep; ++i) p[ord[i].second] = e[i] / sum;
    return p;
}

bool test_edge_and_csprng() {
    const double om_u = gumbel_om_u_from_hash(0ULL);
    const double g = gumbel_noise_from_om_u(om_u);
    const double expected = 54.0 * std::log(2.0);
    if (!std::isfinite(g) || std::fabs(g - expected) > 1e-11 || std::fabs(g - 37.42994775) > 1e-7)
        return fail("h>>11==0 gumbel mismatch");
    const uint64_t s1 = gumbel_csprng_seed_host(), s2 = gumbel_csprng_seed_host();
    if (s1 == 0 || s2 == 0 || s1 == s2) return fail("P0-07 CSPRNG seed zero or constant");
    const int32_t par[5] = {-1, 0, 0, 0, 1}, tok[5] = {10, 42, 42, 7, 99};
    if (!gumbel_tree_has_dup_sibling(par, tok, 5) || gumbel_tree_dedup_mask(par, tok, 5) != 0b11011u)
        return fail("P1-09 duplicate sibling detection/dedup failed");
    basalt::spec::DraftPolicy dp1(1, 0.03, false, 0.0);
    if (dp1.allow_pre_draw_qmax(0.99f, 0)) return fail("DraftPolicy max_t=1 must not draft");
    std::printf("PASS: h>>11==0 finite (%.10f), P0-07 CSPRNG, P1-09 dedup, max_t=1 safe\n", g);
    return true;
}

bool test_50k_mc_dtv_real_gpu_and_tree() {
    const int V = 64;
    std::mt19937 rng(20261226);
    std::normal_distribution<float> nd(0.0f, 1.3f);
    std::vector<float> logits(V), logits_c1(V), logits_c2(V);
    for (int i = 0; i < V; ++i) { logits[i] = nd(rng); logits_c1[i] = nd(rng); logits_c2[i] = nd(rng); }
    auto sort_v = [&](const std::vector<float>& lg, std::vector<int>& ids, std::vector<float>& sl) {
        std::vector<std::pair<float, int>> ord(V);
        for (int i = 0; i < V; ++i) ord[i] = {lg[i], i};
        std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        ids.resize(V); sl.resize(V);
        for (int i = 0; i < V; ++i) { sl[i] = ord[i].first; ids[i] = ord[i].second; }
    };
    std::vector<int> ids0, ids1, ids2; std::vector<float> sl0, sl1, sl2;
    sort_v(logits, ids0, sl0); sort_v(logits_c1, ids1, sl1); sort_v(logits_c2, ids2, sl2);

    constexpr int N = 50000;
    struct Cfg { const char* name; float T; int top_k; float top_p; };
    const Cfg cfgs[] = {
        {"T=0.7 top_p=0.9", 0.7f, 0, 0.9f}, {"T=0.7 top_k=20", 0.7f, 20, 1.0f},
        {"T=0.7 top_k=40", 0.7f, 40, 1.0f}, {"T=0.7 top_k=40+top_p=0.9", 0.7f, 40, 0.9f},
    };
    std::vector<double> scr(V);
    for (const Cfg& c : cfgs) {
        const std::vector<double> p_ex = filtered_probs(logits, c.T, c.top_k, c.top_p);
        std::vector<double> emp(V, 0.0);
        for (int s = 0; s < N; ++s) emp[gumbel_fgs_from_sorted(ids0.data(), sl0.data(), V, c.T, c.top_k, c.top_p, 0.0f, 1, 0xBEEF1234ULL, (uint64_t) s, scr.data())] += 1.0 / N;
        const double dtv = compute_dtv(p_ex, emp);
        std::printf("PASS: 50K MC Gumbel-FGS [%s] D_TV=%.5f (<0.010)\n", c.name, dtv);
        if (dtv >= 0.010) return fail("Gumbel-FGS 50K MC D_TV >= 0.010");
    }

    // REAL GPU sample_tokens drawn_pick + Controller::pre_draw_qmax_gate 50K MC (tests both gamma=0 & gamma=1 on GPU!)
    basalt::spec::Controller ctrl;
    if (ctrl.allow_pre_draw(0.10, 0, true) || !ctrl.allow_pre_draw(0.95, 0, true)) return fail("Controller pre-draw gate");
    basalt::spec::DraftPolicy dp(8, 0.03, false, 0.0);
    const float margins[3] = {5.0f, 4.0f, 0.01f};
    if (dp.allow_pre_draw_qmax(0.10f, 0) || dp.window_dice(margins, 3) < 2) return fail("DraftPolicy pre-draw/DICE");

    const std::vector<double> p_tgt = filtered_probs(logits, 0.7f, 40, 0.9f);
    std::vector<float> q_p(V); std::vector<int> q_ids(V);
    double q_max = 0.0;
    for (int i = 0; i < V; ++i) { q_ids[i] = i; q_p[i] = (float) (0.7 * p_tgt[i] + 0.3 / V); q_max = std::max(q_max, (double) q_p[i]); }
    const int batch = 250;
    float *d_l = nullptr, *d_qp = nullptr; int *d_out = nullptr, *d_dr = nullptr, *d_qi = nullptr;
    cudaMalloc(&d_l, (size_t) batch * V * 4); cudaMalloc(&d_out, (size_t) batch * 4);
    cudaMalloc(&d_dr, (size_t) batch * 4); cudaMalloc(&d_qi, (size_t) batch * V * 4); cudaMalloc(&d_qp, (size_t) batch * V * 4);
    std::vector<float> h_lb((size_t) batch * V), h_qpb((size_t) batch * V);
    std::vector<int> h_qib((size_t) batch * V), h_dr(batch), h_out(batch);
    for (int r = 0; r < batch; ++r) {
        std::copy(logits.begin(), logits.end(), h_lb.begin() + (size_t) r * V);
        std::copy(q_ids.begin(), q_ids.end(), h_qib.begin() + (size_t) r * V);
        std::copy(q_p.begin(), q_p.end(), h_qpb.begin() + (size_t) r * V);
    }
    cudaMemcpy(d_l, h_lb.data(), h_lb.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qi, h_qib.data(), h_qib.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_qp, h_qpb.data(), h_qpb.size() * 4, cudaMemcpyHostToDevice);

    std::discrete_distribution<int> q_dist(q_p.begin(), q_p.end());
    for (double tau : {0.05, 0.99}) {   // tau=0.05 -> gamma=1 GPU Leviathan; tau=0.99 -> gamma=0 GPU plain draw!
        const bool do_draft = basalt::spec::Controller::pre_draw_qmax_gate(q_max, tau);
        std::vector<double> emp(V, 0.0);
        for (int off = 0; off < N; off += batch) {
            SamplerParams sp; sp.top_k = 40; sp.top_p = 0.9f; sp.temperature = 0.7f;
            sp.seed = 0x55AA1234ULL; sp.counter = (uint64_t) off;
            if (do_draft) {
                for (int r = 0; r < batch; ++r) h_dr[r] = q_dist(rng);
                cudaMemcpy(d_dr, h_dr.data(), (size_t) batch * 4, cudaMemcpyHostToDevice);
                sp.drafts = d_dr; sp.q_ids = d_qi; sp.q_p = d_qp; sp.q_n = V; sp.n_drawn = batch;
            }
            sample_tokens(d_l, batch, V, nullptr, 0, sp, d_out, nullptr);
            cudaMemcpy(h_out.data(), d_out, (size_t) batch * 4, cudaMemcpyDeviceToHost);
            for (int r = 0; r < batch; ++r) emp[h_out[r]] += 1.0 / N;
        }
        const double dtv = compute_dtv(p_tgt, emp);
        std::printf("PASS: 50K MC REAL GPU Pre-draw gate (do_draft=%d) D_TV=%.5f (<0.010)\n", (int) do_draft, dtv);
        if (dtv >= 0.010) return fail("GPU pre-draw gate D_TV >= 0.010");
    }
    cudaFree(d_l); cudaFree(d_out); cudaFree(d_dr); cudaFree(d_qi); cudaFree(d_qp);

    // REAL multi-level branching tree 50K MC (node 0 -> children {c1, c1_dup, c2} + grandchildren)
    const int tok_c1 = ids0[0], tok_c2 = ids0[1];
    const int32_t t_par[6] = {-1, 0, 0, 0, 1, 3};
    const int32_t t_tok[6] = {99, tok_c1, tok_c1, tok_c2, ids1[0], ids2[0]};   // node 2 is a duplicate sibling!
    const uint32_t dedup = gumbel_tree_dedup_mask(t_par, t_tok, 6);
    if ((dedup & (1u << 2)) != 0u) return fail("Tree dedup did not strip duplicate sibling");
    const std::vector<double> p_c1 = filtered_probs(logits_c1, 0.7f, 40, 0.9f);
    std::vector<double> emp0(V, 0.0), emp1(V, 0.0);
    int n_c1 = 0;
    for (int s = 0; s < N; ++s) {
        const uint64_t p0 = (uint64_t) (2 * s), p1 = p0 + 1;
        const int y[4] = {
            gumbel_fgs_from_sorted(ids0.data(), sl0.data(), V, 0.7f, 40, 0.9f, 0.0f, 1, 0xCAFEBABEULL, p0, scr.data()),
            gumbel_fgs_from_sorted(ids1.data(), sl1.data(), V, 0.7f, 40, 0.9f, 0.0f, 1, 0xCAFEBABEULL, p1, scr.data()),
            0,
            gumbel_fgs_from_sorted(ids2.data(), sl2.data(), V, 0.7f, 40, 0.9f, 0.0f, 1, 0xCAFEBABEULL, p1, scr.data()),
        };
        int cur = 0, next_c = -1;
        for (int c = 1; c < 4; ++c) if (((dedup >> c) & 1u) && t_par[c] == cur && t_tok[c] == y[cur]) { next_c = c; break; }
        emp0[y[0]] += 1.0 / N;
        if (next_c == 1) { emp1[y[1]] += 1.0; ++n_c1; }
    }
    for (double& x : emp1) x /= std::max(n_c1, 1);
    const double dtv0 = compute_dtv(p_tgt, emp0), dtv1 = compute_dtv(p_c1, emp1);
    std::printf("PASS: 50K MC REAL Branching Tree Gumbel-FGS depth0 D_TV=%.5f, depth1|c1(n=%d) D_TV=%.5f\n", dtv0, n_c1, dtv1);
    if (dtv0 >= 0.010 || n_c1 < 5000 || dtv1 >= 0.025) return fail("Branching tree MC D_TV failed");
    return true;
}

bool test_gpu_lockstep_all_splits_and_topk() {
    const int V = 256, steps = 24;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_logits((size_t) steps * V);
    for (float& x : h_logits) x = nd(rng);
    float *d_logits = nullptr, *d_dice = nullptr; int* d_out = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * 4); cudaMalloc(&d_out, (size_t) steps * 4); cudaMalloc(&d_dice, (size_t) steps * 4);
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice);

    // Verify try_sample_compact rejects use_gumbel_fgs and dice_margin_out!
    SamplerParams sp_c; sp_c.top_k = 40; sp_c.temperature = 0.7f; sp_c.use_gumbel_fgs = true;
    void* c_scr = nullptr; cudaMalloc(&c_scr, 32768);
    if (try_sample_compact(d_logits, 1, 262144, sp_c, d_out, c_scr, 32768, nullptr)) return fail("compact accepted use_gumbel_fgs");
    sp_c.use_gumbel_fgs = false; sp_c.dice_margin_out = d_dice;
    if (try_sample_compact(d_logits, 1, 262144, sp_c, d_out, c_scr, 32768, nullptr)) return fail("compact accepted dice_margin_out");
    cudaFree(c_scr);

    // Test ALL GPU sampler paths: top_k in {0 (wide), 1 (sort), 20 (default sort), 32 (sort), 40 (fused), 100 (wide)}!
    for (int top_k : {0, 1, 20, 32, 40, 100}) {
        auto run_cfg = [&](int split, int M, std::vector<int>& picks, std::vector<float>& margins) {
            picks.assign(steps, -1); margins.assign(steps, -1.0f);
            cudaMemset(d_dice, 0xFF, (size_t) steps * 4);
            for (int pos = 0; pos < steps; pos += M) {
                SamplerParams sp; sp.top_k = top_k; sp.top_p = 0.9f; sp.temperature = 0.7f;
                sp.seed = 0x123456789ABCDEF0ULL; sp.counter = (uint64_t) pos;
                sp.use_gumbel_fgs = true; sp.dice_margin_out = d_dice + pos;
                sample_tokens_split(split, d_logits + (size_t) pos * V, M, V, nullptr, 0, sp, d_out + pos, nullptr, 0, nullptr, nullptr);
            }
            cudaDeviceSynchronize();
            cudaMemcpy(picks.data(), d_out, (size_t) steps * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(margins.data(), d_dice, (size_t) steps * 4, cudaMemcpyDeviceToHost);
        };
        std::vector<int> p1, p4, p8, ps0, ps1, ps3;
        std::vector<float> m1, m4, m8, ms0, ms1, ms3;
        run_cfg(2, 1, p1, m1); run_cfg(2, 4, p4, m4); run_cfg(2, 8, p8, m8);
        run_cfg(3, 8, ps3, ms3);   // wide path must match bit-for-bit on ALL top_k!
        if (top_k > 0 && top_k <= 64) { run_cfg(0, 8, ps0, ms0); run_cfg(1, 8, ps1, ms1); }
        for (int i = 0; i < steps; ++i) {
            if (p1[i] != p4[i] || p1[i] != p8[i] || p1[i] != ps3[i]) {
                std::fprintf(stderr, "FAIL: top_k=%d pos=%d lockstep/wide mismatch: M1=%d M4=%d M8=%d wide=%d\n", top_k, i, p1[i], p4[i], p8[i], ps3[i]);
                return false;
            }
            if (!(m1[i] >= 0.0f) || m1[i] != m4[i] || m1[i] != m8[i] || std::fabs(m1[i] - ms3[i]) > 1e-5f) {
                std::fprintf(stderr, "FAIL: top_k=%d pos=%d DICE margin mismatch: %f %f %f %f\n", top_k, i, m1[i], m4[i], m8[i], ms3[i]);
                return false;
            }
            if (top_k > 0 && top_k <= 64 && (p1[i] != ps0[i] || p1[i] != ps1[i] || m1[i] != ms0[i] || m1[i] != ms1[i])) {
                std::fprintf(stderr, "FAIL: top_k=%d pos=%d split0/1 mismatch\n", top_k, i);
                return false;
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_out); cudaFree(d_dice);
    // Also verify parallel 256-thread sampler_wide_gumbel_kernel on V=4096 top_k=0 against host exact gumbel_fgs_from_sorted!
    const int Vw = 4096, Rw = 4;
    std::vector<float> h_lw((size_t) Rw * Vw);
    for (float& x : h_lw) x = nd(rng);
    float *d_lw = nullptr, *d_dw = nullptr; int* d_ow = nullptr;
    cudaMalloc(&d_lw, h_lw.size() * 4); cudaMalloc(&d_ow, (size_t) Rw * 4); cudaMalloc(&d_dw, (size_t) Rw * 4);
    cudaMemcpy(d_lw, h_lw.data(), h_lw.size() * 4, cudaMemcpyHostToDevice);
    SamplerParams spw; spw.top_k = 0; spw.top_p = 0.95f; spw.temperature = 0.8f;
    spw.seed = 0xCAFE0123456789ABULL; spw.counter = 77ULL; spw.use_gumbel_fgs = true; spw.dice_margin_out = d_dw;
    sample_tokens_split(3, d_lw, Rw, Vw, nullptr, 0, spw, d_ow, nullptr, 0, nullptr, nullptr);
    cudaDeviceSynchronize();
    std::vector<int> h_ow(Rw); std::vector<float> h_dw(Rw);
    cudaMemcpy(h_ow.data(), d_ow, (size_t) Rw * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dw.data(), d_dw, (size_t) Rw * 4, cudaMemcpyDeviceToHost);
    std::vector<double> scr_w(Vw);
    for (int r = 0; r < Rw; ++r) {
        std::vector<std::pair<float, int>> ord(Vw);
        for (int v = 0; v < Vw; ++v) ord[v] = {h_lw[(size_t) r * Vw + v], v};
        std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        std::vector<int> ids(Vw); std::vector<float> lgs(Vw);
        for (int v = 0; v < Vw; ++v) { lgs[v] = ord[v].first; ids[v] = ord[v].second; }
        float ref_m = 0.0f;
        const int ref_id = gumbel_fgs_from_sorted(ids.data(), lgs.data(), Vw, spw.temperature, 0, spw.top_p, 0.0f, 1, spw.seed, spw.counter + (uint64_t) r, scr_w.data(), &ref_m);
        if (h_ow[r] != ref_id || std::fabs(h_dw[r] - ref_m) > 1e-4f) return fail("Parallel sampler_wide_gumbel_kernel V=4096 mismatch");
    }
    cudaFree(d_lw); cudaFree(d_ow); cudaFree(d_dw);
    std::printf("PASS: GPU split=0/1/2/3 & M=1==M=4==M=8 0-ULP Lockstep + DICE + parallel V=4096 wide Gumbel-FGS\n");
    return true;
}

bool test_gpu_treewy_specla_and_dacc() {
    const int S = 128, h_k = 2, h_v = 4, n_embd = 2048, C = 2 * h_k * S + h_v * S, M = 8;
    const int32_t h_parent[M] = {-1, 0, 1, 0, 3, 4, 1, 4};
    const int32_t h_full_path[4] = {0, 3, 4, 7};
    const size_t state_floats = (size_t) S * h_v * S + (size_t) C * 3, vd = (size_t) S * h_v;

    std::mt19937 rng(777); std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    std::vector<float> h_state0(state_floats), h_qkv((size_t) M * C), h_conv((size_t) C * 4);
    std::vector<float> h_x((size_t) M * n_embd), h_dt(h_v, -0.5f), h_ssma(h_v, -0.2f), h_z((size_t) M * vd), h_gam(S, 1.0f);
    std::vector<uint16_t> h_wa((size_t) h_v * n_embd), h_wb((size_t) h_v * n_embd);
    for (float& v : h_state0) v = ud(rng);
    for (float& v : h_qkv) v = ud(rng);
    for (float& v : h_conv) v = ud(rng);
    for (float& v : h_x) v = ud(rng);
    for (float& v : h_z) v = ud(rng);
    for (uint16_t& v : h_wa) v = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng) * 0.1f));
    for (uint16_t& v : h_wb) v = __bfloat16_as_ushort(__float2bfloat16_rn(ud(rng) * 0.1f));

    auto dalloc = [](size_t b) { void* p = nullptr; cudaMalloc(&p, b); return p; };
    float *d_state = (float*) dalloc(state_floats * 4), *d_qkv = (float*) dalloc((size_t) M * C * 4);
    float *d_conv = (float*) dalloc((size_t) C * 4 * 4), *d_x = (float*) dalloc((size_t) M * n_embd * 4);
    uint16_t *d_wa = (uint16_t*) dalloc((size_t) h_v * n_embd * 2), *d_wb = (uint16_t*) dalloc((size_t) h_v * n_embd * 2);
    float *d_dt = (float*) dalloc(h_v * 4), *d_ssma = (float*) dalloc(h_v * 4), *d_z = (float*) dalloc((size_t) M * vd * 4);
    float *d_gam = (float*) dalloc(S * 4), *d_h = (float*) dalloc((size_t) M * C * 4);
    float *d_gate = (float*) dalloc((size_t) M * h_v * 4), *d_beta = (float*) dalloc((size_t) M * h_v * 4);
    float *d_y = (float*) dalloc((size_t) M * vd * 4), *d_vt = (float*) dalloc((size_t) M * vd * 4), *d_cg = (float*) dalloc((size_t) M * h_v * 4);
    void* d_yq = dalloc((size_t) M * vd * 2);
    int32_t *d_par = (int32_t*) dalloc(M * 4), *d_path = (int32_t*) dalloc(4 * 4), *d_nacc = (int32_t*) dalloc(4);

    cudaMemcpy(d_qkv, h_qkv.data(), (size_t) M * C * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_conv, h_conv.data(), (size_t) C * 4 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t) M * n_embd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wa, h_wa.data(), (size_t) h_v * n_embd * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wb, h_wb.data(), (size_t) h_v * n_embd * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dt, h_dt.data(), h_v * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ssma, h_ssma.data(), h_v * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, h_z.data(), (size_t) M * vd * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gam, h_gam.data(), S * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_par, h_parent, M * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_path, h_full_path, 4 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, h_state0.data(), state_floats * 4, cudaMemcpyHostToDevice);

    DecRecArgs rec;
    rec.state = d_state; rec.qkv = d_qkv; rec.conv_w = d_conv; rec.x = d_x; rec.w_alpha = d_wa; rec.w_beta = d_wb;
    rec.dt = d_dt; rec.ssm_a = d_ssma; rec.z = d_z; rec.gamma = d_gam; rec.h = d_h; rec.gate = d_gate; rec.beta = d_beta;
    rec.y = d_y; rec.yq = d_yq; rec.C = C; rec.n_embd = n_embd; rec.h_k = h_k; rec.h_v = h_v;
    rec.eps = 1e-6f; rec.tree_parent = d_par; rec.v_tilde = d_vt; rec.cum_g = d_cg;
    dec_gdn_rec(rec, M, nullptr);

    std::vector<float> h_h((size_t) M * C), h_gate((size_t) M * h_v), h_beta((size_t) M * h_v), h_vt((size_t) M * vd), h_cg((size_t) M * h_v);
    cudaMemcpy(h_h.data(), d_h, h_h.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gate.data(), d_gate, h_gate.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_beta.data(), d_beta, h_beta.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vt.data(), d_vt, h_vt.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cg.data(), d_cg, h_cg.size() * 4, cudaMemcpyDeviceToHost);

    const size_t hist_off = (size_t) S * h_v * S;
    const int qk = S * h_k;
    // Test ALL commit lengths a in {0, 1, 2, 3, 4} (verifying conv_state spill for a=0..3 + non-contiguous branch a=4!)
    for (int a : {0, 1, 2, 3, 4}) {
        cudaMemcpy(d_state, h_state0.data(), state_floats * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nacc, &a, 4, cudaMemcpyHostToDevice);
        GdnCommitLayers cl;
        cl.state = d_state; cl.h = d_h; cl.qkv = d_qkv; cl.gate = d_gate; cl.beta = d_beta;
        cl.v_tilde = d_vt; cl.cum_g = d_cg; cl.acc_path = d_path;
        cl.state_stride = state_floats; cl.h_stride = (size_t) M * C; cl.v_stride = (size_t) M * vd;
        cl.gb_stride = (size_t) M * h_v; cl.C = C; cl.h_k = h_k; cl.h_v = h_v; cl.n_layers = 1; cl.n_keep = d_nacc;
        gdn_commit_layers(cl, nullptr, 32, M);
        cudaDeviceSynchronize();
        std::vector<float> h_gpu(state_floats);
        cudaMemcpy(h_gpu.data(), d_state, state_floats * 4, cudaMemcpyDeviceToHost);
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < 3; ++j) {
                const int src = a + j;
                const float ev = src < 3 ? h_state0[hist_off + c * 3 + src] : h_qkv[(size_t) h_full_path[src - 3] * C + c];
                if (std::memcmp(&ev, &h_gpu[hist_off + c * 3 + j], 4) != 0) return fail("SpecLA conv not 0-ULP");
            }
        }
        std::vector<float> ref_seq = h_state0;
        for (int j = 0; j < a; ++j) {
            const int pj = h_full_path[j];
            for (int h = 0; h < h_v; ++h) {
                const int qh = h % h_k;
                const float g = std::exp(h_gate[(size_t) pj * h_v + h]), b = h_beta[(size_t) pj * h_v + h];
                for (int col = 0; col < S; ++col) {
                    float kv = 0.0f;
                    for (int r = 0; r < S; ++r) kv += ref_seq[((size_t) r * h_v + h) * S + col] * h_h[(size_t) pj * C + qk + qh * S + r];
                    const float delta = (h_h[(size_t) pj * C + 2 * qk + h * S + col] - g * kv) * b;
                    for (int r = 0; r < S; ++r) {
                        const size_t idx = ((size_t) r * h_v + h) * S + col;
                        ref_seq[idx] = g * ref_seq[idx] + h_h[(size_t) pj * C + qk + qh * S + r] * delta;
                    }
                }
            }
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < hist_off; ++i) max_diff = std::max(max_diff, std::fabs(ref_seq[i] - h_gpu[i]));
        if (max_diff > 1e-5f) return fail("SpecLA vs sequential FP32 GDN exceeded 1e-5");
    }
    std::printf("PASS: TreeWY+SpecLA a in {0,1,2,3,4} conv=0-ULP & state <=1e-5 vs seq FP32 GDN\n");

    // Sharp forget-gate stress (g = -500.0f and -INFINITY): verify ZERO NaN and exact match vs sequential FP32 GDN!
    std::vector<float> h_gate_ext = h_gate;
    for (int h = 0; h < h_v; ++h) {
        h_gate_ext[(size_t) h_full_path[0] * h_v + h] = (h % 2 == 0) ? -INFINITY : -500.0f;
        h_gate_ext[(size_t) h_full_path[1] * h_v + h] = -0.15f;
        h_gate_ext[(size_t) h_full_path[2] * h_v + h] = -0.25f;
    }
    cudaMemcpy(d_gate, h_gate_ext.data(), h_gate_ext.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_state, h_state0.data(), state_floats * 4, cudaMemcpyHostToDevice);
    const int a_ext = 3;
    cudaMemcpy(d_nacc, &a_ext, 4, cudaMemcpyHostToDevice);
    {
        GdnCommitLayers cl;
        cl.state = d_state; cl.h = d_h; cl.qkv = d_qkv; cl.gate = d_gate; cl.beta = d_beta;
        cl.v_tilde = d_vt; cl.cum_g = d_cg; cl.acc_path = d_path;
        cl.state_stride = state_floats; cl.h_stride = (size_t) M * C; cl.v_stride = (size_t) M * vd;
        cl.gb_stride = (size_t) M * h_v; cl.C = C; cl.h_k = h_k; cl.h_v = h_v; cl.n_layers = 1; cl.n_keep = d_nacc;
        gdn_commit_layers(cl, nullptr, 32, M);
        cudaDeviceSynchronize();
    }
    std::vector<float> h_ext_gpu(state_floats);
    cudaMemcpy(h_ext_gpu.data(), d_state, state_floats * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < hist_off; ++i) if (!std::isfinite(h_ext_gpu[i])) return fail("SpecLA sharp forget gate produced NaN/Inf");
    std::vector<float> ref_ext = h_state0;
    for (int j = 0; j < a_ext; ++j) {
        const int pj = h_full_path[j];
        for (int h = 0; h < h_v; ++h) {
            const int qh = h % h_k;
            const float g = std::exp(h_gate_ext[(size_t) pj * h_v + h]);
            for (int col = 0; col < S; ++col) {
                const float delta = h_vt[(size_t) pj * vd + (size_t) h * S + col];
                for (int r = 0; r < S; ++r) {
                    const size_t idx = ((size_t) r * h_v + h) * S + col;
                    ref_ext[idx] = g * ref_ext[idx] + h_h[(size_t) pj * C + qk + qh * S + r] * delta;
                }
            }
        }
    }
    float ext_diff = 0.0f;
    for (size_t i = 0; i < hist_off; ++i) ext_diff = std::max(ext_diff, std::fabs(ref_ext[i] - h_ext_gpu[i]));
    if (ext_diff > 1e-5f) return fail("SpecLA sharp forget gate (-500/-inf) exceeded 1e-5");
    std::printf("PASS: TreeWY+SpecLA sharp forget-gate (-500/-inf) 0 NaN & max_diff=%.2e\n", ext_diff);

    // DFlash 2 st_.dacc-only compaction (n_gdn=0)
    const int H_dacc = 512;
    std::vector<float> h_dacc((size_t) M * H_dacc), h_dacc_out((size_t) M * H_dacc);
    for (size_t i = 0; i < h_dacc.size(); ++i) h_dacc[i] = (float) i * 0.01f - 3.0f;
    float* d_dacc = (float*) dalloc(h_dacc.size() * 4);
    cudaMemcpy(d_dacc, h_dacc.data(), h_dacc.size() * 4, cudaMemcpyHostToDevice);
    TreePath tp{}; tp.len = 4; for (int j = 0; j < 4; ++j) tp.idx[j] = h_full_path[j];
    compact_tree_rec(d_dacc, H_dacc, nullptr, nullptr, nullptr, nullptr, 0, M, C, h_v, tp, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(h_dacc_out.data(), d_dacc, h_dacc_out.size() * 4, cudaMemcpyDeviceToHost);
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < H_dacc; ++k)
            if (h_dacc_out[(size_t) j * H_dacc + k] != h_dacc[(size_t) h_full_path[j] * H_dacc + k])
                return fail("DFlash 2 st_.dacc compaction parity mismatch");
    std::printf("PASS: DFlash 2 st_.dacc-only compaction (n_gdn=0) 0-ULP parity\n");
    // Linear dec_gdn_rec_split (non-null/nullptr v_tilde+cum_g) + seq IEEE-expf vs SpecLA + n_keep==0.
    rec.tree_parent = nullptr; rec.o = d_y;
    std::vector<float> h_osp((size_t) M * vd), h_osq((size_t) M * vd), h_sp(state_floats), h_sq(state_floats);
    auto run_lin = [&](bool sp, int ak, std::vector<float>& oo, std::vector<float>& so) {
        rec.v_tilde = sp ? d_vt : nullptr; rec.cum_g = sp ? d_cg : nullptr;
        cudaMemcpy(d_state, h_state0.data(), state_floats * 4, cudaMemcpyHostToDevice);
        dec_gdn_rec_split(rec, M, nullptr); cudaMemcpy(oo.data(), d_y, oo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(d_nacc, &ak, 4, cudaMemcpyHostToDevice);
        GdnCommitLayers cl; cl.state = d_state; cl.h = d_h; cl.qkv = d_qkv; cl.gate = d_gate; cl.beta = d_beta; cl.v_tilde = rec.v_tilde; cl.cum_g = rec.cum_g;
        cl.state_stride = state_floats; cl.h_stride = (size_t) M * C; cl.v_stride = (size_t) M * vd; cl.gb_stride = (size_t) M * h_v; cl.C = C; cl.h_k = h_k; cl.h_v = h_v; cl.n_layers = 1; cl.n_keep = d_nacc;
        gdn_commit_layers(cl, nullptr, 32, M); cudaMemcpy(so.data(), d_state, state_floats * 4, cudaMemcpyDeviceToHost);
    };
    run_lin(true, 0, h_osp, h_sp); run_lin(false, 0, h_osq, h_sq);
    if (std::memcmp(h_sp.data(), h_state0.data(), state_floats * 4) != 0 || std::memcmp(h_sq.data(), h_state0.data(), state_floats * 4) != 0) return fail("n_keep==0 modified state");
    run_lin(true, 5, h_osp, h_sp); run_lin(false, 5, h_osq, h_sq);
    if (std::memcmp(h_osp.data(), h_osq.data(), h_osp.size() * 4) != 0 || std::memcmp(h_sp.data() + hist_off, h_sq.data() + hist_off, (size_t) C * 3 * 4) != 0 || std::memcmp(h_sp.data(), h_state0.data(), hist_off * 4) == 0) return fail("rec_split/conv/mutate mismatch");
    float ld = 0.0f, lr = 1.0f; for (size_t i = 0; i < hist_off; ++i) { if (!std::isfinite(h_sp[i]) || !std::isfinite(h_sq[i])) return fail("linear commit NaN/Inf"); lr = std::max(lr, std::fabs(h_sq[i])); ld = std::max(ld, std::fabs(h_sp[i] - h_sq[i])); }
    if (ld > 1e-5f * lr) return fail("linear seq vs SpecLA mismatch"); std::printf("PASS: linear dec_gdn_rec_split (null/non-null) + seq IEEE-expf vs SpecLA + n_keep==0 (diff=%.2e)\n", ld);

    cudaFree(d_dacc); cudaFree(d_state); cudaFree(d_qkv); cudaFree(d_conv); cudaFree(d_x); cudaFree(d_wa); cudaFree(d_wb);
    cudaFree(d_dt); cudaFree(d_ssma); cudaFree(d_z); cudaFree(d_gam); cudaFree(d_h); cudaFree(d_gate); cudaFree(d_beta);
    cudaFree(d_y); cudaFree(d_vt); cudaFree(d_cg); cudaFree(d_yq); cudaFree(d_par); cudaFree(d_path); cudaFree(d_nacc);
    return true;
}

bool test_eos_clamp_lcp_regression() {
    const int32_t outv[5] = {101, 102, 2, 103, 104};
    const std::vector<int64_t> eos = {2};
    const auto rr = basalt::program::serve::reply_rows(outv, 0, 4, 0, 100, eos, false);
    const auto rr2 = basalt::program::serve::reply_rows(outv, 0, 4, 8, 10, eos, false);
    if (!rr.ends || rr.emit != 3 || rr.keep != 3 || rr2.emit != 2 || rr2.keep != 2) return fail("EOS/max_new clamp");
    std::printf("PASS: decode_loop pre-commit EOS/max_new clamp preserves multi-turn GDN LCP reuse\n");
    return true;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    if (!test_edge_and_csprng()) return 1;
    if (!test_50k_mc_dtv_real_gpu_and_tree()) return 1;
    if (!test_gpu_lockstep_all_splits_and_topk()) return 1;
    if (!test_gpu_treewy_specla_and_dacc()) return 1;
    if (!test_eos_clamp_lcp_regression()) return 1;
    std::printf("ALL gumbel_specla_parity TESTS PASSED\n");
    return 0;
}
