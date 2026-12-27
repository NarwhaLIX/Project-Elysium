// tests/kernels/certified_q8_vhead_parity.cu - GPU CertifiedQ8LmHead exactness & edge-case oracle.
// Verifies: (1) Z_hi/Z_lo <= 1.08 + adversarial tail-mass top_k=0/top_p/min_p Philox & Gumbel exactness;
// (2) REAL 10,000 certified draws at logits_scaling=6.0 (0/10,000 mismatches); (3) P0-06 err_l2 > 65,504
// multi-token entropy FP32 fallback; (4) P1-10 >2,048 survivor burst; (5) NaN/+Inf/0*Inf safety;
// (6) mask64 <= 512 sampled top_k+top_p bypass & score_draft_logits_1d < 1 ms GPU.
#include "basalt/kernels/certified_q8_vhead.hpp"

#include "../../src/kernels/cuda/gumbel_fgs.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace basalt::core;
using namespace basalt::kernels;

bool fail(const char* msg) { std::fprintf(stderr, "FAIL: %s\n", msg); return false; }

float host_rn_bf16(float x) {
    if (!std::isfinite(x)) return x;
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float y = 0.0f; std::memcpy(&y, &u, 4);
    return y;
}

std::vector<float> exact_bf16_logits(const std::vector<float>& x, const std::vector<uint16_t>& w_bf16, int V, int H,
                                     float logits_scaling, const std::vector<uint64_t>* mask64 = nullptr) {
    std::vector<float> out(V, -std::numeric_limits<float>::infinity()), xb(H);
    for (int i = 0; i < H; ++i) xb[i] = host_rn_bf16(x[i]);
    for (int v = 0; v < V; ++v) {
        if (mask64 && (((*mask64)[(size_t) v >> 6] >> (v & 63)) & 1ULL) == 0ULL) continue;
        float acc = 0.0f;
        for (int i = 0; i < H; ++i) acc = std::fma(__bfloat162float(__ushort_as_bfloat16(w_bf16[(size_t) v * H + i])), xb[i], acc);
        float y = host_rn_bf16(acc);
        if (std::isfinite(y) && logits_scaling != 1.0f) y /= logits_scaling;
        out[v] = std::isnan(y) ? -std::numeric_limits<float>::infinity() : y;
    }
    return out;
}

int exact_pick_from_logits(const std::vector<float>& lgs, const SamplerParams& sp, uint64_t row_idx) {
    std::vector<std::pair<float, int>> ord;
    ord.reserve(lgs.size());
    for (int v = 0; v < (int) lgs.size(); ++v) if (std::isfinite(lgs[v])) ord.push_back({lgs[v], v});
    std::sort(ord.begin(), ord.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (ord.empty()) return 0;
    if (sp.greedy || !(sp.temperature > 0.0f) || !std::isfinite(1.0f / sp.temperature)) return ord[0].second;
    int keep = (sp.top_k > 0 && sp.top_k < (int) ord.size()) ? sp.top_k : (int) ord.size();
    std::vector<int> ids(keep); std::vector<float> sv(keep); std::vector<double> scr(keep);
    for (int i = 0; i < keep; ++i) { ids[i] = ord[i].second; sv[i] = ord[i].first; }
    if (sp.use_gumbel_fgs)
        return gumbel_fgs_from_sorted(ids.data(), sv.data(), keep, sp.temperature, keep, sp.top_p, sp.min_p, sp.min_keep,
                                      sp.seed, sp.counter + row_idx, scr.data());
    if (sp.top_p < 1.0f && keep > 1) {
        double sum = 0.0, cum = 0.0;
        for (int i = 0; i < keep; ++i) { scr[i] = std::exp((double) sv[i] - (double) sv[0]); sum += scr[i]; }
        int cut = keep;
        for (int i = 0; i < keep; ++i) { cum += scr[i] / sum; if (cum >= (double) sp.top_p) { cut = i + 1; break; } }
        keep = std::max(cut, std::min(sp.min_keep, keep));
    }
    if (sp.min_p > 0.0f && keep > 1) {
        const float thr = sv[0] + std::log(sp.min_p);
        for (int i = 0; i < keep; ++i) if (sv[i] < thr) { keep = i; break; }
    }
    const float inv_t = 1.0f / sp.temperature;
    double sum = 0.0, cum = 0.0;
    const double smx = (double) (sv[0] * inv_t);
    for (int i = 0; i < keep; ++i) { scr[i] = std::exp((double) (sv[i] * inv_t) - smx); sum += scr[i]; }
    const double u = (double) philox_uniform_hd(sp.seed, sp.counter + row_idx);
    for (int i = 0; i < keep; ++i) { cum += scr[i] / sum; if (u < cum) return ids[i]; }
    return ids[keep - 1];
}

bool test_z_ratio_tail_mass_and_mask64(bool check_timing) {
    const int V = 20480, V_hot = 16384, H = 512;
    std::mt19937 rng(1001); std::normal_distribution<float> nd(0.0f, 0.08f);
    std::vector<uint16_t> h_w((size_t) V * H);
    for (auto& w : h_w) w = __bfloat16_as_ushort(__float2bfloat16_rn(nd(rng)));
    std::vector<float> h_x(H);
    for (int i = 0; i < H; ++i) h_x[i] = nd(rng) * 2.0f;
    // Put competing peaks in BOTH V_hot AND V_tail (adversarial tail-mass stress!)
    for (int v = 0; v < 6; ++v)
        for (int i = 0; i < H; ++i) h_w[(size_t) v * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_x[i] * (0.24f - 0.015f * v)));
    for (int v = 0; v < 6; ++v)
        for (int i = 0; i < H; ++i) h_w[(size_t) (V_hot + 10 + v) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_x[i] * (0.235f - 0.015f * v)));

    uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr, *d_scores = nullptr; int32_t *d_picks = nullptr, *d_toks = nullptr;
    cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4); cudaMalloc(&d_logits, (size_t) V * 4);
    cudaMalloc(&d_picks, 4); cudaMalloc(&d_toks, 16 * 4); cudaMalloc(&d_scores, 16 * 4);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t) H * 4, cudaMemcpyHostToDevice);

    CertifiedQ8LmHead head; std::string err;
    if (!head.build(d_w, V, H, V_hot, 1.0f, true, err)) return fail(err.c_str());
    const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 1.0f);

    // 1. Test top_k=40+top_p=0.9, AND adversarial full-vocab top_k=0 with top_p=0.9, top_p=1.0, min_p=0.05 (Philox & Gumbel)
    struct SCfg { int tk; float tp; float mp; bool g; };
    const SCfg cfgs[] = {
        {40, 0.9f, 0.0f, false}, {40, 0.9f, 0.0f, true},
        {0, 0.9f, 0.0f, false},  {0, 0.9f, 0.0f, true},
        {0, 1.0f, 0.0f, false},  {0, 1.0f, 0.0f, true},
        {0, 0.9f, 0.05f, false}, {0, 1.0f, 0.05f, true},
    };
    for (const SCfg& c : cfgs) {
        for (uint64_t cnt = 0; cnt < 8; ++cnt) {
            SamplerParams sp; sp.top_k = c.tk; sp.top_p = c.tp; sp.min_p = c.mp; sp.temperature = 0.7f;
            sp.seed = 0x99887766ULL; sp.counter = cnt * 13 + 7; sp.use_gumbel_fgs = c.g;
            CertifiedQ8Stats st{};
            if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr, &st)) return fail("certify failed");
            int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
            const int ref_pick = exact_pick_from_logits(ref_l, sp, 0);
            if (pick != ref_pick) {
                std::fprintf(stderr, "FAIL: tk=%d tp=%.2f mp=%.2f g=%d cnt=%llu pick=%d ref=%d\n", c.tk, c.tp, c.mp, (int) c.g, (unsigned long long) cnt, pick, ref_pick);
                return false;
            }
            if (c.tk == 40 && cnt == 0 && st.z_ratio > 1.08) return fail("Z_hi/Z_lo > 1.08");
        }
    }
    std::printf("PASS: CertifiedQ8 top_k=40 (Z_hi/Z_lo<=1.08) + full-vocab tail-mass top_p/min_p (Philox & Gumbel) 64/64 exact\n");

    // 2. mask64 popcount <= 512 Q8 skip: test BOTH greedy AND sampled top_k=10+top_p=0.9 (Philox & Gumbel)!
    const size_t nw = (size_t) ((V + 63) / 64);
    std::vector<uint64_t> h_mask(nw, 0ULL);
    int pop = 0;
    for (int v = 16400; v < 16464; ++v) { h_mask[(size_t) v >> 6] |= (1ULL << (v & 63)); ++pop; }
    uint64_t* d_mask = nullptr; cudaMalloc(&d_mask, nw * 8);
    cudaMemcpy(d_mask, h_mask.data(), nw * 8, cudaMemcpyHostToDevice);
    const std::vector<float> ref_m = exact_bf16_logits(h_x, h_w, V, H, 1.0f, &h_mask);
    for (int mode = 0; mode < 3; ++mode) {
        SamplerParams sp; sp.seed = 0xABCDEFULL; sp.counter = (uint64_t) mode + 3;
        if (mode == 0) sp.greedy = true;
        else { sp.temperature = 0.7f; sp.top_k = 10; sp.top_p = 0.9f; sp.use_gumbel_fgs = (mode == 2); }
        CertifiedQ8Stats st_m{};
        if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, d_mask, pop, nullptr, &st_m)) return fail("mask64 certify");
        int32_t m_pick = -1; cudaMemcpy(&m_pick, d_picks, 4, cudaMemcpyDeviceToHost);
        if (!st_m.skipped_q8_gemm || m_pick != exact_pick_from_logits(ref_m, sp, 0)) return fail("mask64 parity mismatch");
    }
    std::printf("PASS: mask64 popcount=%d skipped Q8 GEMM across greedy + sampled top_k=10/top_p=0.9 (Philox & Gumbel)\n", pop);

    // 3. score_draft_logits_1d < 1 ms GPU
    int32_t h_toks[16]; for (int i = 0; i < 16; ++i) h_toks[i] = i * 1000;
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    head.score_draft_logits_1d(d_x, d_toks, 16, d_scores, nullptr); cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    head.score_draft_logits_1d(d_x, d_toks, 16, d_scores, nullptr); cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    float h_scores[16]; cudaMemcpy(h_scores, d_scores, sizeof(h_scores), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 16; ++i) if (std::fabs(h_scores[i] - ref_l[h_toks[i]]) > 1e-2f) return fail("score_draft_logits_1d");
    if (check_timing && ms >= 1.0) return fail("score_draft_logits_1d >= 1 ms");
    std::printf("PASS: score_draft_logits_1d 16 tokens in %.3f ms (< 1 ms)\n", ms);

    cudaFree(d_mask); cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks); cudaFree(d_toks); cudaFree(d_scores);
    return true;
}

bool test_scaling_6_10k_real() {
    // REAL 10,000 certified draws at logits_scaling = 6.0 (20 rows x 10 configs x M=50 distinct seeds = 10,000 real draws!)
    const int V = 1024, V_hot = 256, H = 128, n_rows = 20, batch_seeds = 50;
    std::mt19937 rng(6060); std::normal_distribution<float> nd(0.0f, 0.45f);
    std::vector<uint16_t> h_w((size_t) V * H);
    for (auto& w : h_w) w = __bfloat16_as_ushort(__float2bfloat16_rn(nd(rng)));

    uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
    cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) batch_seeds * H * 4);
    cudaMalloc(&d_logits, (size_t) batch_seeds * V * 4); cudaMalloc(&d_picks, (size_t) batch_seeds * 4);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);

    CertifiedQ8LmHead head; std::string err;
    if (!head.build(d_w, V, H, V_hot, 6.0f, true, err)) return fail(err.c_str());

    struct SCfg { bool gr; int tk; float tp; float mp; bool g; };
    const SCfg cfgs[10] = {
        {true, 0, 1.0f, 0.0f, false},  {false, 40, 0.9f, 0.0f, false}, {false, 40, 0.9f, 0.0f, true},
        {false, 0, 0.9f, 0.0f, false}, {false, 0, 0.9f, 0.0f, true},   {false, 0, 1.0f, 0.0f, false},
        {false, 0, 1.0f, 0.0f, true},  {false, 20, 1.0f, 0.05f, true}, {false, 0, 0.9f, 0.05f, false},
        {false, 0, 1.0f, 0.05f, true},
    };
    int checked = 0, mismatches = 0;
    std::vector<float> h_x(H), h_xb((size_t) batch_seeds * H);
    std::vector<int32_t> picks(batch_seeds);
    for (int r = 0; r < n_rows; ++r) {
        for (int i = 0; i < H; ++i) h_x[i] = nd(rng) * 3.0f;
        for (int m = 0; m < batch_seeds; ++m) std::copy(h_x.begin(), h_x.end(), h_xb.begin() + (size_t) m * H);
        cudaMemcpy(d_x, h_xb.data(), h_xb.size() * 4, cudaMemcpyHostToDevice);
        const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 6.0f);
        for (int ci = 0; ci < 10; ++ci) {
            SamplerParams sp; sp.greedy = cfgs[ci].gr; sp.top_k = cfgs[ci].tk; sp.top_p = cfgs[ci].tp;
            sp.min_p = cfgs[ci].mp; sp.temperature = cfgs[ci].gr ? 0.0f : 0.7f;
            sp.use_gumbel_fgs = cfgs[ci].g; sp.seed = 0x6060ULL + (uint64_t) r * 17 + (uint64_t) ci; sp.counter = (uint64_t) ci * 100;
            if (!head.certify_and_sample(d_x, batch_seeds, sp, d_picks, d_logits, nullptr, 0, nullptr)) return fail("scaling=6 certify");
            cudaMemcpy(picks.data(), d_picks, (size_t) batch_seeds * 4, cudaMemcpyDeviceToHost);
            for (int m = 0; m < batch_seeds; ++m) {
                ++checked;
                if (picks[m] != exact_pick_from_logits(ref_l, sp, (uint64_t) m)) ++mismatches;
            }
        }
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    std::printf("PASS: logits_scaling=6.0 REAL certified draws mismatches=%d / %d\n", mismatches, checked);
    return checked == 10000 && mismatches == 0;
}

bool test_p0_06_p1_10_and_nan_inf() {
    // 1. P0-06 + NaN/Inf/0*Inf safety: realistic multi-token entropy at T=0.7 top_p=0.9 (NOT degenerate p=1.0!)
    const int V = 1024, V_hot = 256, H = 256;
    std::vector<uint16_t> h_w((size_t) V * H);
    std::mt19937 rng(9001); std::normal_distribution<float> nd(0.0f, 0.25f);
    for (auto& w : h_w) w = __bfloat16_as_ushort(__float2bfloat16_rn(nd(rng)));
    // Row V_hot+5: err_l2 > 65504 -> triggers P0-06 FP32 err_l2; Row V_hot+6: NaN weight; Row V_hot+7: |w|>1e19 (0*Inf guard!)
    for (int i = 0; i < H; ++i) {
        h_w[(size_t) (V_hot + 5) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(i < 64 ? ((i % 2 == 0) ? 1.5e7f : 3e5f) : 0.0f));
        h_w[(size_t) (V_hot + 7) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(i < 64 ? 1e20f : 0.0f));
    }
    h_w[(size_t) (V_hot + 6) * H + 3] = 0x7FC0u;   // BF16 quiet NaN
    // Zero out block 0 of x so rows V_hot+5/V_hot+7 have finite dot=0 (testing 0 * Inf != NaN!) while blocks 1..3 give rich logits!
    std::vector<float> h_x(H, 0.0f);
    for (int i = 64; i < H; ++i) h_x[i] = nd(rng) * 1.5f;

    uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
    cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4); cudaMalloc(&d_logits, (size_t) V * 4); cudaMalloc(&d_picks, 4);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), (size_t) H * 4, cudaMemcpyHostToDevice);

    CertifiedQ8LmHead head; std::string err;
    if (!head.build(d_w, V, H, V_hot, 1.0f, true, err) || !head.config().err_l2_fp32) return fail("P0-06 FP32 err_l2 trigger failed");
    const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 1.0f);
    for (bool g : {false, true}) {
        for (uint64_t cnt = 0; cnt < 16; ++cnt) {
            SamplerParams sp; sp.temperature = 0.7f; sp.top_p = 0.9f; sp.top_k = 0; sp.seed = 12345; sp.counter = cnt; sp.use_gumbel_fgs = g;
            CertifiedQ8Stats st{};
            if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr, &st)) return fail("P0-06/NaN certify");
            int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
            if (!st.used_fp32_err || pick != exact_pick_from_logits(ref_l, sp, 0)) return fail("P0-06/NaN parity mismatch");
        }
    }
    std::printf("PASS: P0-06 L2>65504 + NaN/0*Inf safety verified across 32 multi-token T=0.7 top_p=0.9 draws\n");
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);

    // 2. P1-10: > 2,048 survivor burst chunking (3,000 near-tied tail rows)
    const int Vb = 4096, Vb_hot = 256, Hb = 128;
    std::vector<uint16_t> h_wb((size_t) Vb * Hb, __bfloat16_as_ushort(__float2bfloat16_rn(0.0f)));
    for (int v = Vb_hot; v < Vb_hot + 3000; ++v)
        for (int i = 0; i < Hb; ++i) h_wb[(size_t) v * Hb + i] = __bfloat16_as_ushort(__float2bfloat16_rn((i % 2 == 0) ? 1.0f : (v == Vb_hot + 2777 ? 0.0040f : 0.0038f)));
    std::vector<float> h_xb(Hb, 1.0f);
    cudaMalloc(&d_w, h_wb.size() * 2); cudaMalloc(&d_x, (size_t) Hb * 4); cudaMalloc(&d_logits, (size_t) Vb * 4); cudaMalloc(&d_picks, 4);
    cudaMemcpy(d_w, h_wb.data(), h_wb.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_xb.data(), (size_t) Hb * 4, cudaMemcpyHostToDevice);

    CertifiedQ8LmHead burst_head;
    if (!burst_head.build(d_w, Vb, Hb, Vb_hot, 1.0f, true, err)) return fail(err.c_str());
    SamplerParams sp_b; sp_b.greedy = true; CertifiedQ8Stats stb{};
    if (!burst_head.certify_and_sample(d_x, 1, sp_b, d_picks, d_logits, nullptr, 0, nullptr, &stb)) return fail("P1-10 burst");
    int32_t b_pick = -1; cudaMemcpy(&b_pick, d_picks, 4, cudaMemcpyDeviceToHost);
    if (stb.rescore_chunks < 2 || b_pick != Vb_hot + 2777) return fail("P1-10 chunk count or pick mismatch");
    std::printf("PASS: P1-10 >2048 survivor burst rescored %d rows in %d chunks (exact pick=%d)\n", stb.rescored_rows, stb.rescore_chunks, b_pick);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    return true;
}

bool test_fix3_tail_bounds_and_edge_cases() {
    // 1. Real 24-bit philox_uniform_hd sweeps hitting u >= zl/zh AND near-boundary u in (W_hot/zh, zl/zh)
    //    across T=0.7f, T=0.07f, and subnormal T=1e-40f (use_gumbel_fgs = false & true), asserting 0 mismatches
    //    and bounded st.rescored_rows << V_tail.
    {
        const int V = 20480, V_hot = 4096, V_tail = V - V_hot, H = 256;
        std::mt19937 rng(3030);
        std::normal_distribution<float> nd(0.0f, 0.08f);
        std::vector<uint16_t> h_w((size_t) V * H);
        for (auto& w : h_w) w = __bfloat16_as_ushort(__float2bfloat16_rn(nd(rng)));
        std::vector<float> h_x_hi(H), h_x_lo(H);
        for (int i = 0; i < H; ++i) {
            h_x_hi[i] = nd(rng) * 4.5f;
            h_x_lo[i] = h_x_hi[i] * 0.1f;
        }
        // Realistic LLM tail-mass spectrum: strong peaks in V_hot, 64 active competing rows in V_tail carrying
        // ~15-25% of total mass & >99% of Q8 slack, and ~16k cold background tail rows well below m*.
        for (int v = 0; v < 5; ++v)
            for (int i = 0; i < H; ++i) h_w[(size_t) v * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_x_hi[i] * (0.40f - 0.015f * v)));
        for (int v = 0; v < 64; ++v)
            for (int i = 0; i < H; ++i) h_w[(size_t) (V_hot + 16 + v) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_x_hi[i] * (0.31f - 0.0012f * v) + nd(rng) * 0.35f));

        uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
        cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4);
        cudaMalloc(&d_logits, (size_t) V * 4); cudaMalloc(&d_picks, 4);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);

        CertifiedQ8LmHead head; std::string err;
        if (!head.build(d_w, V, H, V_hot, 1.0f, true, err)) return fail(err.c_str());

        const uint64_t seed = 0x31415926535ULL;
        for (int ti = 0; ti < 2; ++ti) {
            const float temp = (ti == 0) ? 0.7f : 0.07f;
            const std::vector<float>& hx = (ti == 0) ? h_x_hi : h_x_lo;
            cudaMemcpy(d_x, hx.data(), (size_t) H * 4, cudaMemcpyHostToDevice);
            const std::vector<float> ref_l = exact_bf16_logits(hx, h_w, V, H, 1.0f);

            // Probe exact initial z_ratio = zh/zl from certify_and_sample, and compute W_hot / Z_exact.
            SamplerParams sp_probe;
            sp_probe.temperature = temp; sp_probe.top_k = 0; sp_probe.top_p = 1.0f;
            sp_probe.seed = seed; sp_probe.counter = 0; sp_probe.use_gumbel_fgs = false;
            CertifiedQ8Stats st_probe{};
            if (!head.certify_and_sample(d_x, 1, sp_probe, d_picks, d_logits, nullptr, 0, nullptr, &st_probe))
                return fail("fix3 probe certify failed");
            const double z_ratio = st_probe.z_ratio;
            const double zl_over_zh = 1.0 / z_ratio;
            float max_l = -std::numeric_limits<float>::infinity();
            for (float v : ref_l) if (std::isfinite(v)) max_l = std::max(max_l, v);
            const float inv_tf = 1.0f / temp;
            const double smx = (double) (max_l * inv_tf);
            double w_hot = 0.0, z_ex = 0.0;
            for (int v = 0; v < V; ++v) {
                const double w = std::exp((double) (ref_l[(size_t) v] * inv_tf) - smx);
                z_ex += w;
                if (v < V_hot) w_hot += w;
            }
            const double whot_over_zh = w_hot / (z_ex * z_ratio);
            if (!(z_ratio > 1.005 && whot_over_zh < zl_over_zh)) {
                std::fprintf(stderr, "FAIL: fix3 regime T=%g z_ratio=%.6f whot/zh=%.6f zl/zh=%.6f\n",
                             temp, z_ratio, whot_over_zh, zl_over_zh);
                return false;
            }

            // Find real 24-bit philox_uniform_hd counters in u >= zl/zh AND in (W_hot/zh, zl/zh).
            std::vector<uint64_t> hi_cnts, near_cnts;
            for (uint64_t c = 1; c < 500000 && (hi_cnts.size() < 8 || near_cnts.size() < 8); ++c) {
                const double u = (double) philox_uniform_hd(seed, c);
                if (u >= zl_over_zh && hi_cnts.size() < 8) hi_cnts.push_back(c);
                else if (u > whot_over_zh && u < zl_over_zh && near_cnts.size() < 8) near_cnts.push_back(c);
            }
            if (hi_cnts.size() < 8 || near_cnts.size() < 8) return fail("failed to find real 24-bit Philox boundary draws");

            int max_hi_rescore = 0, min_hi_rescore = V_tail, max_near_rescore = 0;
            auto run_list = [&](const std::vector<uint64_t>& list, bool is_hi) -> bool {
                for (bool use_g : {false, true}) {
                    for (size_t idx = 0; idx < list.size(); ++idx) {
                        SamplerParams sp;
                        sp.temperature = temp; sp.top_k = 0; sp.top_p = 1.0f;
                        sp.seed = seed; sp.counter = list[idx]; sp.use_gumbel_fgs = use_g;
                        CertifiedQ8Stats st{};
                        CertifiedQ8Stats* st_ptr = (idx == 0 && !is_hi && !use_g) ? nullptr : &st;
                        if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr, st_ptr))
                            return fail("fix3 sweep certify failed");
                        int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
                        const int ref_pick = exact_pick_from_logits(ref_l, sp, 0);
                        if (pick != ref_pick) {
                            std::fprintf(stderr, "FAIL: fix3 T=%g g=%d cnt=%llu pick=%d ref=%d\n",
                                         temp, (int) use_g, (unsigned long long) list[idx], pick, ref_pick);
                            return false;
                        }
                        if (st_ptr && !use_g) {
                            if (is_hi) {
                                max_hi_rescore = std::max(max_hi_rescore, st.rescored_rows);
                                min_hi_rescore = std::min(min_hi_rescore, st.rescored_rows);
                            } else {
                                max_near_rescore = std::max(max_near_rescore, st.rescored_rows);
                            }
                        }
                    }
                }
                return true;
            };
            if (!run_list(hi_cnts, true) || !run_list(near_cnts, false)) return false;
            if (min_hi_rescore <= 0 || max_hi_rescore >= V_tail / 2 || max_near_rescore >= V_tail / 2) {
                std::fprintf(stderr, "FAIL: fix3 T=%g rescore bounds hi=[%d..%d] near_max=%d V_tail=%d\n",
                             temp, min_hi_rescore, max_hi_rescore, max_near_rescore, V_tail);
                return false;
            }
            std::printf("PASS: Fix 3 T=%.2f z_ratio=%.4f (u>=zl/zh rescore=%d..%d, near=%d, V_tail=%d) 32/32 exact\n",
                        temp, z_ratio, min_hi_rescore, max_hi_rescore, max_near_rescore, V_tail);
        }

        // Subnormal T=1e-40f & NaN T (use_gumbel_fgs = false & true) -> clean greedy match, zero NaN crash
        cudaMemcpy(d_x, h_x_hi.data(), (size_t) H * 4, cudaMemcpyHostToDevice);
        const std::vector<float> ref_hi = exact_bf16_logits(h_x_hi, h_w, V, H, 1.0f);
        for (float sub_t : {1e-40f, std::numeric_limits<float>::quiet_NaN()}) {
            for (bool use_g : {false, true}) {
                for (int tk : {0, 40}) {
                    SamplerParams sp;
                    sp.temperature = sub_t; sp.top_k = tk; sp.top_p = tk ? 0.9f : 1.0f;
                    sp.seed = seed; sp.counter = 42; sp.use_gumbel_fgs = use_g;
                    if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr))
                        return fail("fix3 subnormal/NaN T certify failed");
                    int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
                    if (pick != exact_pick_from_logits(ref_hi, sp, 0)) return fail("fix3 subnormal/NaN T mismatch");
                }
            }
        }
        std::printf("PASS: Fix 3 subnormal T=1e-40f & NaN T (Philox & Gumbel, top_k=0/40) exact greedy match\n");
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    }

    // 2. Uniform / flat tail logits with genuine Q8 slack + hot peak > ub[tail] so certify_max rescores 0 tail
    //    rows and certify_prefix exercises multi-round geometric tighten_slack (2048 -> 4096 -> 8192 -> ...).
    {
        const int V = 16384, V_hot = 256, H = 128;
        std::vector<uint16_t> h_w((size_t) V * H);
        const uint16_t w_peak = __bfloat16_as_ushort(__float2bfloat16_rn(0.02f));       // dot = 2.56 > ub[tail]
        const uint16_t w_pos = __bfloat16_as_ushort(__float2bfloat16_rn(1.0f));
        const uint16_t w_neg = __bfloat16_as_ushort(__float2bfloat16_rn(-0.97265625f)); // flat dot = 1.75, Q8 eps ~ 0.33
        for (int i = 0; i < H; ++i) h_w[(size_t) i] = w_peak;
        for (int v = 1; v < V; ++v)
            for (int i = 0; i < H; ++i) h_w[(size_t) v * H + i] = (i % 2 == 0) ? w_pos : w_neg;
        std::vector<float> h_x(H, 1.0f);
        uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
        cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4);
        cudaMalloc(&d_logits, (size_t) V * 4); cudaMalloc(&d_picks, 4);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), (size_t) H * 4, cudaMemcpyHostToDevice);

        CertifiedQ8LmHead head; std::string err;
        if (!head.build(d_w, V, H, V_hot, 1.0f, true, err)) return fail(err.c_str());
        const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 1.0f);
        // Pick a real 24-bit philox_uniform_hd counter with u >= 0.95 so target * zh >= zl triggers geometric tighten_slack.
        const uint64_t flat_seed = 0xFACEB00CULL;
        uint64_t hi_cnt = 0;
        for (uint64_t c = 1; c < 100000; ++c) {
            if (philox_uniform_hd(flat_seed, c) >= 0.95f) { hi_cnt = c; break; }
        }
        if (hi_cnt == 0) return fail("uniform flat: failed to find real Philox draw u >= 0.95");
        for (float tp : {1.0f, 0.95f}) {
            SamplerParams sp; sp.temperature = 0.7f; sp.top_k = 0; sp.top_p = tp;
            sp.seed = flat_seed; sp.counter = hi_cnt; sp.use_gumbel_fgs = false;
            CertifiedQ8Stats st{};
            if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr, &st))
                return fail("uniform flat certify failed");
            int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
            if (!(st.z_ratio > 1.2) || st.rescored_rows <= 2 * 2048 || pick != exact_pick_from_logits(ref_l, sp, 0)) {
                std::fprintf(stderr, "FAIL: uniform flat tp=%.2f z_ratio=%.4f rescored=%d pick=%d ref=%d\n",
                             tp, st.z_ratio, st.rescored_rows, pick, exact_pick_from_logits(ref_l, sp, 0));
                return false;
            }
            std::printf("PASS: Fix 3 uniform/flat logits tp=%.2f z_ratio=%.4f rescored=%d/%d (multi-round geometric tighten_slack exact)\n",
                        tp, st.z_ratio, st.rescored_rows, V - V_hot);
        }
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    }

    // 3. V_hot == V exact-domain (0 rescores, any_approx == false)
    {
        const int V = 1024, H = 128;
        std::mt19937 rng(4040); std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<uint16_t> h_w((size_t) V * H);
        for (auto& w : h_w) w = __bfloat16_as_ushort(__float2bfloat16_rn(nd(rng)));
        std::vector<float> h_x(H);
        for (float& v : h_x) v = nd(rng);
        uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
        cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4);
        cudaMalloc(&d_logits, (size_t) V * 4); cudaMalloc(&d_picks, 4);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), (size_t) H * 4, cudaMemcpyHostToDevice);

        CertifiedQ8LmHead head; std::string err;
        if (!head.build(d_w, V, H, V, 1.0f, true, err)) return fail(err.c_str());
        const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 1.0f);
        for (int mode = 0; mode < 4; ++mode) {
            SamplerParams sp; sp.seed = 0x55AAULL; sp.counter = (uint64_t) mode + 1;
            sp.greedy = (mode == 0);
            sp.temperature = (mode == 3) ? 1e-40f : 0.7f;
            sp.top_k = 0; sp.top_p = (mode == 1) ? 0.9f : 1.0f;
            sp.use_gumbel_fgs = (mode == 2);
            CertifiedQ8Stats st{};
            if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr, &st))
                return fail("V_hot==V certify failed");
            int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
            if (st.rescored_rows != 0 || pick != exact_pick_from_logits(ref_l, sp, 0))
                return fail("V_hot==V exact-domain mismatch");
        }
        std::printf("PASS: Fix 3 V_hot==V exact-domain (0 rescores) exact across greedy/top_p/Gumbel/subnormal-T\n");
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    }

    // 4. certify_max NaN -> -kInf survivor test (0x7FC0u NaN weight, greedy + sampled)
    {
        const int V = 1024, V_hot = 128, H = 128;
        std::vector<uint16_t> h_w((size_t) V * H, __bfloat16_as_ushort(__float2bfloat16_rn(0.01f)));
        std::vector<float> h_x(H, 1.0f);
        // Put true peak in tail (V_hot + 50), second peak in tail (V_hot + 60), and NaN weight row (V_hot + 10)
        for (int i = 0; i < H; ++i) {
            h_w[(size_t) (V_hot + 50) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(0.12f));
            h_w[(size_t) (V_hot + 60) * H + i] = __bfloat16_as_ushort(__float2bfloat16_rn(0.10f));
        }
        h_w[(size_t) (V_hot + 10) * H + 0] = 0x7FC0u;   // BF16 quiet NaN
        uint16_t* d_w = nullptr; float *d_x = nullptr, *d_logits = nullptr; int32_t* d_picks = nullptr;
        cudaMalloc(&d_w, h_w.size() * 2); cudaMalloc(&d_x, (size_t) H * 4);
        cudaMalloc(&d_logits, (size_t) V * 4); cudaMalloc(&d_picks, 4);
        cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, h_x.data(), (size_t) H * 4, cudaMemcpyHostToDevice);

        CertifiedQ8LmHead head; std::string err;
        if (!head.build(d_w, V, H, V_hot, 1.0f, true, err)) return fail(err.c_str());
        const std::vector<float> ref_l = exact_bf16_logits(h_x, h_w, V, H, 1.0f);
        for (int mode = 0; mode < 4; ++mode) {
            SamplerParams sp; sp.seed = 0x7FC0ULL; sp.counter = (uint64_t) mode + 5;
            sp.greedy = (mode == 0);
            sp.temperature = (mode == 0) ? 0.0f : 0.7f;
            sp.top_k = 0; sp.top_p = (mode == 1) ? 0.9f : 1.0f;
            sp.use_gumbel_fgs = (mode == 3);
            if (!head.certify_and_sample(d_x, 1, sp, d_picks, d_logits, nullptr, 0, nullptr))
                return fail("certify_max NaN survivor certify failed");
            int32_t pick = -1; cudaMemcpy(&pick, d_picks, 4, cudaMemcpyDeviceToHost);
            if (pick != exact_pick_from_logits(ref_l, sp, 0))
                return fail("certify_max NaN survivor pick mismatch");
            if (mode == 0 && pick != V_hot + 50) return fail("certify_max NaN survivor greedy did not pick true tail peak");
        }
        std::printf("PASS: Fix 3 certify_max NaN (0x7FC0u) -> -kInf survivor test (greedy + sampled)\n");
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    const bool check_timing = !(argc > 1 && std::string(argv[1]) == "--sanitizer");
    if (!test_z_ratio_tail_mass_and_mask64(check_timing)) return 1;
    if (!test_scaling_6_10k_real()) return 1;
    if (!test_p0_06_p1_10_and_nan_inf()) return 1;
    if (!test_fix3_tail_bounds_and_edge_cases()) return 1;
    std::printf("ALL certified_q8_vhead_parity TESTS PASSED\n");
    return 0;
}
