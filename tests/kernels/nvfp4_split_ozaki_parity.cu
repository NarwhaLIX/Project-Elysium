// tests/kernels/nvfp4_split_ozaki_parity.cu - GPU parity, 5000x crest stress, signed E4M3FN,
// compute_80 3-prmt.b32 LUT, kTypeBf16/kTypeF8 W8A16 decode & prefill, layer SQNR/KLD on real HF shards,
// and live ABBA microbench for Ozaki-FP4 (S=3) vs expert_tma.cuh & W4A16 BF16.
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "prefill/moe_fp4_ozaki_quant.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace basalt::core;
using namespace basalt::kernels;
using namespace basalt::prefill::fp4;
[[maybe_unused]] fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
[[maybe_unused]] std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
double e2m1_val(uint8_t nib) { return (nib & 8u) ? -(double) kE2M1[nib & 7u] : (double) kE2M1[nib & 7u]; }

__global__ void test_prmt_lut_kernel(uint32_t* out) {
    const uint32_t byte = threadIdx.x;
    const uint32_t sel = (byte & 7u) | (((byte >> 4) & 7u) << 4);
    uint32_t bf2;
    asm("{ .reg .b32 hi, lo; prmt.b32 hi, 0x3F3F3F00, 0x40404040, %1; prmt.b32 lo, 0xC0800000, 0xC0804000, %1; prmt.b32 %0, lo, hi, 0x5140; }"
        : "=r"(bf2) : "r"(sel));
    out[byte] = bf2 | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
}

// Guardrail #4 stress test: test the 1-kernel fixed 0.25^s ladder at 5,000x crest vs adaptive 2-pass dyadic_ceil_scale.
__global__ void test_fixed_ladder_5000x_kernel(const float* x, int K, uint32_t* underflows) {
    float amax = 0.0f;
    for (int i = 0; i < K; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float g0 = oz::dyadic_ceil_scale(amax);
    uint32_t uf = 0;
    for (int b = 0; b < K / 16; ++b) {
        float r[16];
        for (int i = 0; i < 16; ++i) r[i] = x[b * 16 + i];
        for (int s = 0; s < 3; ++s) {
            const float gs = g0 * (s == 0 ? 1.0f : s == 1 ? 0.25f : 0.0625f);
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(r[i]));
            const uint8_t sc = oz::f32_to_ue4m3_rn(bmax / (6.0f * gs));
            if (bmax > 0.0f && sc == 0u) ++uf;
            const float eff = oz::ue4m3_to_f32(sc) * gs;
            const float inv = eff > 0.0f ? 1.0f / eff : 0.0f;
            uint32_t w2[2];
            oz::e2m1_block_adj(r, inv, w2);
            (void) oz::e2m1_residual_adj(r, w2, eff);
        }
    }
    *underflows = uf;
}

void fp64_split_gemm(const std::vector<float>& x, const std::vector<uint8_t>& wc, const std::vector<uint8_t>& ws,
                     float ws2, int M, int N, int K, std::vector<double>& y) {
    y.assign((size_t) M * (size_t) N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                const uint8_t b = wc[(size_t) n * (size_t) (K / 2) + (size_t) (k >> 1)];
                const double w = e2m1_val((k & 1) ? (b >> 4) : (b & 0xFu)) *
                                 (double) f8_e4m3_to_f32(ws[(size_t) n * (size_t) (K / 16) + (size_t) (k >> 4)]) * (double) ws2;
                acc += (double) x[(size_t) m * (size_t) K + (size_t) k] * w;
            }
            y[(size_t) m * (size_t) N + (size_t) n] = acc;
        }
    }
}

double compute_sqnr_db(const std::vector<double>& ref, const std::vector<float>& est) {
    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        sig += ref[i] * ref[i];
        const double d = ref[i] - (double) est[i];
        err += d * d;
    }
    return err <= 0.0 ? 200.0 : 10.0 * std::log10(sig / err);
}

[[maybe_unused]] double paired_kld(const std::vector<double>& ref, const std::vector<float>& est, int rows, int cols) {
    double total = 0.0;
    for (int r = 0; r < rows; ++r) {
        double mr = -1e300, me = -1e300;
        for (int c = 0; c < cols; ++c) {
            mr = std::max(mr, ref[(size_t) r * cols + c]);
            me = std::max(me, (double) est[(size_t) r * cols + c]);
        }
        double sr = 0.0, se = 0.0;
        for (int c = 0; c < cols; ++c) {
            sr += std::exp(ref[(size_t) r * cols + c] - mr);
            se += std::exp((double) est[(size_t) r * cols + c] - me);
        }
        for (int c = 0; c < cols; ++c) {
            const double p = std::exp(ref[(size_t) r * cols + c] - mr) / sr;
            const double q = std::max(1e-30, std::exp((double) est[(size_t) r * cols + c] - me) / se);
            if (p > 1e-30) total += p * std::log(p / q);
        }
    }
    return total / (double) rows;
}

void test_prmt_lut() {
    uint32_t* d_out = nullptr;
    cudaMalloc(&d_out, 256 * 4);
    test_prmt_lut_kernel<<<1, 256>>>(d_out);
    uint32_t h_out[256];
    cudaMemcpy(h_out, d_out, 256 * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_out);
    bool ok = true;
    for (int b = 0; b < 256; ++b) {
        const uint16_t lo = f32_to_bf16_rn((float) e2m1_val((uint8_t) (b & 0xFu)));
        const uint16_t hi = f32_to_bf16_rn((float) e2m1_val((uint8_t) (b >> 4)));
        const uint32_t want = (uint32_t) lo | ((uint32_t) hi << 16);
        if (h_out[b] != want) ok = false;
    }
    check(ok, "compute_80 3-prmt.b32 E2M1->BF16x2 LUT bit-exact across all 256 bytes");
}

void test_crest_and_ozaki_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_d(0, 255);

    // 1. 5,000x crest stress test on K=5120, N=512 (signed E4M3FN negative scales + 0x7F/0xFF NaN -> 0)
    const int K = 5120, N = 512, M_max = 64;
    std::vector<float> hx((size_t) M_max * K);
    for (int m = 0; m < M_max; ++m) {
        for (int k = 0; k < K; ++k) hx[(size_t) m * K + k] = ud(rng) * 0.1f;
        hx[(size_t) m * K + (m % 64)] = (m & 1 ? -500.0f : 500.0f);   // 5,000x crest!
    }
    std::vector<uint8_t> hwc((size_t) N * (K / 2)), hws((size_t) N * (K / 16));
    for (auto& b : hwc) b = (uint8_t) byte_d(rng);
    for (size_t i = 0; i < hws.size(); ++i) {
        uint8_t sc = (uint8_t) (0x20 + (i % 0x48));
        if (i % 17 == 0) sc |= 0x80u;            // signed negative E4M3FN scale!
        if (i % 97 == 0) sc = (i & 1) ? 0xFFu : 0x7Fu;  // E4M3FN NaN -> 0.0f!
        hws[i] = sc;
    }
    const float ws2 = 0.0125f;

    float *dx = nullptr, *dy = nullptr;
    uint8_t *dwc = nullptr, *dws = nullptr, *da4 = nullptr, *duf = nullptr;
    uint32_t* dladder_uf = nullptr;
    cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dy, (size_t) M_max * N * 4);
    cudaMalloc(&dwc, hwc.size());
    cudaMalloc(&dws, hws.size());
    cudaMalloc(&da4, ozaki_a4_bytes(M_max, K));
    cudaMalloc(&duf, (size_t) M_max * 3);
    cudaMalloc(&dladder_uf, 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwc, hwc.data(), hwc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dws, hws.data(), hws.size(), cudaMemcpyHostToDevice);

    // Guardrail #4: stress-test 1-kernel fixed 0.25^s ladder at 5,000x crest
    test_fixed_ladder_5000x_kernel<<<1, 1>>>(dx, K, dladder_uf);
    uint32_t h_ladder_uf = 0;
    cudaMemcpy(&h_ladder_uf, dladder_uf, 4, cudaMemcpyDeviceToHost);
    std::printf("info Guardrail #4 1-kernel 0.25^s ladder at 5000x crest: underflows=%u (adaptive 2-pass kept active)\n", h_ladder_uf);

    cudaMemset(duf, 0, (size_t) M_max * 3);
    ozaki_quantize_f32(dx, nullptr, M_max, K, K, da4, nullptr, duf);
    std::vector<uint8_t> huf((size_t) M_max * 3);
    cudaMemcpy(huf.data(), duf, huf.size(), cudaMemcpyDeviceToHost);
    int oz_uf = 0;
    for (uint8_t f : huf) oz_uf += f;
    std::printf("info Ozaki-S3 adaptive 2-pass at 5000x crest (K=%d, M=%d): underflows=%d\n", K, M_max, oz_uf);
    check(oz_uf == 0, "Ozaki-S3 adaptive 2-pass 5,000x crest -> 0 UE4M3 underflows");

    // Row-independence 0-ULP across M in {1, 2, 3, 5, 7, 16, 64} + FP64 parity
    std::vector<double> ref_m1;
    fp64_split_gemm(hx, hwc, hws, ws2, 1, N, K, ref_m1);
    std::vector<float> y_m1(N);
    ozaki_quantize_f32(dx, nullptr, 1, K, K, da4, nullptr);
    ozaki_dense_gemm(dwc, dws, ws2, da4, 1, N, K, dy, nullptr, N, nullptr);
    cudaMemcpy(y_m1.data(), dy, (size_t) N * 4, cudaMemcpyDeviceToHost);
    const double sqnr_5000 = compute_sqnr_db(ref_m1, y_m1);
    std::printf("info Ozaki-S3 K=5120 N=512 signed-E4M3FN + NaN + 5000x crest SQNR=%.2f dB\n", sqnr_5000);
    check(sqnr_5000 > 55.0, "Ozaki-S3 FP64 parity > 55 dB SQNR under 5,000x crest + signed E4M3FN + NaN");

    bool row_indep_ok = true;
    for (int m : {2, 3, 5, 7, 16, 64}) {
        ozaki_quantize_f32(dx, nullptr, m, K, K, da4, nullptr, nullptr);
        ozaki_dense_gemm(dwc, dws, ws2, da4, m, N, K, dy, nullptr, N, nullptr);
        std::vector<float> ym((size_t) m * N);
        cudaMemcpy(ym.data(), dy, ym.size() * 4, cudaMemcpyDeviceToHost);
        if (std::memcmp(ym.data(), y_m1.data(), (size_t) N * 4) != 0) row_indep_ok = false;
    }
    check(row_indep_ok, "Ozaki-S3 row-independence 0-ULP across M={1,2,3,5,7,16,64}");

    // Regression tests: K = 192 (128+64, odd 4B-aligned scale stride) + sequential ROWS_N=256 specializations!
    {
        const int K192 = 192, N2 = 1536, M16 = 16;
        std::vector<float> hx2((size_t) M16 * K192);
        for (float& v : hx2) v = ud(rng) * 0.5f;
        std::vector<uint8_t> hwc2((size_t) N2 * (K192 / 2)), hws2((size_t) N2 * (K192 / 16));
        for (auto& b : hwc2) b = (uint8_t) byte_d(rng);
        for (size_t i = 0; i < hws2.size(); ++i) hws2[i] = (uint8_t) (0x24 + (i % 0x30));
        float *dx2 = nullptr, *dy2 = nullptr; uint8_t *dwc2 = nullptr, *dws2 = nullptr, *da4_2 = nullptr;
        cudaMalloc(&dx2, hx2.size() * 4); cudaMalloc(&dy2, (size_t) M16 * N2 * 4);
        cudaMalloc(&dwc2, hwc2.size()); cudaMalloc(&dws2, hws2.size()); cudaMalloc(&da4_2, ozaki_a4_bytes(M16, K192));
        cudaMemcpy(dx2, hx2.data(), hx2.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwc2, hwc2.data(), hwc2.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dws2, hws2.data(), hws2.size(), cudaMemcpyHostToDevice);
        ozaki_quantize_f32(dx2, nullptr, M16, K192, K192, da4_2, nullptr);
        ozaki_dense_gemm(dwc2, dws2, ws2, da4_2, M16, N2, K192, dy2, nullptr, N2, nullptr);
        std::vector<float> y2((size_t) M16 * N2);
        cudaMemcpy(y2.data(), dy2, y2.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<double> ref2; fp64_split_gemm(hx2, hwc2, hws2, ws2, 1, N2, K192, ref2);
        std::vector<float> y2_r0(y2.begin(), y2.begin() + N2);
        const double sq192 = compute_sqnr_db(ref2, y2_r0);
        check(cudaGetLastError() == cudaSuccess && sq192 > 58.0, "Ozaki-S3 K=192 (64 mod 128) & ROWS_N=256 dense prefill clean");
        cudaFree(dx2); cudaFree(dy2); cudaFree(dwc2); cudaFree(dws2); cudaFree(da4_2);
    }

    cudaFree(dx); cudaFree(dy); cudaFree(dwc); cudaFree(dws); cudaFree(da4); cudaFree(duf); cudaFree(dladder_uf);
}

void test_ozaki_grid_y_chunking() {
    const int H = 256, F = 128, E = 2;
    const size_t blob = moe::blob_bytes(moe::kTypeNvfp4Split, H, F);
    const size_t pc = (size_t) H * (size_t) F / 2, ps = (size_t) H * (size_t) F / 16;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_d(0, 255);

    std::vector<uint8_t> hblobs((size_t) E * blob, 0);
    for (int e = 0; e < E; ++e) {
        uint8_t* dst = hblobs.data() + (size_t) e * blob;
        for (size_t i = 0; i < 3 * pc; ++i) dst[i] = (uint8_t) byte_d(rng);
        for (size_t i = 0; i < 3 * ps; ++i) dst[3 * pc + i] = (uint8_t) (0x28 + (i % 0x20));
        const float tail[4] = {0.02f, 0.025f, 0.03f, 0.0f};
        std::memcpy(dst + 3 * pc + 3 * ps, tail, 16);
    }

    const int M_max = 128;
    std::vector<float> hx((size_t) M_max * (size_t) H);
    for (float& v : hx) v = ud(rng);

    uint8_t *d_blobs = nullptr, *d_a4 = nullptr;
    float *d_x = nullptr, *d_dst_ref = nullptr, *d_dst_chunk = nullptr;
    uint16_t *d_bf_ref = nullptr, *d_bf_chunk = nullptr;
    int32_t *d_bounds = nullptr, *d_blk_ref = nullptr, *d_blk_chunk = nullptr;
    cudaMalloc(&d_blobs, hblobs.size());
    cudaMalloc(&d_a4, ozaki_a4_bytes(M_max, H));
    cudaMalloc(&d_x, hx.size() * 4);
    cudaMalloc(&d_dst_ref, (size_t) M_max * (size_t) H * 4);
    cudaMalloc(&d_dst_chunk, (size_t) M_max * (size_t) H * 4);
    cudaMalloc(&d_bf_ref, (size_t) M_max * (size_t) F * 2);
    cudaMalloc(&d_bf_chunk, (size_t) M_max * (size_t) F * 2);
    cudaMalloc(&d_bounds, 3 * 4);
    cudaMalloc(&d_blk_ref, 3 * 4);
    cudaMalloc(&d_blk_chunk, 3 * 4);

    cudaMemcpy(d_blobs, hblobs.data(), hblobs.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    const int32_t h_blk_ref[3] = {0, 1, 5};
    const int32_t h_blk_chunk[3] = {0, 65534, 65538};
    cudaMemcpy(d_blk_ref, h_blk_ref, sizeof(h_blk_ref), cudaMemcpyHostToDevice);
    cudaMemcpy(d_blk_chunk, h_blk_chunk, sizeof(h_blk_chunk), cudaMemcpyHostToDevice);

    const std::vector<float> f_sentinel((size_t) M_max * (size_t) H, -1234.5f);
    const std::vector<uint16_t> bf_sentinel((size_t) M_max * (size_t) F, 0x5555u);

    for (bool small_m : {false, true}) {
        const int M = small_m ? 20 : 128;
        const int32_t h_bounds[3] = {0, 0, M};
        cudaMemcpy(d_bounds, h_bounds, sizeof(h_bounds), cudaMemcpyHostToDevice);

        // 1. swiglu = true (gate+up -> dst_bf16)
        ozaki_quantize_f32(d_x, nullptr, M, H, H, d_a4, nullptr);
        cudaMemcpy(d_bf_ref, bf_sentinel.data(), (size_t) M * (size_t) F * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bf_chunk, bf_sentinel.data(), (size_t) M * (size_t) F * 2, cudaMemcpyHostToDevice);
        OzakiMoeArgs a{};
        a.base = d_blobs; a.stride = blob; a.bounds = d_bounds; a.n_experts = E; a.hidden = H; a.ff = F;
        a.w_rows = 2 * F; a.w_cols = H; a.a4 = d_a4; a.a4_rows = M; a.ld_dst = F; a.swiglu = true; a.small_m = small_m;
        a.blk_off = d_blk_ref; a.blocks = 5; a.dst_bf16 = d_bf_ref;
        ozaki_moe_split(a, nullptr);
        a.blk_off = d_blk_chunk; a.blocks = 65538; a.dst_bf16 = d_bf_chunk;
        ozaki_moe_split(a, nullptr);
        std::vector<uint16_t> hb_ref((size_t) M * (size_t) F), hb_chk((size_t) M * (size_t) F);
        cudaMemcpy(hb_ref.data(), d_bf_ref, hb_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb_chk.data(), d_bf_chunk, hb_chk.size() * 2, cudaMemcpyDeviceToHost);
        const bool ok_gu = (cudaGetLastError() == cudaSuccess) &&
                           (std::memcmp(hb_ref.data(), hb_chk.data(), hb_ref.size() * 2) == 0) &&
                           (std::memcmp(hb_chk.data(), bf_sentinel.data(), hb_chk.size() * 2) != 0);
        check(ok_gu, small_m ? "Ozaki-S3 gridDim.y>65535 chunking small_m=true swiglu=true 0-ULP"
                             : "Ozaki-S3 gridDim.y>65535 chunking small_m=false swiglu=true 0-ULP");

        // 2. swiglu = false (down -> dst_f32)
        ozaki_quantize_bf16(d_bf_ref, nullptr, M, F, F, d_a4, nullptr);
        cudaMemcpy(d_dst_ref, f_sentinel.data(), (size_t) M * (size_t) H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dst_chunk, f_sentinel.data(), (size_t) M * (size_t) H * 4, cudaMemcpyHostToDevice);
        OzakiMoeArgs d = a;
        d.swiglu = false; d.w_rows = H; d.w_cols = F; d.dst_bf16 = nullptr; d.ld_dst = H;
        d.blk_off = d_blk_ref; d.blocks = 5; d.dst_f32 = d_dst_ref;
        ozaki_moe_split(d, nullptr);
        d.blk_off = d_blk_chunk; d.blocks = 65538; d.dst_f32 = d_dst_chunk;
        ozaki_moe_split(d, nullptr);
        std::vector<float> hf_ref((size_t) M * (size_t) H), hf_chk((size_t) M * (size_t) H);
        cudaMemcpy(hf_ref.data(), d_dst_ref, hf_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf_chk.data(), d_dst_chunk, hf_chk.size() * 4, cudaMemcpyDeviceToHost);
        const bool ok_dn = (cudaGetLastError() == cudaSuccess) &&
                           (std::memcmp(hf_ref.data(), hf_chk.data(), hf_ref.size() * 4) == 0) &&
                           (std::memcmp(hf_chk.data(), f_sentinel.data(), hf_chk.size() * 4) != 0);
        check(ok_dn, small_m ? "Ozaki-S3 gridDim.y>65535 chunking small_m=true swiglu=false 0-ULP"
                             : "Ozaki-S3 gridDim.y>65535 chunking small_m=false swiglu=false 0-ULP");
    }

    cudaFree(d_blobs); cudaFree(d_a4); cudaFree(d_x);
    cudaFree(d_dst_ref); cudaFree(d_dst_chunk); cudaFree(d_bf_ref); cudaFree(d_bf_chunk);
    cudaFree(d_bounds); cudaFree(d_blk_ref); cudaFree(d_blk_chunk);
}

void test_bf16_and_f8_w8a16_prefill_decode() {
    const int M = 8, N = 512, K = 1024;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
    std::vector<float> hx((size_t) M * K);
    for (float& v : hx) v = ud(rng);
    std::vector<uint8_t> hf8((size_t) N * K);
    for (size_t i = 0; i < hf8.size(); ++i) hf8[i] = (uint8_t) ((i * 53 + 11) & 0xFF);
    const float sc = 0.03125f;
    std::vector<uint16_t> hbf_unpacked((size_t) N * K);
    unpack_f8_e4m3_to_bf16(hf8.data(), N, K, &sc, 0, 1, 1, hbf_unpacked.data());

    uint8_t* df8 = nullptr; float *dsc = nullptr, *dx = nullptr, *dy_chunk = nullptr, *dy_ref = nullptr, *dy_wg = nullptr;
    uint16_t *dbf_ref = nullptr, *dbf_tmp = nullptr, *dx16 = nullptr;
    cudaMalloc(&df8, hf8.size()); cudaMalloc(&dsc, 4); cudaMalloc(&dx, hx.size() * 4);
    cudaMalloc(&dy_chunk, (size_t) M * N * 4); cudaMalloc(&dy_ref, (size_t) M * N * 4); cudaMalloc(&dy_wg, (size_t) M * N * 4);
    cudaMalloc(&dbf_ref, hbf_unpacked.size() * 2); cudaMalloc(&dbf_tmp, hbf_unpacked.size() * 2); cudaMalloc(&dx16, hx.size() * 2);
    cudaMemcpy(df8, hf8.data(), hf8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dsc, &sc, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dbf_ref, hbf_unpacked.data(), hbf_unpacked.size() * 2, cudaMemcpyHostToDevice);

    // 1. Default chunked F8->BF16 + cuBLAS BF16 vs unpacked BF16 + cuBLAS BF16 -> 0-ULP!
    std::vector<uint16_t> hx16(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) hx16[i] = f32_to_bf16_rn(hx[i]);
    cudaMemcpy(dx16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice);
    dequant_f8_to_bf16(df8, dsc, nullptr, 0, N, K, dbf_tmp, nullptr);
    cublasHandle_t h = nullptr; cublasCreate(&h); cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH);
    const float a = 1.0f, b = 0.0f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, dbf_tmp, CUDA_R_16BF, K, dx16, CUDA_R_16BF, K, &b, dy_chunk, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, dbf_ref, CUDA_R_16BF, K, dx16, CUDA_R_16BF, K, &b, dy_ref, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    std::vector<float> yc((size_t) M * N), yr((size_t) M * N);
    cudaMemcpy(yc.data(), dy_chunk, yc.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(yr.data(), dy_ref, yr.size() * 4, cudaMemcpyDeviceToHost);
    check(std::memcmp(yc.data(), yr.data(), yc.size() * 4) == 0,
          "kTypeF8 chunked F8->BF16 + cuBLAS prefill 0-ULP vs unpacked-BF16 W8A16");

    // 2. window_gemm Format::Bf16 and Format::F8 decode parity
    wgemm::Workspace ws;
    wgemm::Call cbf; cbf.fmt = wgemm::Format::Bf16; cbf.K = K; cbf.m[0] = {(const uint8_t*) dbf_ref, N, nullptr, dy_wg, N};
    size_t pf = 0, tn = 0; wgemm::workspace_need(cbf, pf, tn);
    cudaMalloc(&ws.partial, std::max<size_t>(pf, 1) * 4); cudaMalloc(&ws.tickets, std::max<size_t>(tn, 1) * 4);
    cudaMemset(ws.tickets, 0, std::max<size_t>(tn, 1) * 4); ws.partial_floats = pf; ws.tickets_n = tn;
    void* xq = nullptr; cudaMalloc(&xq, wgemm::act_bytes(K));
    wgemm::pack(dx, K, K, M, xq, nullptr);
    wgemm::gemm(cbf, xq, M, ws, nullptr);
    std::vector<float> ywg((size_t) M * N);
    cudaMemcpy(ywg.data(), dy_wg, ywg.size() * 4, cudaMemcpyDeviceToHost);
    double max_diff = 0.0;
    for (size_t i = 0; i < yr.size(); ++i) max_diff = std::max(max_diff, std::fabs((double) ywg[i] - (double) yr[i]));
    check(max_diff < 1e-2, "kTypeBf16 window_gemm W16A16 decode matches cuBLAS BF16");

    cublasDestroy(h);
    cudaFree(df8); cudaFree(dsc); cudaFree(dx); cudaFree(dy_chunk); cudaFree(dy_ref); cudaFree(dy_wg);
    cudaFree(dbf_ref); cudaFree(dbf_tmp); cudaFree(dx16); cudaFree(ws.partial); cudaFree(ws.tickets); cudaFree(xq);
}

#ifdef BASALT_HAS_QWEN35
void test_real_flagship_layer_sqnr_kld_and_abba(const std::string& label, const std::string& path, bool run_abba, bool ozaki_only) {
    if (!fs::exists(to_path(path))) {
        std::printf("skip %s GPU shard gate (not present)\n", label.c_str());
        return;
    }
    SafetensorsDir st;
    SafetensorsExpertSource es;
    std::string err;
    if (!st.open(path, err) || !es.open(st, err)) {
        check(false, (label + ": open safetensors for GPU shard gate").c_str());
        return;
    }
    const int H = st.n_embd(), F = st.moe_ff();
    const size_t blob = moe::blob_bytes(moe::kTypeNvfp4Split, H, F);
    const size_t pc = (size_t) H * F / 2, ps = (size_t) H * F / 16;

    // Load 4 layers' expert 0 blobs from real HF shards (multi-layer paired KLD + single-layer SQNR)
    const int n_layers_test = 4, M_kld = 16;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) M_kld * H);
    for (float& v : hx) v = nd(rng);

    std::vector<uint8_t> hblob(blob);
    uint8_t *dblob = nullptr, *da4 = nullptr;
    float *dx = nullptr, *dy_oz = nullptr, *dy_w4 = nullptr, *dy_tma = nullptr, *d_logits = nullptr;
    uint16_t *dw_bf = nullptr, *dx_bf = nullptr, *dxh = nullptr, *dh_bf = nullptr, *d_router = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    cudaMalloc(&dblob, blob);
    cudaMalloc(&da4, ozaki_a4_bytes(1024, H));
    cudaMalloc(&dx, (size_t) 1024 * H * 4);
    cudaMalloc(&dy_oz, (size_t) 1024 * std::max(H, F) * 4);
    cudaMalloc(&dy_w4, (size_t) 1024 * std::max(H, F) * 4);
    cudaMalloc(&dy_tma, (size_t) 64 * H * 4);
    cudaMalloc(&dw_bf, (size_t) H * F * 2);
    cudaMalloc(&dx_bf, (size_t) 1024 * H * 2);
    cudaMalloc(&dxh, (size_t) 64 * H * 2);
    cudaMalloc(&dh_bf, (size_t) 64 * F * 2);
    cudaMalloc(&d_ptr, 8); cudaMalloc(&d_start, 16); cudaMalloc(&d_ng, 4);
    cudaMalloc(&d_dst, 64 * 4); cudaMalloc(&d_tok, 64 * 4);
    cudaMalloc(&d_router, (size_t) 16 * H * 2); cudaMalloc(&d_logits, 64 * 16 * 4);

    // Verify moe::router at H=2048 and H=3072
    cudaMemset(d_router, 0, (size_t) 16 * H * 2);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    moe::router(dx, d_router, 4, H, 16, d_logits, 16, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, (label + ": moe::router<H/256> clean").c_str());

    cublasHandle_t cub = nullptr; cublasCreate(&cub); cublasSetMathMode(cub, CUBLAS_PEDANTIC_MATH);
    const float one = 1.0f, zero = 0.0f;

    // 1. Single-layer gate SQNR (Ozaki-S3 vs W4A16 BF16 vs FP64) & B-03 TMA parity
    es.read_expert_blob(0, 0, hblob.data(), err);
    cudaMemcpy(dblob, hblob.data(), blob, cudaMemcpyHostToDevice);
    float tail[4] = {}; std::memcpy(tail, hblob.data() + 3 * pc + 3 * ps, 16);
    std::vector<uint8_t> gwc(hblob.begin() + pc, hblob.begin() + 2 * pc);
    std::vector<uint8_t> gws(hblob.begin() + 3 * pc + ps, hblob.begin() + 3 * pc + 2 * ps);
    std::vector<double> ref_g;
    fp64_split_gemm(hx, gwc, gws, tail[0], M_kld, F, H, ref_g);

    ozaki_quantize_f32(dx, nullptr, M_kld, H, H, da4, nullptr);
    ozaki_dense_gemm(dblob + pc, dblob + 3 * pc + ps, tail[0], da4, M_kld, F, H, dy_oz, nullptr, F, nullptr);
    std::vector<float> y_oz((size_t) M_kld * F), y_w4((size_t) M_kld * F);
    cudaMemcpy(y_oz.data(), dy_oz, y_oz.size() * 4, cudaMemcpyDeviceToHost);

    // W4A16 BF16 baseline (cuBLAS BF16 on BF16 activations & BF16 dequantized weights)
    std::vector<uint16_t> hx_bf(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) hx_bf[i] = f32_to_bf16_rn(hx[i]);
    cudaMemcpy(dx_bf, hx_bf.data(), hx_bf.size() * 2, cudaMemcpyHostToDevice);
    dequant_nvfp4_split_to_bf16(dblob + pc, dblob + 3 * pc + ps, reinterpret_cast<const float*>(dblob + 3 * pc + 3 * ps), 0, F, H, dw_bf, nullptr);
    cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, F, M_kld, H, &one, dw_bf, CUDA_R_16BF, H, dx_bf, CUDA_R_16BF, H, &zero, dy_w4, CUDA_R_32F, F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    cudaMemcpy(y_w4.data(), dy_w4, y_w4.size() * 4, cudaMemcpyDeviceToHost);

    const double sqnr_oz = compute_sqnr_db(ref_g, y_oz);
    const double sqnr_w4 = compute_sqnr_db(ref_g, y_w4);
    std::printf("info %s (%dx%d) layer-0 SQNR: Ozaki-S3=%.2f dB vs W4A16-BF16=%.2f dB (delta=+%.2f dB)\n",
                label.c_str(), H, F, sqnr_oz, sqnr_w4, sqnr_oz - sqnr_w4);
    check(sqnr_oz >= 62.0 && sqnr_oz >= sqnr_w4 + 9.0,
          (label + ": single-layer Ozaki-S3 SQNR >= 62 dB and >= W4A16 BF16 + 9 dB").c_str());

    // 2. B-03 TMA split-plane (`gate_up_tile` + `down_tile` with BF=true) FP64 parity at M=4
    if (!ozaki_only) {
        const int M_tma = 4;
        const unsigned long long hptr = (unsigned long long) (uintptr_t) dblob;
        const int32_t hstart[2] = {0, M_tma}, hng = 1;
        std::vector<int32_t> iota(64);
        for (int i = 0; i < 64; ++i) iota[i] = i;
        cudaMemcpy(d_ptr, &hptr, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_start, hstart, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ng, &hng, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_dst, iota.data(), 64 * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, iota.data(), 64 * 4, cudaMemcpyHostToDevice);
        const moe::Experts ex{dblob, blob, 1, H, F, moe::kTypeNvfp4Split};
        const moe::TilePlan tp{d_ptr, d_start, d_ng, d_dst, d_tok, M_tma};
        moe::gate_up_tile(ex, tp, dx, M_tma, dxh, dh_bf, nullptr);
        moe::down_tile(ex, tp, dh_bf, dy_tma, nullptr);
        std::vector<float> y_tma((size_t) M_tma * H);
        cudaMemcpy(y_tma.data(), dy_tma, y_tma.size() * 4, cudaMemcpyDeviceToHost);

        // FP64 reference full expert (SwiGLU + down)
        std::vector<uint8_t> uwc(hblob.begin() + 2 * pc, hblob.begin() + 3 * pc);
        std::vector<uint8_t> uws(hblob.begin() + 3 * pc + 2 * ps, hblob.begin() + 3 * pc + 3 * ps);
        std::vector<uint8_t> dwc(hblob.begin(), hblob.begin() + pc);
        std::vector<uint8_t> dws(hblob.begin() + 3 * pc, hblob.begin() + 3 * pc + ps);
        std::vector<double> ref_u;
        fp64_split_gemm(hx, uwc, uws, tail[1], M_tma, F, H, ref_u);
        std::vector<float> hh_ref((size_t) M_tma * F);
        for (size_t i = 0; i < hh_ref.size(); ++i) {
            const double g = ref_g[i];
            hh_ref[i] = (float) ((g / (1.0 + std::exp(-g))) * ref_u[i]);
        }
        std::vector<double> ref_dn;
        fp64_split_gemm(hh_ref, dwc, dws, tail[2], M_tma, H, F, ref_dn);
        const double sqnr_tma = compute_sqnr_db(ref_dn, y_tma);
        std::printf("info %s (%dx%d) B-03 TMA split-plane (BF=true) full expert SQNR=%.2f dB\n", label.c_str(), H, F, sqnr_tma);
        check(sqnr_tma > 40.0, (label + ": B-03 TMA split-plane (BF=true) full expert FP64 parity").c_str());
    }
    const moe::Experts ex{dblob, blob, 1, H, F, moe::kTypeNvfp4Split};

    // 3. Multi-layer paired KLD (4 real layers chained residual): Ozaki-S3 <= W4A16 BF16
    std::vector<float> x_oz = hx, x_w4 = hx;
    std::vector<double> x_ref(hx.begin(), hx.end());
    for (int l = 0; l < n_layers_test; ++l) {
        es.read_expert_blob(l, 0, hblob.data(), err);
        cudaMemcpy(dblob, hblob.data(), blob, cudaMemcpyHostToDevice);
        std::memcpy(tail, hblob.data() + 3 * pc + 3 * ps, 16);
        std::vector<uint8_t> lwc(hblob.begin() + pc, hblob.begin() + 2 * pc);
        std::vector<uint8_t> lws(hblob.begin() + 3 * pc + ps, hblob.begin() + 3 * pc + 2 * ps);
        std::vector<float> xrf(x_ref.size());
        for (size_t i = 0; i < x_ref.size(); ++i) xrf[i] = (float) x_ref[i];
        std::vector<double> gr;
        fp64_split_gemm(xrf, lwc, lws, tail[0], M_kld, F, H, gr);

        cudaMemcpy(dx, x_oz.data(), x_oz.size() * 4, cudaMemcpyHostToDevice);
        ozaki_quantize_f32(dx, nullptr, M_kld, H, H, da4, nullptr);
        ozaki_dense_gemm(dblob + pc, dblob + 3 * pc + ps, tail[0], da4, M_kld, F, H, dy_oz, nullptr, F, nullptr);
        cudaMemcpy(y_oz.data(), dy_oz, y_oz.size() * 4, cudaMemcpyDeviceToHost);

        for (size_t i = 0; i < x_w4.size(); ++i) hx_bf[i] = f32_to_bf16_rn(x_w4[i]);
        cudaMemcpy(dx_bf, hx_bf.data(), hx_bf.size() * 2, cudaMemcpyHostToDevice);
        dequant_nvfp4_split_to_bf16(dblob + pc, dblob + 3 * pc + ps, reinterpret_cast<const float*>(dblob + 3 * pc + 3 * ps), 0, F, H, dw_bf, nullptr);
        cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, F, M_kld, H, &one, dw_bf, CUDA_R_16BF, H, dx_bf, CUDA_R_16BF, H, &zero, dy_w4, CUDA_R_32F, F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaMemcpy(y_w4.data(), dy_w4, y_w4.size() * 4, cudaMemcpyDeviceToHost);

        for (int m = 0; m < M_kld; ++m)
            for (int c = 0; c < F; ++c) {
                x_ref[(size_t) m * H + c] += 0.1 * gr[(size_t) m * F + c];
                x_oz[(size_t) m * H + c] += 0.1f * y_oz[(size_t) m * F + c];
                x_w4[(size_t) m * H + c] += 0.1f * y_w4[(size_t) m * F + c];
            }
    }
    const double kld_oz = paired_kld(x_ref, x_oz, M_kld, H);
    const double kld_w4 = paired_kld(x_ref, x_w4, M_kld, H);
    std::printf("info %s 4-layer paired KLD: Ozaki-S3=%.3e vs W4A16-BF16=%.3e\n", label.c_str(), kld_oz, kld_w4);
    check(kld_oz <= kld_w4, (label + ": multi-layer paired KLD Ozaki-S3 <= W4A16 BF16").c_str());

    // 4. Live ABBA microbench: Ozaki-S3 vs expert_tma.cuh at M=1..5, and Ozaki-S3 vs W4A16 BF16 at M=16..1024
    if (run_abba) {
        auto time_us = [](auto fn, int iters) {
            cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int i = 0; i < 5; ++i) fn();
            cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int i = 0; i < iters; ++i) fn();
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            return (double) ms * 1000.0 / (double) iters;
        };
        std::printf("info ABBA %s (%dx%d) fused Ozaki-S3 vs expert_tma.cuh (single-expert full SwiGLU+down, us):\n", label.c_str(), H, F);
        int32_t *d_bounds = nullptr, *d_blk = nullptr;
        cudaMalloc(&d_bounds, 8); cudaMalloc(&d_blk, 8);
        for (int m : {1, 2, 3, 4, 5}) {
            const int32_t hs[2] = {0, m};
            cudaMemcpy(d_start, hs, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bounds, hs, 8, cudaMemcpyHostToDevice);
            const moe::TilePlan tpm{d_ptr, d_start, d_ng, d_dst, d_tok, m};
            ozaki_plan_blocks(d_bounds, 1, d_blk, true, nullptr);
            OzakiMoeArgs pgu{}; pgu.base = dblob; pgu.stride = blob; pgu.bounds = d_bounds; pgu.blk_off = d_blk;
            pgu.n_experts = 1; pgu.hidden = H; pgu.ff = F; pgu.blocks = 1; pgu.w_rows = 2 * F; pgu.w_cols = H;
            pgu.a4 = da4; pgu.a4_rows = m; pgu.dst_bf16 = dh_bf; pgu.ld_dst = F; pgu.swiglu = true; pgu.small_m = true;
            OzakiMoeArgs pdn = pgu; pdn.swiglu = false; pdn.w_rows = H; pdn.w_cols = F; pdn.dst_bf16 = nullptr; pdn.dst_f32 = dy_tma; pdn.ld_dst = H;
            auto fn_tma = [&]() { moe::gate_up_tile(ex, tpm, dx, m, dxh, dh_bf, nullptr); moe::down_tile(ex, tpm, dh_bf, dy_tma, nullptr); };
            auto fn_oz = [&]() {
                ozaki_quantize_f32(dx, nullptr, m, H, H, da4, nullptr);
                ozaki_moe_split(pgu, nullptr);
                ozaki_quantize_bf16(dh_bf, nullptr, m, F, F, da4, nullptr);
                ozaki_moe_split(pdn, nullptr);
            };
            const double a1 = time_us(fn_tma, 50), b1 = time_us(fn_oz, 50), b2 = time_us(fn_oz, 50), a2 = time_us(fn_tma, 50);
            const double t_tma = 0.5 * (a1 + a2), t_oz = 0.5 * (b1 + b2);
            std::printf("     M=%d: TMA=%.2f us  Ozaki-S3=%.2f us  winner=%s\n", m, t_tma, t_oz, t_tma <= t_oz ? "TMA" : "Ozaki-S3");
        }
        cudaFree(d_bounds); cudaFree(d_blk);
        std::printf("info ABBA %s (%dx%d) Ozaki-S3 vs W4A16-BF16 prefill GEMM (us):\n", label.c_str(), H, F);
        for (int m : {16, 64, 256, 1024}) {
            auto fn_w4 = [&]() {
                dequant_nvfp4_split_to_bf16(dblob + pc, dblob + 3 * pc + ps, reinterpret_cast<const float*>(dblob + 3 * pc + 3 * ps), 0, F, H, dw_bf, nullptr);
                cublasGemmEx(cub, CUBLAS_OP_T, CUBLAS_OP_N, F, m, H, &one, dw_bf, CUDA_R_16BF, H, dx_bf, CUDA_R_16BF, H, &zero, dy_w4, CUDA_R_32F, F, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            };
            auto fn_oz = [&]() {
                ozaki_quantize_f32(dx, nullptr, m, H, H, da4, nullptr);
                ozaki_dense_gemm(dblob + pc, dblob + 3 * pc + ps, tail[0], da4, m, F, H, dy_oz, nullptr, F, nullptr);
            };
            const double a1 = time_us(fn_w4, 30), b1 = time_us(fn_oz, 30), b2 = time_us(fn_oz, 30), a2 = time_us(fn_w4, 30);
            std::printf("     M=%4d: W4A16-BF16=%.2f us  Ozaki-S3=%.2f us  speedup=%.2fx\n",
                        m, 0.5 * (a1 + a2), 0.5 * (b1 + b2), (a1 + a2) / std::max(1e-6, b1 + b2));
        }
    }

    cublasDestroy(cub);
    cudaFree(dblob); cudaFree(da4); cudaFree(dx); cudaFree(dy_oz); cudaFree(dy_w4); cudaFree(dy_tma);
    cudaFree(dw_bf); cudaFree(dx_bf); cudaFree(dxh); cudaFree(dh_bf);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_router); cudaFree(d_logits);
}
#endif

template <typename T> bool eq_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}
template <typename T> struct DevBuf {
    T* p = nullptr;
    explicit DevBuf(size_t n = 0) { if (n) cudaMalloc(&p, n * sizeof(T)); }
    explicit DevBuf(const std::vector<T>& v) : DevBuf(v.size()) { if (!v.empty()) h2d(v.data(), v.size()); }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete;
    void h2d(const T* s, size_t n) { cudaMemcpy(p, s, n * sizeof(T), cudaMemcpyHostToDevice); }
    void zero(size_t n) { cudaMemset(p, 0, n * sizeof(T)); }
    std::vector<T> d2h(size_t n) const { std::vector<T> v(n); cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost); return v; }
};
__global__ void test_inv_ue4m3_dyadic_rcp_kernel(uint32_t* errs) {
    const uint8_t sb = (uint8_t) threadIdx.x;
    for (int e = 1; e <= 250; ++e) {
        const float g = __uint_as_float((uint32_t) e << 23), r = oz::dyadic_rcp(g), sd = oz::ue4m3_to_f32(sb) * g;
        const bool ok = oz::dyadic_fast_rcp_ok(g);
        if (ok != (e >= 10 && e <= 244) || __float_as_uint(r) != __float_as_uint(oz::safe_rcp(g)) ||
            __float_as_uint(oz::inv_ue4m3_g(sb, sd, r, ok)) != __float_as_uint(oz::safe_rcp(sd))) atomicAdd(errs, 1u);
    }
    const float edges[6] = {0.0f, -0.0f, -1.0f, __uint_as_float(0x7F800000u), 1.5f, __uint_as_float(0x7FC00000u)};
    for (int i = 0; i < 6; ++i) {
        const float g = edges[i], sd = oz::ue4m3_to_f32(sb) * g; const bool ok = oz::dyadic_fast_rcp_ok(g);
        if (ok || (i != 4 && __float_as_uint(oz::dyadic_rcp(g)) != __float_as_uint(oz::safe_rcp(g))) ||
            __float_as_uint(oz::inv_ue4m3_g(sb, sd, 0.0f, ok)) != __float_as_uint(oz::safe_rcp(sd))) atomicAdd(errs, 1u);
    }
    if (sb == 0u) {
        float x[16]; for (int i = 0; i < 16; ++i) x[i] = (float) (i - 7) * 0.37f;
        uint8_t sa = 0, sb2 = 0; uint32_t wa[2], wb[2];
        const float ea = oz::e2m1_block_lse_adj(x, 0x38u, 1.5f, sa, wa), eb = oz::e2m1_block_lse<false>(x, 0x38u, 1.5f, 0.0f, false, sb2, wb);
        if (sa != sb2 || wa[0] != wb[0] || wa[1] != wb[1] || __float_as_uint(ea) != __float_as_uint(eb)) atomicAdd(errs, 1u);
    }
}
template <bool SH>
__device__ float ref_q_pass(float* xv, float bm, float amax, float g, float ig, uint8_t* dc, uint8_t* ds, int64_t b, int& hit) {
    const uint8_t sb = oz::f32_to_ue4m3_rn(bm * ig * (1.0f / 6.0f)); if (bm > 0.0f && bm >= 1e-4f * amax && sb == 0u) hit = 1;
    const float sd = oz::ue4m3_to_f32(sb) * g; uint32_t w[2]; oz::e2m1_block<SH>(xv, oz::safe_rcp(sd), w);
    *reinterpret_cast<uint2*>(dc + b * 8) = make_uint2(w[0], w[1]); ds[b] = sb; return oz::e2m1_residual<SH>(xv, w, sd);
}
template <typename XT, bool SH>
__global__ void ref_quant_s3_streaming_kernel(const XT* __restrict__ x, uint8_t* __restrict__ ac, uint8_t* __restrict__ as,
                                              float* __restrict__ ags, uint8_t* __restrict__ uf, int64_t rows, int64_t cols) {
    const int lane = threadIdx.x & 31; const int64_t tok = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5), nb = cols >> 4;
    if (tok >= rows) return;
    const size_t rc = (size_t) (cols >> 1), rs = (size_t) (cols >> 4); const XT* xr = x + tok * cols;
    uint8_t *c0 = ac + (size_t) (tok * 3) * rc, *s0 = as + (size_t) (tok * 3) * rs, *c1 = c0 + rc, *s1 = s0 + rs, *c2 = c1 + rc, *s2 = s1 + rs;
    int hit = 0; float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) { float v[16]; oz::load_x16(xr + (b << 4), v); for (int j = 0; j < 16; ++j) a0 = fmaxf(a0, fabsf(v[j])); }
    a0 = oz::warp_max(a0); const float g0 = oz::dyadic_ceil_scale(a0), ig0 = oz::safe_rcp(g0); if (lane == 0) ags[tok * 3] = g0;
    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16], bm = 0.0f; oz::load_x16(xr + (b << 4), xv); for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(xv[j]));
        a1 = fmaxf(a1, ref_q_pass<SH>(xv, bm, a0, g0, ig0, c0, s0, b, hit));
    }
    a1 = oz::warp_max(a1); const float g1 = oz::dyadic_ceil_scale(a1), ig1 = oz::safe_rcp(g1); if (lane == 0) ags[tok * 3 + 1] = g1;
    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16]; oz::load_x16(xr + (b << 4), xv); const uint2 u0 = *reinterpret_cast<const uint2*>(c0 + b * 8); const uint32_t w0[2] = {u0.x, u0.y};
        a2 = fmaxf(a2, ref_q_pass<SH>(xv, oz::e2m1_residual<SH>(xv, w0, oz::ue4m3_to_f32(s0[b]) * g0), a1, g1, ig1, c1, s1, b, hit));
    }
    a2 = oz::warp_max(a2); const float g2 = oz::dyadic_ceil_scale(a2), ig2 = oz::safe_rcp(g2); if (lane == 0) ags[tok * 3 + 2] = g2;
    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16]; oz::load_x16(xr + (b << 4), xv);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c0 + b * 8), u1 = *reinterpret_cast<const uint2*>(c1 + b * 8);
        const uint32_t w0[2] = {u0.x, u0.y}, w1[2] = {u1.x, u1.y}; (void) oz::e2m1_residual<SH>(xv, w0, oz::ue4m3_to_f32(s0[b]) * g0);
        const float bm = oz::e2m1_residual<SH>(xv, w1, oz::ue4m3_to_f32(s1[b]) * g1);
        const uint8_t sb0 = oz::f32_to_ue4m3_rn(bm * ig2 * (1.0f / 6.0f)); if (bm > 0.0f && bm >= 1e-4f * a2 && sb0 == 0u) hit = 1;
        uint8_t sb = sb0; uint32_t w2[2]; (void) oz::e2m1_block_lse<SH>(xv, sb0, g2, 0.0f, false, sb, w2);
        *reinterpret_cast<uint2*>(c2 + b * 8) = make_uint2(w2[0], w2[1]); s2[b] = sb;
    }
    if (uf && lane == 0) uf[tok] = __ballot_sync(0xFFFFFFFFu, hit) ? 1u : 0u;
}
void test_g4c_quant_and_lut() {
    DevBuf<uint32_t> d_err(1); d_err.zero(1); test_inv_ue4m3_dyadic_rcp_kernel<<<1, 128>>>(d_err.p);
    check(d_err.d2h(1)[0] == 0u && cudaGetLastError() == cudaSuccess,
          "G4c-A: kInvUe4m3 + dyadic_rcp exhaustive 0-ULP (sb=0..127 x exp_u=1..250 + edges + non-dyadic)");
    std::mt19937 rng(4109); std::uniform_real_distribution<float> ud(-1.0f, 1.0f); bool q_ok = true, saw_uf = false;
    for (int K : {64, 512, 640, 1024}) {
        const int R = 8; const size_t a4b = ozaki_a4_bytes(R, K); std::vector<float> hxf((size_t) R * K, 0.0f);
        for (int k = 0; k < K; ++k) {
            hxf[k] = ud(rng); hxf[2 * K + k] = ud(rng) * 0.1f; hxf[3 * K + k] = ud(rng) * 1e-37f; hxf[4 * K + k] = ud(rng) * 1e-34f;
            hxf[5 * K + k] = ud(rng) * 1e36f; hxf[6 * K + k] = ud(rng) * 50.0f; hxf[7 * K + k] = (k & 15) == 0 ? 1e-41f : 0.0f;
        }
        hxf[2 * K] = 500.0f; hxf[3 * K] = 1e-37f;
        std::vector<uint16_t> hxb(hxf.size()); for (size_t i = 0; i < hxf.size(); ++i) hxb[i] = f32_to_bf16_rn(hxf[i]);
        DevBuf<float> dxf(hxf); DevBuf<uint16_t> dxb(hxb); DevBuf<uint8_t> da(a4b), dr(a4b), dufa(R), dufr(R);
        for (bool sh : {false, true}) for (bool bf : {false, true}) {
            da.zero(a4b); dr.zero(a4b); dufa.zero(R); dufr.zero(R);
            uint8_t* rsc = dr.p + oz::a4_codes_bytes(R, K); float* rgs = reinterpret_cast<float*>(dr.p + oz::a4_gs_offset(R, K));
            if (!sh && !bf) { ozaki_quantize_f32(dxf.p, nullptr, R, K, K, da.p, nullptr, dufa.p); ref_quant_s3_streaming_kernel<float, false><<<1, 256>>>(dxf.p, dr.p, rsc, rgs, dufr.p, R, K); }
            else if (!sh && bf) { ozaki_quantize_bf16(dxb.p, nullptr, R, K, K, da.p, nullptr, dufa.p); ref_quant_s3_streaming_kernel<uint16_t, false><<<1, 256>>>(dxb.p, dr.p, rsc, rgs, dufr.p, R, K); }
            else if (sh && !bf) { ozaki_quantize_type40_f32(dxf.p, nullptr, R, K, K, da.p, nullptr, dufa.p); ref_quant_s3_streaming_kernel<float, true><<<1, 256>>>(dxf.p, dr.p, rsc, rgs, dufr.p, R, K); }
            else { ozaki_quantize_type40_bf16(dxb.p, nullptr, R, K, K, da.p, nullptr, dufa.p); ref_quant_s3_streaming_kernel<uint16_t, true><<<1, 256>>>(dxb.p, dr.p, rsc, rgs, dufr.p, R, K); }
            const auto hufa = dufa.d2h(R); if (!eq_bits(da.d2h(a4b), dr.d2h(a4b)) || !eq_bits(hufa, dufr.d2h(R))) q_ok = false;
            for (uint8_t f : hufa) if (f) saw_uf = true;
        }
    }
    check(cudaGetLastError() == cudaSuccess && q_ok && saw_uf, "G4c-B: 1-pass (K={64..1024}) vs streaming 0-ULP (FP32/BF16 x T47/T40 + uf)");
}
void fill_split_w(std::vector<uint8_t>& c, std::vector<uint8_t>& s, int N, int K, bool smix, std::mt19937& rng) {
    c.resize((size_t) N * (K / 2)); s.resize((size_t) N * (K / 16)); std::uniform_int_distribution<int> bd(0, 255);
    for (auto& b : c) b = (uint8_t) bd(rng);
    for (size_t i = 0; i < s.size(); ++i) {
        uint8_t sc = (uint8_t) (0x24 + (i % 0x30));
        if (smix) { if (((i >> 2) % 16u) & (1u << (i & 3u))) sc |= 0x80u; if (i % 67 == 0) sc = (i & 1) ? 0xFFu : 0x7Fu; }
        s[i] = sc;
    }
}
void fill_split_blob(std::vector<uint8_t>& hb, int H, int F, bool smix, std::mt19937& rng, const float tl[4]) {
    const size_t pc = (size_t) H * F / 2, ps = (size_t) H * F / 16; hb.assign(3 * pc + 3 * ps + 16, 0);
    std::vector<uint8_t> c, s; fill_split_w(c, s, 3 * F, H, smix, rng);
    std::memcpy(hb.data(), c.data(), 3 * pc); std::memcpy(hb.data() + 3 * pc, s.data(), 3 * ps); std::memcpy(hb.data() + 3 * pc + 3 * ps, tl, 16);
}
void test_g4c_signed_deadwarp_and_odd_epilogue() {
    std::mt19937 rng(4211); std::uniform_real_distribution<float> ud(-0.5f, 0.5f); const float tl[4] = {0.02f, 0.025f, 0.03f, 0.0f};
    auto make_ma = [](uint8_t* db, size_t sb, int32_t* bnd, int H, int F, int M, uint8_t* a4) {
        OzakiMoeArgs a{}; a.base = db; a.stride = sb; a.bounds = bnd; a.n_experts = 1; a.hidden = H; a.ff = F;
        a.w_rows = 2 * F; a.w_cols = H; a.a4 = a4; a.a4_rows = M; a.ld_dst = F; a.swiglu = true; return a;
    };
    bool c_ok = true, d_ok = true, e_ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        const bool smix = (mode == 1); const int K = 256, Nn = 256, Nw = 1280, Msm = 8, Mpf = 24, F = 1024;
        std::vector<float> hx((size_t) Mpf * K); for (float& v : hx) v = ud(rng);
        std::vector<uint8_t> hwc, hws, hb; fill_split_w(hwc, hws, Nw, K, smix, rng); fill_split_blob(hb, K, F, smix, rng, tl);
        DevBuf<float> dx(hx), dys((size_t) Msm * Nn), dy1((size_t) Mpf * Nn), dy2((size_t) Mpf * Nw), dms((size_t) Mpf * F), dm1((size_t) Mpf * F), dm2((size_t) Mpf * F);
        DevBuf<uint8_t> dwc(hwc), dws(hws), da4(ozaki_a4_bytes(Mpf, K)), db(hb); DevBuf<int32_t> dbnd({0, Mpf}), dblks(2), dblkp(2);
        ozaki_quantize_f32(dx.p, nullptr, Msm, K, K, da4.p, nullptr); ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4.p, Msm, Nn, K, dys.p, nullptr, Nn, nullptr);
        ozaki_quantize_f32(dx.p, nullptr, Mpf, K, K, da4.p, nullptr); ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4.p, Mpf, Nn, K, dy1.p, nullptr, Nn, nullptr);
        ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4.p, Mpf, Nw, K, dy2.p, nullptr, Nw, nullptr);
        const auto ysm = dys.d2h((size_t) Msm * Nn), y128 = dy1.d2h((size_t) Mpf * Nn), y256 = dy2.d2h((size_t) Mpf * Nw);
        std::vector<double> ref, rg, ru, rsw((size_t) Mpf * F); fp64_split_gemm(hx, hwc, hws, 0.02f, Mpf, Nn, K, ref);
        if (compute_sqnr_db(ref, y128) <= 60.0 || std::memcmp(ysm.data(), y128.data(), ysm.size() * 4) != 0) c_ok = false;
        for (int m = 0; m < Mpf; ++m) if (std::memcmp(y128.data() + (size_t) m * Nn, y256.data() + (size_t) m * Nw, (size_t) Nn * 4) != 0) c_ok = false;
        ozaki_plan_blocks(dbnd.p, 1, dblks.p, true, nullptr); ozaki_plan_blocks(dbnd.p, 1, dblkp.p, false, nullptr);
        auto ma = make_ma(db.p, hb.size(), dbnd.p, K, F, Mpf, da4.p);
        ma.small_m = true; ma.blk_off = dblks.p; ma.blocks = 5; ma.dst_f32 = dms.p; ozaki_moe_split(ma, nullptr);
        ma.small_m = false; ma.blk_off = dblkp.p; ma.blocks = 1; ma.dst_f32 = dm1.p; ozaki_moe_split(ma, nullptr);
        ma.blocks = 24; ma.dst_f32 = dm2.p; ozaki_moe_split(ma, nullptr);   // n256=8 -> blocks>=22 hits prefill<true,true,256>
        const auto msm = dms.d2h((size_t) Mpf * F), m128 = dm1.d2h((size_t) Mpf * F), m256 = dm2.d2h((size_t) Mpf * F);
        const size_t pc = (size_t) K * F / 2, ps = (size_t) K * F / 16;
        fp64_split_gemm(hx, {hb.begin() + pc, hb.begin() + 2 * pc}, {hb.begin() + 3 * pc + ps, hb.begin() + 3 * pc + 2 * ps}, tl[0], Mpf, F, K, rg);
        fp64_split_gemm(hx, {hb.begin() + 2 * pc, hb.begin() + 3 * pc}, {hb.begin() + 3 * pc + 2 * ps, hb.begin() + 3 * pc + 3 * ps}, tl[1], Mpf, F, K, ru);
        for (size_t i = 0; i < rsw.size(); ++i) rsw[i] = (rg[i] / (1.0 + std::exp(-rg[i]))) * ru[i];
        if (compute_sqnr_db(rsw, m256) <= 58.0 || !eq_bits(msm, m128) || !eq_bits(msm, m256)) c_ok = false;
    }
    check(cudaGetLastError() == cudaSuccess && c_ok, "G4c-C: unsigned fast-skip & mixed signed-E4M3FN SQNR>60/58dB + 0-ULP (dense+MoE 128/256)");
    const int kMs[10] = {1, 5, 10, 15, 16, 20, 21, 35, 40, 41}, K = 256, Mmax = 41, F = 128;
    std::vector<float> hx((size_t) Mmax * K); for (float& v : hx) v = ud(rng);
    DevBuf<float> dx(hx); DevBuf<uint8_t> da4(ozaki_a4_bytes(Mmax, K));
    for (int N : {256, 2048}) {
        std::vector<uint8_t> hwc, hws; fill_split_w(hwc, hws, N, K, false, rng);
        DevBuf<uint8_t> dwc(hwc), dws(hws); DevBuf<float> dy((size_t) Mmax * N); std::vector<float> ref((size_t) Mmax * N);
        for (int r0 = 0; r0 < Mmax; r0 += 5) {
            const int rc = std::min(5, Mmax - r0); ozaki_quantize_f32(dx.p + (size_t) r0 * K, nullptr, rc, K, K, da4.p, nullptr);
            ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4.p, rc, N, K, dy.p, nullptr, N, nullptr);
            const auto sl = dy.d2h((size_t) rc * N); std::memcpy(ref.data() + (size_t) r0 * N, sl.data(), sl.size() * 4);
        }
        for (int m : kMs) {
            dy.zero((size_t) m * N); ozaki_quantize_f32(dx.p, nullptr, m, K, K, da4.p, nullptr); ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4.p, m, N, K, dy.p, nullptr, N, nullptr);
            if (std::memcmp(dy.d2h((size_t) m * N).data(), ref.data(), (size_t) m * N * 4) != 0) d_ok = false;
        }
    }
    std::vector<uint8_t> hb; fill_split_blob(hb, K, F, false, rng, tl);
    DevBuf<uint8_t> db(hb); DevBuf<int32_t> dbnd(2), dblks(2), dblkp(2);
    DevBuf<float> dfs((size_t) Mmax * F), df1((size_t) Mmax * F), df2((size_t) Mmax * F);
    DevBuf<uint16_t> dbs((size_t) Mmax * F), db1((size_t) Mmax * F), db2((size_t) Mmax * F);
    for (int m : kMs) {
        const int32_t bnd[2] = {0, m}; dbnd.h2d(bnd, 2);
        ozaki_plan_blocks(dbnd.p, 1, dblks.p, true, nullptr); ozaki_plan_blocks(dbnd.p, 1, dblkp.p, false, nullptr);
        const size_t n = (size_t) m * F; dfs.zero(n); df1.zero(n); df2.zero(n); dbs.zero(n); db1.zero(n); db2.zero(n);
        ozaki_quantize_f32(dx.p, nullptr, m, K, K, da4.p, nullptr); auto ma = make_ma(db.p, hb.size(), dbnd.p, K, F, m, da4.p);
        ma.small_m = true; ma.blk_off = dblks.p; ma.blocks = (m + 4) / 5; ma.dst_f32 = dfs.p; ma.dst_bf16 = dbs.p; ozaki_moe_split(ma, nullptr);
        ma.small_m = false; ma.blk_off = dblkp.p; ma.blocks = (m + 39) / 40; ma.dst_f32 = df1.p; ma.dst_bf16 = db1.p; ozaki_moe_split(ma, nullptr);
        ma.blocks = 170; ma.dst_f32 = df2.p; ma.dst_bf16 = db2.p; ozaki_moe_split(ma, nullptr);
        if (!eq_bits(dfs.d2h(n), df1.d2h(n)) || !eq_bits(dfs.d2h(n), df2.d2h(n)) || !eq_bits(dbs.d2h(n), db1.d2h(n)) || !eq_bits(dbs.d2h(n), db2.d2h(n))) d_ok = false;
    }
    check(cudaGetLastError() == cudaSuccess && d_ok, "G4c-D: dead-warp_m/subtile & small_m M={1..41} 0-ULP (dense+SwiGLU 128/256)");
    for (int M : {5, 21}) {
        const int Ke = 128, N = 129; std::vector<float> hxe((size_t) M * Ke); for (float& v : hxe) v = ud(rng);
        std::vector<uint8_t> hwc, hws; fill_split_w(hwc, hws, N, Ke, false, rng);
        DevBuf<float> dxe(hxe); DevBuf<uint8_t> dwc(hwc), dws(hws), da4e(ozaki_a4_bytes(M, Ke));
        ozaki_quantize_f32(dxe.p, nullptr, M, Ke, Ke, da4e.p, nullptr);
        for (int ld : {129, 130}) {
            DevBuf<float> df(std::vector<float>((size_t) M * ld, -999.0f));
            DevBuf<uint16_t> dbf(std::vector<uint16_t>((size_t) M * ld, 0xBEEFu));
            ozaki_dense_gemm(dwc.p, dws.p, 0.02f, da4e.p, M, N, Ke, df.p, dbf.p, ld, nullptr);
            const auto hf = df.d2h((size_t) M * ld); const auto hbf = dbf.d2h((size_t) M * ld);
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < N; ++c) if (hbf[(size_t) r * ld + c] != f32_to_bf16_rn(hf[(size_t) r * ld + c])) e_ok = false;
                if (ld == 130 && (hbf[(size_t) r * ld + 129] != 0xBEEFu || hf[(size_t) r * ld + 129] != -999.0f)) e_ok = false;
            }
        }
    }
    check(cudaGetLastError() == cudaSuccess && e_ok, "G4c-E: odd N=129 (ld=129 odd & ld=130 trailing col) BF16 epilogue 0-ULP & sentinel safe");
}

}  // namespace

#ifdef BASALT_HAS_QWEN35
namespace basalt::models::qwen35 { void register_safetensors_provider(); }
#endif

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    test_prmt_lut();
    test_crest_and_ozaki_parity();
    test_ozaki_grid_y_chunking();
    test_bf16_and_f8_w8a16_prefill_decode();
    test_g4c_quant_and_lut();
    test_g4c_signed_deadwarp_and_odd_epilogue();
#ifdef BASALT_HAS_QWEN35
    bool run_abba = false, ozaki_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--abba") == 0) run_abba = true;
        if (std::strcmp(argv[i], "--ozaki-only") == 0) ozaki_only = true;
    }
    basalt::models::qwen35::register_safetensors_provider();
    std::string home;
    if (const char* up = std::getenv("USERPROFILE")) home = up; else if (const char* hm = std::getenv("HOME")) home = hm;
    if (!home.empty()) {
        const fs::path hub = to_path(home) / ".cache" / "huggingface" / "hub";
        test_real_flagship_layer_sqnr_kld_and_abba("cado35", from_path(hub / "models--Cadododoom--Qwen3.6-35B-A3B-TextOnly-FP4" / "snapshots" / "d5a133031b08a21f59c8c57478c1ef1134e66e64"), run_abba, ozaki_only);
        test_real_flagship_layer_sqnr_kld_and_abba("nv122", from_path(hub / "models--nvidia--Qwen3.5-122B-A10B-NVFP4" / "snapshots" / "98915d837c4e7c87ac8296d02e89de19b3207e6d"), run_abba, ozaki_only);
    }
#else
    (void) argc; (void) argv;
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
