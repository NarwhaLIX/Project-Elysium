// tests/kernels/nvfp4_type40_ozaki_parity.cu - Exact-redzone FP64 parity, unsigned scales, asymmetric tail[2],
// SPLIT_HALF Type-47 permutation bit-identity, 5000x crest vs S=1, chained 2-stage MoE, and layout containment test.
#include "basalt/prefill/moe_fp4.hpp"
#include "prefill/moe_fp4_ozaki_quant.cuh"
#include "redzone.hpp"
#ifdef BASALT_HAS_QWEN4EXP
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#endif

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>
namespace { using namespace basalt::prefill::fp4;
int g_fail = 0; void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }
template <typename T> struct DevBuf {
    T* ptr = nullptr;
    explicit DevBuf(size_t n = 0) : ptr(n ? static_cast<T*>(redzone::exact_alloc(n * sizeof(T))) : nullptr) {}
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete; DevBuf& operator=(const DevBuf&) = delete;
    void h2d(const T* s, size_t n) { cudaMemcpy(ptr, s, n * sizeof(T), cudaMemcpyHostToDevice); }
    void d2h(T* d, size_t n, size_t off = 0) const { cudaMemcpy(d, ptr + off, n * sizeof(T), cudaMemcpyDeviceToHost); }
};
constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
double e2m1(uint8_t nib) { return (nib & 8u) ? -(double) kE2M1[nib & 7u] : (double) kE2M1[nib & 7u]; }
double ue4m3_u(uint8_t sc) {
    const uint8_t u = sc & 0x7Fu; if (u == 0x7Fu) return 0.0;
    const int e = (u >> 3) & 15, m = u & 7;
    return e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m / 8.0, e - 7);
}
uint16_t to_bf16(float x) { uint32_t u = 0; std::memcpy(&u, &x, 4);
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? (uint16_t) ((u >> 16) | 0x0040u) : (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
double bf16_f64(uint16_t b) { float f = 0.0f; const uint32_t u = (uint32_t) b << 16; std::memcpy(&f, &u, 4); return (double) f; }

void fill_t40(std::vector<uint8_t>& buf, size_t off, int N, int K, std::mt19937& rng, bool high_bit_sc) {
    constexpr uint8_t kEdge[8] = {0x00, 0x01, 0x07, 0x7E, 0x7F, 0x80, 0xFE, 0xFF};
    std::uniform_int_distribution<int> bd(0, 255); const size_t rb = (size_t) (K / 64) * 36u;
    for (int n = 0; n < N; ++n) for (int b = 0; b < K / 64; ++b) {
        uint8_t* blk = buf.data() + off + (size_t) n * rb + (size_t) b * 36u;
        for (int s = 0; s < 4; ++s) {
            const size_t idx = (size_t) n * (size_t) (K / 16) + (size_t) b * 4u + (size_t) s;
            uint8_t sc = (uint8_t) (0x20 + (idx % 0x28));
            if (high_bit_sc) sc = (idx % 13u == 0u) ? kEdge[(idx / 13u) & 7u] : ((idx & 3u) == 1u ? (uint8_t) (sc | 0x80u) : sc);
            blk[s] = sc;
        }
        for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) bd(rng);
    }
}
void fp64_t40(const std::vector<double>& x, const uint8_t* wbuf, int M, int N, int K, double scale,
              std::vector<double>& y, std::vector<double>* wn = nullptr) {
    y.assign((size_t) M * (size_t) N, 0.0); if (wn) wn->assign((size_t) N, 0.0);
    const size_t rb = (size_t) (K / 64) * 36u; std::vector<double> wr((size_t) K);
    for (int n = 0; n < N; ++n) {
        double w2 = 0.0;
        for (int b = 0; b < K / 64; ++b) {
            const uint8_t* blk = wbuf + (size_t) n * rb + (size_t) b * 36u;
            for (int sb = 0; sb < 4; ++sb) {
                const double sc = ue4m3_u(blk[sb]) * scale; const uint8_t* c = blk + 4 + sb * 8;
                for (int j = 0; j < 8; ++j) {
                    const double v0 = e2m1(c[j] & 0xFu) * sc, v1 = e2m1(c[j] >> 4) * sc;
                    wr[(size_t) b * 64 + sb * 16 + j] = v0; wr[(size_t) b * 64 + sb * 16 + j + 8] = v1; w2 += v0 * v0 + v1 * v1;
                }
            }
        }
        if (wn) (*wn)[(size_t) n] = std::sqrt(w2);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0; const double* xr = x.data() + (size_t) m * (size_t) K;
            for (int k = 0; k < K; ++k) acc += xr[k] * wr[(size_t) k];
            y[(size_t) m * (size_t) N + n] = acc;
        }
    }
}
struct OpRef { std::vector<double> y, bwd_den; };
OpRef fp64_t40_op(const std::vector<double>& x, const uint8_t* wbuf, int M, int N, int K, bool swiglu, const float* tail) {
    OpRef o; std::vector<double> xn((size_t) M, 0.0), wn0, wn1; o.bwd_den.resize((size_t) M * (size_t) N);
    for (int m = 0; m < M; ++m) {
        double s = 0.0; for (int k = 0; k < K; ++k) { const double v = x[(size_t) m * K + k]; s += v * v; }
        xn[(size_t) m] = std::sqrt(s);
    }
    if (!swiglu) {
        fp64_t40(x, wbuf, M, N, K, tail[2], o.y, &wn0);
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) o.bwd_den[(size_t) m * N + n] = xn[m] * wn0[n];
        return o;
    }
    std::vector<double> g, u; fp64_t40(x, wbuf, M, N, K, tail[0], g, &wn0);
    fp64_t40(x, wbuf + (size_t) N * (size_t) (K / 64) * 36u, M, N, K, tail[1], u, &wn1);
    o.y.resize(g.size());
    for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
        const size_t i = (size_t) m * N + n;
        const double sig = 1.0 / (1.0 + std::exp(-g[i])), dsilu = sig * (1.0 + g[i] * (1.0 - sig));
        o.y[i] = g[i] * sig * u[i];
        o.bwd_den[i] = (std::fabs(dsilu * u[i]) * wn0[n] + std::fabs(g[i] * sig) * wn1[n]) * xn[m];
    }
    return o;
}
void dequant_a4_t40(const std::vector<uint8_t>& a4, int M, int K, std::vector<double>& x3) {
    x3.assign((size_t) M * (size_t) K, 0.0);
    const size_t sc_off = oz::a4_codes_bytes(M, K);
    const float* gs = reinterpret_cast<const float*>(a4.data() + oz::a4_gs_offset(M, K));
    for (int m = 0; m < M; ++m) for (int sl = 0; sl < 3; ++sl) {
        const double g = (double) gs[m * 3 + sl];
        const uint8_t* cr = a4.data() + (size_t) (m * 3 + sl) * (size_t) (K / 2);
        const uint8_t* sr = a4.data() + sc_off + (size_t) (m * 3 + sl) * (size_t) (K / 16);
        for (int sb = 0; sb < K / 16; ++sb) {
            const double eff = ue4m3_u(sr[sb]) * g;
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = cr[(size_t) sb * 8 + j];
                x3[(size_t) m * K + sb * 16 + j] += e2m1(by & 0xFu) * eff;
                x3[(size_t) m * K + sb * 16 + j + 8] += e2m1(by >> 4) * eff;
            }
        }
    }
}
struct ErrStats { double sqnr_db = 0.0, row_l2 = 0.0, bwd = 0.0, rms_rel = 0.0; bool finite = true; };
ErrStats eval_err(const std::vector<double>& ref, const std::vector<float>& est, int M, int N,
                  const std::vector<double>* bwd_den = nullptr) {
    ErrStats r; double sig = 0.0, err = 0.0;
    for (int m = 0; m < M; ++m) {
        double r2 = 0.0, e2 = 0.0, max_e = 0.0;
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t) m * N + n;
            if (!std::isfinite(est[i])) r.finite = false;
            const double d = std::fabs(ref[i] - (double) est[i]);
            r2 += ref[i] * ref[i]; e2 += d * d; max_e = std::max(max_e, d); sig += ref[i] * ref[i]; err += d * d;
            if (bwd_den) r.bwd = std::max(r.bwd, d / std::max((*bwd_den)[i], 1e-6));
        }
        r.rms_rel = std::max(r.rms_rel, max_e / std::max(std::sqrt(r2 / (double) std::max(1, N)), 1e-6));
        r.row_l2 = std::max(r.row_l2, std::sqrt(e2) / std::max(std::sqrt(r2), 1e-6));
    }
    r.sqnr_db = err <= 0.0 ? 200.0 : 10.0 * std::log10(sig / err);
    return r;
}
void run_shape_case(int M, int N, int K, bool swiglu, bool small_m, std::mt19937& rng) {
    const int w_rows = swiglu ? 2 * N : N;
    const size_t w_b = (size_t) w_rows * (size_t) (K / 64) * 36u, blob_b = w_b + 16u;
    std::vector<uint8_t> hblob(blob_b, 0); fill_t40(hblob, 0, w_rows, K, rng, true);
    const float tail[4] = {1.37f, 0.61f, 2.11f, 999.0f}; std::memcpy(hblob.data() + w_b, tail, 16);
    std::uniform_real_distribution<float> ud(-0.02f, 0.02f);
    std::vector<float> hx((size_t) M * K), hy((size_t) M * N); for (float& v : hx) v = ud(rng);
    DevBuf<uint8_t> d_blob(blob_b), d_a4(ozaki_a4_bytes(M, K));
    DevBuf<float> d_x(hx.size()), d_y(hy.size()); DevBuf<int32_t> d_bounds(2), d_blk(2);
    const int32_t hb[2] = {0, M};
    d_blob.h2d(hblob.data(), blob_b); d_x.h2d(hx.data(), hx.size()); d_bounds.h2d(hb, 2);
    ozaki_plan_blocks(d_bounds.ptr, 1, d_blk.ptr, small_m, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, M, K, K, d_a4.ptr, nullptr);
    OzakiMoeArgs a{}; a.base = d_blob.ptr; a.stride = blob_b; a.tail_off = w_b; a.bounds = d_bounds.ptr; a.blk_off = d_blk.ptr;
    a.n_experts = 1; a.hidden = K; a.ff = N; a.blocks = ozaki_max_blocks(M, 1, small_m); a.w_rows = w_rows; a.w_cols = K;
    a.a4 = d_a4.ptr; a.a4_rows = M; a.dst_f32 = d_y.ptr; a.ld_dst = N; a.swiglu = swiglu; a.small_m = small_m;
    ozaki_moe_type40(a, nullptr); d_y.d2h(hy.data(), hy.size());
    std::vector<double> xd(hx.begin(), hx.end()), x3;
    const OpRef ref = fp64_t40_op(xd, hblob.data(), M, N, K, swiglu, tail);
    const ErrStats es = eval_err(ref.y, hy, M, N, &ref.bwd_den);
    std::vector<uint8_t> ha4(ozaki_a4_bytes(M, K), 0);
    const size_t cs_b = oz::a4_codes_bytes(M, K) + oz::a4_scales_bytes(M, K), gs_o = oz::a4_gs_offset(M, K);
    d_a4.d2h(ha4.data(), cs_b); d_a4.d2h(ha4.data() + gs_o, (size_t) M * 12u, gs_o);
    dequant_a4_t40(ha4, M, K, x3);
    const OpRef ref3 = fp64_t40_op(x3, hblob.data(), M, N, K, swiglu, tail);
    const ErrStats eq = eval_err(x3, hx, M, K), e3 = eval_err(ref3.y, hy, M, N, &ref3.bwd_den);
    char label[200];
    std::snprintf(label, sizeof(label), "T40 M=%d N=%d K=%d sw=%d sm=%d SQNR=%.2fdB rowL2=%.2e bwd=%.2e qL2=%.2e e3L2=%.2e e3bwd=%.2e",
                  M, N, K, (int) swiglu, (int) small_m, es.sqnr_db, es.row_l2, es.bwd, eq.row_l2, e3.row_l2, e3.bwd);
    check(cudaGetLastError() == cudaSuccess && es.finite && es.sqnr_db > 58.0 && es.row_l2 < 1.8e-3 &&
          es.bwd < 5e-4 && eq.row_l2 < 1.0e-3 && e3.finite && e3.row_l2 < 2e-6 && e3.bwd < 1e-5, label);
}
void test_invariance_permutation_and_crest(std::mt19937& rng) {
    const int M = 64, H = 640, F = 512;
    const size_t rb_h = (size_t) (H / 64) * 36u, w_b = (size_t) (2 * F) * rb_h, b40_b = w_b + 16u;
    const size_t pc = (size_t) H * F / 2, ps = (size_t) H * F / 16;
    std::vector<uint8_t> b40(b40_b, 0), b47(3 * pc + 3 * ps + 16, 0); fill_t40(b40, 0, 2 * F, H, rng, false);
    const float tail[4] = {1.37f, 0.61f, 2.11f, 0.0f}; std::memcpy(b40.data() + w_b, tail, 16);
    for (int br = 0; br < 2; ++br) for (int n = 0; n < F; ++n) for (int b = 0; b < H / 64; ++b) {
        const uint8_t* src = b40.data() + (size_t) (br * F + n) * rb_h + b * 36;
        std::memcpy(b47.data() + 3 * pc + (size_t) (br + 1) * ps + (size_t) n * (H / 16) + b * 4, src, 4);
        std::memcpy(b47.data() + (size_t) (br + 1) * pc + (size_t) n * (H / 2) + b * 32, src + 4, 32);
    }
    std::memcpy(b47.data() + 3 * pc + 3 * ps, tail, 16);
    std::uniform_real_distribution<float> ud(-0.2f, 0.2f); std::vector<float> hx((size_t) M * H), hxp((size_t) M * H);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < H; ++k) hx[(size_t) m * H + k] = ud(rng);
        if (m == 0) { hx[3] = 1000.0f; hx[4] = 433.0f; }
        if (m == 1) { hx[H] = 100000.0f; hx[H + 1] = -100000.0f; }
        if (m == 2) std::fill_n(hx.data() + 2u * H, H, 1e-36f);
        if (m == 3) std::fill_n(hx.data() + 3u * H, H, 1e-40f);
        for (int sb = 0; sb < H / 16; ++sb) for (int j = 0; j < 8; ++j) {
            hxp[(size_t) m * H + sb * 16 + 2 * j] = hx[(size_t) m * H + sb * 16 + j];
            hxp[(size_t) m * H + sb * 16 + 2 * j + 1] = hx[(size_t) m * H + sb * 16 + j + 8];
        }
    }
    DevBuf<uint8_t> d_b40(b40_b), d_b47(b47.size()), d_a40(ozaki_a4_bytes(M, H)), d_a47(ozaki_a4_bytes(M, H)), d_s1(token_bytes(1, H));
    DevBuf<float> d_x(hx.size()), d_xp(hxp.size()), d_y40((size_t) M * F), d_y47((size_t) M * F), d_ysm((size_t) M * F), d_ym1(F), d_gs1(1), d_ys1(F);
    DevBuf<int32_t> d_b64(2), d_b1(2), d_k64(2), d_ksm(2), d_ids1(1); const int32_t hb64[2] = {0, M}, hb1[2] = {0, 1}, z0 = 0;
    d_b40.h2d(b40.data(), b40_b); d_b47.h2d(b47.data(), b47.size()); d_x.h2d(hx.data(), hx.size()); d_xp.h2d(hxp.data(), hxp.size());
    d_b64.h2d(hb64, 2); d_b1.h2d(hb1, 2); d_ids1.h2d(&z0, 1);
    ozaki_plan_blocks(d_b64.ptr, 1, d_k64.ptr, false, nullptr); ozaki_plan_blocks(d_b64.ptr, 1, d_ksm.ptr, true, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, M, H, H, d_a40.ptr, nullptr); ozaki_quantize_f32(d_xp.ptr, nullptr, M, H, H, d_a47.ptr, nullptr);
    std::vector<uint8_t> ha40(ozaki_a4_bytes(M, H)), ha47(ozaki_a4_bytes(M, H));
    d_a40.d2h(ha40.data(), ha40.size()); d_a47.d2h(ha47.data(), ha47.size());
    bool c2_nz = false; for (size_t i = 0; i < (size_t) (H / 2); ++i) c2_nz = c2_nz || (ha40[2u * (size_t) (H / 2) + i] != 0u);
    check(c2_nz && std::memcmp(ha40.data(), ha47.data(), ha40.size()) == 0, "SPLIT_HALF quantizer memcmp==0 vs Type-47 & c2!=0");
    OzakiMoeArgs a40{}; a40.base = d_b40.ptr; a40.stride = b40_b; a40.tail_off = w_b; a40.bounds = d_b64.ptr; a40.blk_off = d_k64.ptr;
    a40.n_experts = 1; a40.hidden = H; a40.ff = F; a40.blocks = ozaki_max_blocks(M, 1, false);
    a40.w_rows = 2 * F; a40.w_cols = H; a40.a4 = d_a40.ptr; a40.a4_rows = M; a40.dst_f32 = d_y40.ptr; a40.ld_dst = F; a40.swiglu = true;
    ozaki_moe_type40(a40, nullptr);
    OzakiMoeArgs a47 = a40; a47.base = d_b47.ptr; a47.stride = b47.size(); a47.a4 = d_a47.ptr; a47.dst_f32 = d_y47.ptr; ozaki_moe_split(a47, nullptr);
    OzakiMoeArgs asm40 = a40; asm40.small_m = true; asm40.blk_off = d_ksm.ptr; asm40.blocks = ozaki_max_blocks(M, 1, true); asm40.dst_f32 = d_ysm.ptr; ozaki_moe_type40(asm40, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, 1, H, H, d_a40.ptr, nullptr); ozaki_plan_blocks(d_b1.ptr, 1, d_ksm.ptr, true, nullptr);
    OzakiMoeArgs am1 = asm40; am1.bounds = d_b1.ptr; am1.blocks = ozaki_max_blocks(1, 1, true); am1.a4_rows = 1; am1.dst_f32 = d_ym1.ptr; ozaki_moe_type40(am1, nullptr);
    std::vector<float> hy40((size_t) M * F), hy47((size_t) M * F), hysm((size_t) M * F), hym1(F), hys1(F);
    d_y40.d2h(hy40.data(), hy40.size()); d_y47.d2h(hy47.data(), hy47.size()); d_ysm.d2h(hysm.data(), hysm.size()); d_ym1.d2h(hym1.data(), F);
    check(std::all_of(hy40.begin(), hy40.end(), [](float v) { return std::isfinite(v); }), "T40 +-100,000 & near-subnormal -> 0 NaN/Inf");
    check(std::memcmp(hy40.data(), hy47.data(), hy40.size() * 4) == 0, "T40 vs T47 SPLIT_HALF permutation memcmp == 0");
    check(std::memcmp(hy40.data(), hysm.data(), hy40.size() * 4) == 0, "T40 small_m=true vs small_m=false memcmp == 0");
    check(std::memcmp(hy40.data(), hym1.data(), (size_t) F * 4) == 0, "T40 0-ULP row-count invariance (M=1 vs M=64 row 0)");
    quantize_tokens(d_x.ptr, 1, H, H, d_s1.ptr, d_gs1.ptr, nullptr, false);
    Product ps1{}; ps1.blob[0] = d_b40.ptr; ps1.w_rows = 2 * F; ps1.w_cols = H; ps1.n = 1; ps1.a4 = d_s1.ptr; ps1.gs = d_gs1.ptr;
    ps1.bounds = d_b1.ptr; ps1.ids = d_ids1.ptr; ps1.tokens = 1; ps1.swiglu = true; ps1.tail_off = w_b; ps1.dst = d_ys1.ptr; ps1.ld_dst = F; ps1.max_rows = 1;
    run(ps1, nullptr); d_ys1.d2h(hys1.data(), F); for (float& v : hys1) v /= tail[2];
    std::vector<double> x0(hx.begin(), hx.begin() + H); const OpRef ref0 = fp64_t40_op(x0, b40.data(), 1, F, H, true, tail);
    const ErrStats e_oz = eval_err(ref0.y, hym1, 1, F), e_s1 = eval_err(ref0.y, hys1, 1, F);
    std::printf("info 5000x crest SQNR: Ozaki-S3=%.2fdB vs S=1=%.2fdB (delta=+%.2fdB)\n", e_oz.sqnr_db, e_s1.sqnr_db, e_oz.sqnr_db - e_s1.sqnr_db);
    check(e_oz.sqnr_db >= e_s1.sqnr_db + 20.0, "T40 Ozaki-S3 >= +20 dB SQNR win over S=1 on 5000x crest");
}
void test_chained_2stage_moe(std::mt19937& rng) {
    const int H = 512, F = 640, r0 = 5, nr = 13, tot = 24;
    const size_t dn_off = (size_t) (2 * F) * (size_t) (H / 64) * 36u, tl_off = dn_off + (size_t) H * (size_t) (F / 64) * 36u, blob_b = tl_off + 16u;
    std::vector<uint8_t> b0(blob_b, 0), b1(blob_b, 0);
    fill_t40(b0, 0, 2 * F, H, rng, true); fill_t40(b0, dn_off, H, F, rng, true);
    fill_t40(b1, 0, 2 * F, H, rng, true); fill_t40(b1, dn_off, H, F, rng, true);
    const float t0[4] = {1.37f, 0.61f, 2.11f, 999.0f}, t1[4] = {0.83f, 1.49f, 1.73f, -777.0f};
    std::memcpy(b0.data() + tl_off, t0, 16); std::memcpy(b1.data() + tl_off, t1, 16);
    std::uniform_real_distribution<float> ud(-0.02f, 0.02f); std::vector<float> hx((size_t) tot * H); for (float& v : hx) v = ud(rng);
    const int32_t hb[3] = {r0, r0 + 6, r0 + nr}; std::vector<int32_t> hids(tot); for (int i = 0; i < tot; ++i) hids[i] = (i * 7 + 3) % tot;
    DevBuf<uint8_t> d_b0(blob_b), d_b1(blob_b), d_a4x(ozaki_a4_bytes(tot, H)), d_a4h(ozaki_a4_bytes(tot, F));
    DevBuf<unsigned long long> d_blobs(2); DevBuf<float> d_x(hx.size()), d_y((size_t) tot * H);
    DevBuf<uint16_t> d_hbf((size_t) tot * F), d_ybf((size_t) tot * H); DevBuf<int32_t> d_bounds(3), d_blk(3), d_ids(tot);
    d_b0.h2d(b0.data(), blob_b); d_b1.h2d(b1.data(), blob_b); d_x.h2d(hx.data(), hx.size()); d_bounds.h2d(hb, 3); d_ids.h2d(hids.data(), tot);
    OzakiBlobTable bt; bt.n = 2; bt.blob[0] = d_b0.ptr; bt.blob[1] = d_b1.ptr;
    ozaki_write_blobs(bt, d_blobs.ptr, nullptr); ozaki_plan_blocks(d_bounds.ptr, 2, d_blk.ptr, false, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, tot, H, H, d_a4x.ptr, nullptr);
    OzakiMoeArgs gu{}; gu.blobs = d_blobs.ptr; gu.bounds = d_bounds.ptr; gu.blk_off = d_blk.ptr; gu.ids = d_ids.ptr;
    gu.n_experts = 2; gu.hidden = H; gu.ff = F; gu.blocks = ozaki_max_blocks(tot, 2, false);
    gu.w_rows = 2 * F; gu.w_cols = H; gu.a4 = d_a4x.ptr; gu.a4_rows = tot; gu.dst_bf16 = d_hbf.ptr; gu.ld_dst = F; gu.tail_off = tl_off; gu.swiglu = true;
    ozaki_moe_type40(gu, nullptr);
    ozaki_quantize_type40_bf16(d_hbf.ptr, nullptr, tot, F, F, d_a4h.ptr, nullptr, nullptr, d_bounds.ptr, d_bounds.ptr + 2, tot);
    OzakiMoeArgs dn = gu; dn.swiglu = false; dn.ids = nullptr; dn.w_off = dn_off; dn.w_rows = H; dn.w_cols = F;
    dn.a4 = d_a4h.ptr; dn.a4_rows = tot; dn.dst_f32 = d_y.ptr; dn.dst_bf16 = d_ybf.ptr; dn.ld_dst = H;
    ozaki_moe_type40(dn, nullptr);
    std::vector<float> est((size_t) nr * H); std::vector<uint16_t> hh((size_t) nr * F), hybf((size_t) nr * H);
    d_y.d2h(est.data(), est.size(), (size_t) r0 * H); d_hbf.d2h(hh.data(), hh.size(), (size_t) r0 * F); d_ybf.d2h(hybf.data(), hybf.size(), (size_t) r0 * H);
    std::vector<double> ref_st2((size_t) nr * H), ref_e2e((size_t) nr * H); bool bf_ok = true;
    for (int e = 0; e < 2; ++e) {
        const auto& eb = e == 0 ? b0 : b1; const float* tl = e == 0 ? t0 : t1; const int a = hb[e], b = hb[e + 1], m = b - a;
        std::vector<double> xe((size_t) m * H), h_act((size_t) m * F);
        for (int i = 0; i < m; ++i) {
            for (int k = 0; k < H; ++k) xe[(size_t) i * H + k] = hx[(size_t) hids[a + i] * H + k];
            for (int c = 0; c < F; ++c) h_act[(size_t) i * F + c] = bf16_f64(hh[(size_t) (a - r0 + i) * F + c]);
        }
        const OpRef hr = fp64_t40_op(xe, eb.data(), m, F, H, true, tl);
        const OpRef y2 = fp64_t40_op(h_act, eb.data() + dn_off, m, H, F, false, tl);
        const OpRef ye = fp64_t40_op(hr.y, eb.data() + dn_off, m, H, F, false, tl);
        for (int i = 0; i < m; ++i) for (int c = 0; c < H; ++c) {
            const size_t oi = (size_t) (a - r0 + i) * H + c;
            ref_st2[oi] = y2.y[(size_t) i * H + c]; ref_e2e[oi] = ye.y[(size_t) i * H + c];
            if (to_bf16(est[oi]) != hybf[oi]) bf_ok = false;
        }
    }
    const ErrStats e2 = eval_err(ref_st2, est, nr, H), ee = eval_err(ref_e2e, est, nr, H);
    std::printf("info chained MoE r0=%d nr=%d stage2=%.2fdB e2e=%.2fdB\n", r0, nr, e2.sqnr_db, ee.sqnr_db);
    check(cudaGetLastError() == cudaSuccess && e2.finite && e2.sqnr_db > 58.0 && ee.sqnr_db > 52.0 && bf_ok,
          "Chained 2-stage MoE (ozaki_write_blobs + r0>0 + device-range quant + tail[2] + dst_bf16)");
}
#ifdef BASALT_HAS_QWEN4EXP
void test_qwen4exp_layout_containment() {
    namespace cpu = basalt::kernels::cpu; using basalt::prefill::Prefill;
    basalt::core::ModelGeometry g; std::ostringstream t; t << "# experts v6: test\n"; std::string err; uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cpu::NativeFmt f; if (!cpu::native_fmt(40, 40, 2560, 640, f, err)) { check(false, "native_fmt"); return; }
        t << l << " 40 40 " << off << ' ' << f.bytes << '\n'; off += f.bytes * 512;
    }
    check(cpu::expert_layout_load_text(t.str(), g.n_layers, 512, err, 2560, 640), "qwen4exp NVFP4 expert_layout load");
    bool ok = true; basalt::core::SessionState ss; basalt::core::QsaState qs;
    qs.max_cells = 300000; qs.kv_mode = 0; qs.kv_int8 = true; qs.n_pages = 1024; ss.qsa_states = &qs;
    Prefill::set_stream_all_min(2048); Prefill::set_ring_depth(256);
    for (bool hc_bf16 : {false, true}) { g.hc_bf16 = hc_bf16;
        for (int64_t ff : {int64_t{320}, int64_t{640}}) { g.n_ff = ff;
            for (int64_t T : {int64_t{1}, int64_t{64}, int64_t{256}, int64_t{512}, int64_t{1023},
                              int64_t{1024}, int64_t{2048}, int64_t{8192}})
                for (bool src : {false, true}) { uint64_t u = 0, c = 0; if (!Prefill::layout_fits(g, ss, T, src, &u, &c, false)) ok = false; }
        }
    }
    ss.qsa_states = nullptr;
    check(ok, "W7-TG-11 qwen4exp Prefill::layout_fits() m.Hq containment (hc_bf16 x T={1..8192} x FF={320,640})");
}
#endif
}  // namespace
int main() {
    int n_dev = 0; if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    std::mt19937 rng(202604);
    run_shape_case(1, 512, 512, false, true, rng);    run_shape_case(5, 640, 640, true, true, rng);
    run_shape_case(13, 640, 1024, true, false, rng);  run_shape_case(64, 2048, 640, false, false, rng);
    run_shape_case(128, 512, 2048, true, false, rng); run_shape_case(5, 2560, 512, true, false, rng);
    test_invariance_permutation_and_crest(rng); test_chained_2stage_moe(rng);
#ifdef BASALT_HAS_QWEN4EXP
    test_qwen4exp_layout_containment();
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all passed"); return g_fail ? 1 : 0;
}
