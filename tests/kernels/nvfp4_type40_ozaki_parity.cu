// tests/kernels/nvfp4_type40_ozaki_parity.cu - Exact-redzone FP64 parity, unsigned scales, asymmetric tail[2],
// SPLIT_HALF Type-47 permutation bit-identity, 5000x crest vs S=1, chained 2-stage MoE, and layout containment test.
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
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
#include <limits>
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
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    void h2d(const T* s, size_t n) { cudaMemcpy(ptr, s, n * sizeof(T), cudaMemcpyHostToDevice); }
    void d2h(T* d, size_t n, size_t off = 0) const { cudaMemcpy(d, ptr + off, n * sizeof(T), cudaMemcpyDeviceToHost); }
};
constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
double e2m1(uint8_t nib) { return (nib & 8u) ? -(double) kE2M1[nib & 7u] : (double) kE2M1[nib & 7u]; }
double ue4m3_u(uint8_t sc) { const uint8_t u = sc & 0x7Fu; if (u == 0x7Fu) return 0.0;
    return (u >> 3) == 0 ? std::ldexp((double) (u & 7), -9) : std::ldexp(1.0 + (double) (u & 7) / 8.0, (int) ((u >> 3) & 15) - 7); }
uint16_t to_bf16(float x) { uint32_t u = 0; std::memcpy(&u, &x, 4);
    return (u & 0x7FFFFFFFu) > 0x7F800000u ? (uint16_t) ((u >> 16) | 0x0040u) : (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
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
    y.assign((size_t) M * N, 0.0); if (wn) wn->assign((size_t) N, 0.0);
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
        for (int m = 0; m < M; ++m) { double acc = 0.0; for (int k = 0; k < K; ++k) acc += x[(size_t) m * K + k] * wr[(size_t) k]; y[(size_t) m * N + n] = acc; }
    }
}
struct ActCfg { bool gelu = false; float limit = 0.0f, cg = 0.0f, cu = 0.0f; };
struct OpRef { std::vector<double> y, bwd_den; double max_abs_g = 0.0, max_abs_u = 0.0; };
OpRef fp64_t40_op(const std::vector<double>& x, const uint8_t* wbuf, int M, int N, int K, bool swiglu, const float* tail,
                  ActCfg act = {}) {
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
        const double gv = g[i], uv = u[i];
        o.max_abs_g = std::max(o.max_abs_g, std::fabs(gv)); o.max_abs_u = std::max(o.max_abs_u, std::fabs(uv));
        double dfg = 0.0, dfu = 0.0;
        if (act.gelu) {
            constexpr double c = 0.7978845608028654; const double t = std::tanh(c * (gv + 0.044715 * gv * gv * gv));
            const double gel = 0.5 * gv * (1.0 + t), dgel = 0.5 * (1.0 + t) + 0.5 * gv * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * gv * gv);
            o.y[i] = gel * uv; dfg = dgel * uv; dfu = gel;
        } else if (act.limit > 0.0f) {
            const double L = act.limit, gl = std::min(gv, L), ul = std::max(std::min(uv, L), -L), sig = 1.0 / (1.0 + std::exp(-gl));
            o.y[i] = gl * sig * ul; dfg = sig * (1.0 + gl * (1.0 - sig)) * ul; dfu = gl * sig;
        } else if (act.cg > 0.0f || act.cu > 0.0f) {
            const double tg = act.cg > 0.0f ? std::tanh(gv / act.cg) : 0.0, tu = act.cu > 0.0f ? std::tanh(uv / act.cu) : 0.0;
            const double gc = act.cg > 0.0f ? act.cg * tg : gv, uc = act.cu > 0.0f ? act.cu * tu : uv, sig = 1.0 / (1.0 + std::exp(-gv));
            const double dgc = act.cg > 0.0f ? (1.0 - tg * tg) : 1.0, duc = act.cu > 0.0f ? (1.0 - tu * tu) : 1.0;
            o.y[i] = gc * sig * uc; dfg = (dgc * sig + gc * sig * (1.0 - sig)) * uc; dfu = gc * sig * duc;
        } else {
            const double sig = 1.0 / (1.0 + std::exp(-gv));
            o.y[i] = gv * sig * uv; dfg = sig * (1.0 + gv * (1.0 - sig)) * uv; dfu = gv * sig;
        }
        o.bwd_den[i] = (std::fabs(dfg) * wn0[n] + std::fabs(dfu) * wn1[n]) * xn[m];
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
struct ErrStats { double sqnr_db = 0.0, row_l2 = 0.0, bwd = 0.0, row_bwd = 0.0, rms_rel = 0.0; bool finite = true; };
ErrStats eval_err(const std::vector<double>& ref, const std::vector<float>& est, int M, int N,
                  const std::vector<double>* bwd_den = nullptr) {
    ErrStats r; double sig = 0.0, err = 0.0;
    for (int m = 0; m < M; ++m) {
        double r2 = 0.0, e2 = 0.0, d2 = 0.0, max_e = 0.0;
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t) m * N + n;
            if (!std::isfinite(est[i])) r.finite = false;
            const double d = std::fabs(ref[i] - (double) est[i]);
            r2 += ref[i] * ref[i]; e2 += d * d; max_e = std::max(max_e, d); sig += ref[i] * ref[i]; err += d * d;
            if (bwd_den) { const double dn = (*bwd_den)[i]; d2 += dn * dn; r.bwd = std::max(r.bwd, d / std::max(dn, 1e-6)); }
        }
        r.rms_rel = std::max(r.rms_rel, max_e / std::max(std::sqrt(r2 / (double) std::max(1, N)), 1e-6));
        r.row_l2 = std::max(r.row_l2, std::sqrt(e2) / std::max(std::sqrt(r2), 1e-6));
        if (bwd_den) r.row_bwd = std::max(r.row_bwd, std::sqrt(e2) / std::max(std::sqrt(d2), 1e-6));
    }
    r.sqnr_db = err <= 0.0 ? 200.0 : 10.0 * std::log10(sig / err);
    return r;
}
void run_shape_case(int M, int N, int K, bool swiglu, bool small_m, std::mt19937& rng) {
    const int w_rows = swiglu ? 2 * N : N; const size_t w_b = (size_t) w_rows * (size_t) (K / 64) * 36u, blob_b = w_b + 16u;
    std::vector<uint8_t> hblob(blob_b, 0); fill_t40(hblob, 0, w_rows, K, rng, true);
    const float tail[4] = {1.37f, 0.61f, 2.11f, 999.0f}; std::memcpy(hblob.data() + w_b, tail, 16);
    std::uniform_real_distribution<float> ud(-0.02f, 0.02f); std::vector<float> hx((size_t) M * K), hy((size_t) M * N);
    for (float& v : hx) v = ud(rng);
    DevBuf<uint8_t> d_blob(blob_b), d_a4(ozaki_a4_bytes(M, K)); DevBuf<float> d_x(hx.size()), d_y(hy.size());
    DevBuf<int32_t> d_bounds(2), d_blk(2); const int32_t hb[2] = {0, M};
    d_blob.h2d(hblob.data(), blob_b); d_x.h2d(hx.data(), hx.size()); d_bounds.h2d(hb, 2);
    ozaki_plan_blocks(d_bounds.ptr, 1, d_blk.ptr, small_m, nullptr); ozaki_quantize_type40_f32(d_x.ptr, nullptr, M, K, K, d_a4.ptr, nullptr);
    OzakiMoeArgs a{}; a.base = d_blob.ptr; a.stride = blob_b; a.tail_off = w_b; a.bounds = d_bounds.ptr; a.blk_off = d_blk.ptr;
    a.n_experts = 1; a.hidden = K; a.ff = N; a.blocks = ozaki_max_blocks(M, 1, small_m); a.w_rows = w_rows; a.w_cols = K;
    a.a4 = d_a4.ptr; a.a4_rows = M; a.dst_f32 = d_y.ptr; a.ld_dst = N; a.swiglu = swiglu; a.small_m = small_m;
    ozaki_moe_type40(a, nullptr); d_y.d2h(hy.data(), hy.size());
    std::vector<double> xd(hx.begin(), hx.end()), x3; std::vector<uint8_t> ha4(ozaki_a4_bytes(M, K), 0);
    const OpRef ref = fp64_t40_op(xd, hblob.data(), M, N, K, swiglu, tail); const ErrStats es = eval_err(ref.y, hy, M, N, &ref.bwd_den);
    const size_t cs_b = oz::a4_codes_bytes(M, K) + oz::a4_scales_bytes(M, K), gs_o = oz::a4_gs_offset(M, K);
    d_a4.d2h(ha4.data(), cs_b); d_a4.d2h(ha4.data() + gs_o, (size_t) M * 12u, gs_o); dequant_a4_t40(ha4, M, K, x3);
    const OpRef ref3 = fp64_t40_op(x3, hblob.data(), M, N, K, swiglu, tail);
    const ErrStats eq = eval_err(x3, hx, M, K), e3 = eval_err(ref3.y, hy, M, N, &ref3.bwd_den);
    char lb[192]; std::snprintf(lb, sizeof(lb), "T40 M=%d N=%d K=%d sw=%d sm=%d SQNR=%.2fdB rowL2=%.2e bwd=%.2e qL2=%.2e e3L2=%.2e e3bwd=%.2e",
                                M, N, K, (int) swiglu, (int) small_m, es.sqnr_db, es.row_l2, es.bwd, eq.row_l2, e3.row_l2, e3.bwd);
    check(cudaGetLastError() == cudaSuccess && es.finite && es.sqnr_db > 58.0 && es.row_l2 < 1.8e-3 &&
          es.bwd < 5e-4 && eq.row_l2 < 1.0e-3 && e3.finite && e3.row_l2 < 2e-6 && e3.bwd < 1e-5, lb);
}
void test_invariance_permutation_and_crest(std::mt19937& rng) {
    const int M = 64, H = 2048, F = 512;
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
        if (m == 0) { const float c[8] = {1000.f, 917.f, 863.f, 789.f, 731.f, 677.f, 619.f, 571.f}; std::memcpy(&hx[0], c, sizeof(c)); }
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
    OzakiMoeArgs a40{}; a40.base = d_b40.ptr; a40.stride = b40_b; a40.tail_off = w_b; a40.bounds = d_b64.ptr; a40.blk_off = d_k64.ptr; a40.n_experts = 1;
    a40.hidden = H; a40.ff = F; a40.blocks = ozaki_max_blocks(M, 1, false); a40.w_rows = 2 * F; a40.w_cols = H; a40.a4 = d_a40.ptr; a40.a4_rows = M; a40.dst_f32 = d_y40.ptr; a40.ld_dst = F; a40.swiglu = true;
    ozaki_moe_type40(a40, nullptr);
    OzakiMoeArgs a47 = a40; a47.base = d_b47.ptr; a47.stride = b47.size(); a47.a4 = d_a47.ptr; a47.dst_f32 = d_y47.ptr; ozaki_moe_split(a47, nullptr);
    OzakiMoeArgs asm40 = a40; asm40.small_m = true; asm40.blk_off = d_ksm.ptr; asm40.blocks = ozaki_max_blocks(M, 1, true); asm40.dst_f32 = d_ysm.ptr; ozaki_moe_type40(asm40, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, 1, H, H, d_a40.ptr, nullptr); ozaki_plan_blocks(d_b1.ptr, 1, d_ksm.ptr, true, nullptr);
    OzakiMoeArgs am1 = asm40; am1.bounds = d_b1.ptr; am1.blocks = ozaki_max_blocks(1, 1, true); am1.a4_rows = 1; am1.dst_f32 = d_ym1.ptr; ozaki_moe_type40(am1, nullptr);
    std::vector<float> hy40((size_t) M * F), hy47((size_t) M * F), hysm((size_t) M * F), hym1(F), hys1(F);
    d_y40.d2h(hy40.data(), hy40.size()); d_y47.d2h(hy47.data(), hy47.size()); d_ysm.d2h(hysm.data(), hysm.size()); d_ym1.d2h(hym1.data(), F);
    check(std::all_of(hy40.begin(), hy40.end(), [](float v) { return std::isfinite(v); }) &&
          std::memcmp(hy40.data(), hy47.data(), hy40.size() * 4) == 0 &&
          std::memcmp(hy40.data(), hysm.data(), hy40.size() * 4) == 0 &&
          std::memcmp(hy40.data(), hym1.data(), (size_t) F * 4) == 0,
          "T40 finite +-100k/subnorm + T40==T47 perm + smallm==prefill + 0-ULP M=1 vs M=64");
    quantize_tokens(d_x.ptr, 1, H, H, d_s1.ptr, d_gs1.ptr, nullptr, false);
    Product ps1{}; ps1.blob[0] = d_b40.ptr; ps1.w_rows = 2 * F; ps1.w_cols = H; ps1.n = 1; ps1.a4 = d_s1.ptr; ps1.gs = d_gs1.ptr;
    ps1.bounds = d_b1.ptr; ps1.ids = d_ids1.ptr; ps1.tokens = 1; ps1.swiglu = true; ps1.tail_off = w_b; ps1.dst = d_ys1.ptr; ps1.ld_dst = F; ps1.max_rows = 1;
    run(ps1, nullptr); d_ys1.d2h(hys1.data(), F); for (float& v : hys1) v /= tail[2];
    DevBuf<uint8_t> d_s2(token_bytes(1, 2 * H)); DevBuf<int32_t> d_to2(2), d_bk2(2); DevBuf<float> d_ys2(F);
    plan_blocks(d_b1.ptr, 1, d_to2.ptr, d_bk2.ptr, nullptr); quantize_tokens(d_x.ptr, 1, H, H, d_s2.ptr, d_gs1.ptr, nullptr, true);
    Product ps2 = ps1; ps2.blob[0] = nullptr; ps2.base = d_b40.ptr; ps2.stride = b40_b; ps2.blk_off = d_bk2.ptr;
    ps2.blocks = max_blocks(1, 1); ps2.a4 = d_s2.ptr; ps2.dst = d_ys2.ptr; ps2.two = true; ps2.max_rows = 0;
    run(ps2, nullptr); std::vector<float> hys2(F); d_ys2.d2h(hys2.data(), F); for (float& v : hys2) v /= tail[2];
    const OpRef ref0 = fp64_t40_op(std::vector<double>(hx.begin(), hx.begin() + H), b40.data(), 1, F, H, true, tail);
    const ErrStats e_oz = eval_err(ref0.y, hym1, 1, F), e_s1 = eval_err(ref0.y, hys1, 1, F), e_s2 = eval_err(ref0.y, hys2, 1, F);
    std::printf("info 5000x crest SQNR: Ozaki-S3=%.2fdB vs S=2=%.2fdB (+%.2fdB) vs S=1=%.2fdB (+%.2fdB)\n",
                e_oz.sqnr_db, e_s2.sqnr_db, e_oz.sqnr_db - e_s2.sqnr_db, e_s1.sqnr_db, e_oz.sqnr_db - e_s1.sqnr_db);
    check(e_oz.sqnr_db >= e_s1.sqnr_db + 20.0 && e_oz.sqnr_db >= e_s2.sqnr_db + 20.0, "T40 Ozaki-S3 >= +20 dB SQNR win over S=2 & S=1 on 5000x crest");
}
void test_chained_2stage_moe(std::mt19937& rng) {
    const int H = 512, F = 640, r0 = 5, nr = 13, tot = 24;
    const size_t dn_off = (size_t) (2 * F) * (size_t) (H / 64) * 36u, tl_off = dn_off + (size_t) H * (size_t) (F / 64) * 36u, blob_b = tl_off + 16u;
    std::vector<uint8_t> b0(blob_b, 0), b1(blob_b, 0);
    fill_t40(b0, 0, 2 * F, H, rng, true); fill_t40(b0, dn_off, H, F, rng, true); fill_t40(b1, 0, 2 * F, H, rng, true); fill_t40(b1, dn_off, H, F, rng, true);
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
    dn.a4 = d_a4h.ptr; dn.a4_rows = tot; dn.dst_f32 = d_y.ptr; dn.dst_bf16 = d_ybf.ptr; dn.ld_dst = H; ozaki_moe_type40(dn, nullptr);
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
        const OpRef hr = fp64_t40_op(xe, eb.data(), m, F, H, true, tl), y2 = fp64_t40_op(h_act, eb.data() + dn_off, m, H, F, false, tl);
        const OpRef ye = fp64_t40_op(hr.y, eb.data() + dn_off, m, H, F, false, tl);
        for (int i = 0; i < m; ++i) for (int c = 0; c < H; ++c) {
            const size_t oi = (size_t) (a - r0 + i) * H + c;
            ref_st2[oi] = y2.y[(size_t) i * H + c]; ref_e2e[oi] = ye.y[(size_t) i * H + c];
            if (to_bf16(est[oi]) != hybf[oi]) bf_ok = false;
        }
    }
    const ErrStats e2 = eval_err(ref_st2, est, nr, H), ee = eval_err(ref_e2e, est, nr, H);
    std::printf("info chained MoE r0=%d nr=%d stage2=%.2fdB e2e=%.2fdB\n", r0, nr, e2.sqnr_db, ee.sqnr_db);
    check(cudaGetLastError() == cudaSuccess && e2.finite && e2.sqnr_db > 58.0 && ee.sqnr_db > 52.0 && bf_ok, "Chained 2-stage MoE");
}
void run_t40_1e(const std::vector<uint8_t>& hblob, size_t w_off, int M, int N, int K, bool sw, bool sm,
                ActCfg act, const std::vector<float>& hx, std::vector<float>& hy, std::vector<float>* hy2 = nullptr) {
    DevBuf<uint8_t> db(hblob.size()), da(ozaki_a4_bytes(M, K)); DevBuf<float> dx(hx.size()), dy((size_t) M * N), dy2(hy2 ? (size_t) M * N : 0);
    DevBuf<int32_t> dbnd(2), dk(2), dk2(hy2 ? 2 : 0); const int32_t hb[2] = {0, M};
    db.h2d(hblob.data(), hblob.size()); dx.h2d(hx.data(), hx.size()); dbnd.h2d(hb, 2);
    ozaki_plan_blocks(dbnd.ptr, 1, dk.ptr, sm, nullptr); ozaki_quantize_type40_f32(dx.ptr, nullptr, M, K, K, da.ptr, nullptr);
    OzakiMoeArgs a{}; a.base = db.ptr; a.stride = hblob.size(); a.w_off = w_off; a.bounds = dbnd.ptr; a.blk_off = dk.ptr; a.n_experts = 1;
    a.hidden = K; a.ff = N; a.blocks = ozaki_max_blocks(M, 1, sm); a.w_rows = sw ? 2 * N : N; a.w_cols = K; a.a4 = da.ptr; a.a4_rows = M;
    a.dst_f32 = dy.ptr; a.ld_dst = N; a.swiglu = sw; a.small_m = sm; a.gelu = act.gelu; a.swiglu_limit = act.limit; a.gate_softcap = act.cg; a.up_softcap = act.cu;
    ozaki_moe_type40(a, nullptr); hy.resize((size_t) M * N); dy.d2h(hy.data(), hy.size());
    if (hy2) { ozaki_plan_blocks(dbnd.ptr, 1, dk2.ptr, !sm, nullptr); a.small_m = !sm; a.blk_off = dk2.ptr; a.blocks = ozaki_max_blocks(M, 1, !sm);
        a.dst_f32 = dy2.ptr; ozaki_moe_type40(a, nullptr); hy2->resize((size_t) M * N); dy2.d2h(hy2->data(), hy2->size()); }
}
void run_unaligned_case(int M, int N, int K, bool sw, bool sm, size_t al, ActCfg act, float amp, bool edge_sc,
                        std::mt19937& rng, bool* all_ok = nullptr) {
    const int wr = sw ? 2 * N : N; const size_t wo = 16u + al, bb = wo + (size_t) wr * (size_t) (K / 64) * 36u;
    std::vector<uint8_t> hb(bb, 0); const float tl[4] = {1.37f, 0.61f, 2.11f, 999.0f}; std::memcpy(hb.data(), tl, 16); fill_t40(hb, wo, wr, K, rng, edge_sc);
    std::uniform_real_distribution<float> ud(-amp, amp); std::vector<float> hx((size_t) M * K), hy, hy2; for (float& v : hx) v = ud(rng);
    run_t40_1e(hb, wo, M, N, K, sw, sm, act, hx, hy, &hy2);
    const bool eq = std::memcmp(hy.data(), hy2.data(), hy.size() * 4) == 0;
    const OpRef ref = fp64_t40_op(std::vector<double>(hx.begin(), hx.end()), hb.data() + wo, M, N, K, sw, tl, act);
    const ErrStats es = eval_err(ref.y, hy, M, N, &ref.bwd_den);
    const bool ok = cudaGetLastError() == cudaSuccess && es.finite && es.sqnr_db > 55.0 && es.row_bwd < 5e-4 && eq &&
                    (!(amp > 0.2f && sw) || (ref.max_abs_g >= 55.0 && ref.max_abs_u >= 55.0));
    if (all_ok) { if (!ok) *all_ok = false; }
    if (!all_ok || !ok) { char lb[192]; std::snprintf(lb, sizeof(lb), "T40U M=%d N=%d K=%d sw=%d al=%zu SQNR=%.2fdB rbwd=%.2e eq=%d maxG=%.1f",
        M, N, K, (int) sw, al, es.sqnr_db, es.row_bwd, (int) eq, ref.max_abs_g); check(ok, lb); }
}
void test_unaligned_and_tp2(std::mt19937& rng) {
    constexpr int kKs[6] = {64, 128, 192, 320, 640, 704}, kNs[4] = {129, 257, 1025, 2048};
    bool gok = true;
    for (int ki = 0; ki < 6; ++ki) for (int ni = 0; ni < 4; ++ni)
        run_unaligned_case((ni & 1) ? 45 : 7, kNs[ni], kKs[ki], ((ki + ni) & 1) != 0, ((ki ^ ni) & 1) == 0,
                           (size_t) (((ki * 3 + ni) & 3) * 4), {}, 0.02f, true, rng, &gok);
    for (size_t al : {size_t{0}, size_t{4}, size_t{8}, size_t{12}}) {
        run_unaligned_case(45, 129, 704, false, false, al, {}, 0.02f, true, rng, &gok);
        run_unaligned_case(7, 257, 320, true, true, al, {}, 0.02f, true, rng, &gok);
        run_unaligned_case(45, 129, 128, false, false, al, {}, 0.02f, true, rng, &gok);
    }
    check(gok, "T40U 0-slack redzone 6x4 KxN grid + align_off={0,4,8,12} (SQNR>55dB, rbwd<5e-4, smallm==prefill)");
    run_unaligned_case(45, 704, 320, true, false, 4, {true, 0.0f, 0.0f, 0.0f}, 0.02f, false, rng);
    run_unaligned_case(45, 257, 320, true, false, 8, {false, 7.0f, 0.0f, 0.0f}, 0.42f, false, rng);
    run_unaligned_case(45, 257, 320, true, false, 12, {false, 0.0f, 30.0f, 30.0f}, 0.42f, false, rng);
    std::uniform_real_distribution<float> ud(-0.02f, 0.02f);
    // 0-ULP row-count invariance on unaligned K=704 + sparse 16-expert blk_off[].
    constexpr int E = 16, N = 129, K = 704, kCnt[E] = {0, 5, 0, 1, 45, 0, 0, 3, 12, 0, 41, 0, 2, 0, 7, 0};
    int32_t hb[E + 1] = {0}; for (int e = 0; e < E; ++e) hb[e + 1] = hb[e] + kCnt[e];
    const int tot = hb[E]; const size_t wo = 20u, bb = wo + (size_t) N * (size_t) (K / 64) * 36u;
    std::vector<std::vector<uint8_t>> hbs(E, std::vector<uint8_t>(bb, 0));
    std::vector<DevBuf<uint8_t>> dbs; dbs.reserve(E); OzakiBlobTable bt; bt.n = E; const float tl[4] = {1.1f, 0.9f, 1.3f, 0.0f};
    for (int e = 0; e < E; ++e) { std::memcpy(hbs[e].data(), tl, 16); fill_t40(hbs[e], wo, N, K, rng, true);
        dbs.emplace_back(bb); dbs.back().h2d(hbs[e].data(), bb); bt.blob[e] = dbs.back().ptr; }
    std::vector<float> hx((size_t) tot * K), hy45, hy1; for (float& v : hx) v = ud(rng);
    run_t40_1e(hbs[0], wo, 45, N, K, false, false, {}, std::vector<float>(hx.begin(), hx.begin() + 45 * K), hy45);
    run_t40_1e(hbs[0], wo, 1, N, K, false, true, {}, std::vector<float>(hx.begin(), hx.begin() + K), hy1);
    check(std::memcmp(hy45.data(), hy1.data(), (size_t) N * 4) == 0, "T40U 0-ULP row-count invariance (K=704 M=1 vs M=45)");
    DevBuf<unsigned long long> d_blobs(E); DevBuf<int32_t> d_b(E + 1), d_kp(E + 1), d_ks(E + 1);
    DevBuf<uint8_t> d_a4(ozaki_a4_bytes(tot, K)); DevBuf<float> d_x(hx.size()), d_yp((size_t) tot * N), d_ys((size_t) tot * N);
    d_b.h2d(hb, E + 1); d_x.h2d(hx.data(), hx.size()); ozaki_write_blobs(bt, d_blobs.ptr, nullptr);
    ozaki_plan_blocks(d_b.ptr, E, d_kp.ptr, false, nullptr); ozaki_plan_blocks(d_b.ptr, E, d_ks.ptr, true, nullptr);
    ozaki_quantize_type40_f32(d_x.ptr, nullptr, tot, K, K, d_a4.ptr, nullptr);
    OzakiMoeArgs sp{}; sp.blobs = d_blobs.ptr; sp.w_off = wo; sp.bounds = d_b.ptr; sp.blk_off = d_kp.ptr; sp.n_experts = E;
    sp.hidden = K; sp.ff = N; sp.blocks = ozaki_max_blocks(tot, E, false); sp.w_rows = N; sp.w_cols = K; sp.a4 = d_a4.ptr;
    sp.a4_rows = tot; sp.dst_f32 = d_yp.ptr; sp.ld_dst = N; ozaki_moe_type40(sp, nullptr);
    sp.small_m = true; sp.blk_off = d_ks.ptr; sp.blocks = ozaki_max_blocks(tot, E, true); sp.dst_f32 = d_ys.ptr; ozaki_moe_type40(sp, nullptr);
    std::vector<float> hyp((size_t) tot * N), hys((size_t) tot * N); d_yp.d2h(hyp.data(), hyp.size()); d_ys.d2h(hys.data(), hys.size());
    std::vector<double> rsp((size_t) tot * N), dsp((size_t) tot * N);
    for (int e = 0; e < E; ++e) if (kCnt[e] > 0) {
        const OpRef r = fp64_t40_op(std::vector<double>(hx.begin() + (size_t) hb[e] * K, hx.begin() + (size_t) hb[e + 1] * K), hbs[e].data() + wo, kCnt[e], N, K, false, tl);
        std::copy(r.y.begin(), r.y.end(), rsp.begin() + (size_t) hb[e] * N); std::copy(r.bwd_den.begin(), r.bwd_den.end(), dsp.begin() + (size_t) hb[e] * N);
    }
    const ErrStats esp = eval_err(rsp, hyp, tot, N, &dsp);
    check(cudaGetLastError() == cudaSuccess && esp.finite && esp.sqnr_db > 55.0 && esp.bwd < 5e-4 &&
          std::memcmp(hyp.data(), hys.data(), hyp.size() * 4) == 0, "T40U sparse 16-expert blk_off[] + smallm==prefill");
    // y_blocks = 65,536 (>65535 chunking) + FLT_MAX inputs + 1-GPU 2-shard TP=2 500x skew (W4-M-10).
    const int Ky = 64, My = 5; const size_t wyo = 28u, byb = wyo + (size_t) N * 36u;
    std::vector<uint8_t> hby(byb, 0); std::memcpy(hby.data(), tl, 16); fill_t40(hby, wyo, N, Ky, rng, true);
    std::vector<float> hxy((size_t) My * Ky), hyy((size_t) My * N, std::numeric_limits<float>::quiet_NaN()); for (float& v : hxy) v = ud(rng);
    DevBuf<uint8_t> d_by(byb), d_a4y(ozaki_a4_bytes(My, Ky)); DevBuf<unsigned long long> d_bl2(2);
    DevBuf<float> d_xy(hxy.size()), d_yy(hyy.size()); DevBuf<int32_t> d_bndy(3), d_blky(3);
    const int32_t bndy[3] = {0, 0, My}, blky[3] = {0, 65535, 65536};
    d_by.h2d(hby.data(), byb); d_xy.h2d(hxy.data(), hxy.size()); d_yy.h2d(hyy.data(), hyy.size()); d_bndy.h2d(bndy, 3); d_blky.h2d(blky, 3);
    OzakiBlobTable bt2; bt2.n = 2; bt2.blob[0] = bt2.blob[1] = d_by.ptr; ozaki_write_blobs(bt2, d_bl2.ptr, nullptr);
    ozaki_quantize_type40_f32(d_xy.ptr, nullptr, My, Ky, Ky, d_a4y.ptr, nullptr);
    OzakiMoeArgs ay{}; ay.blobs = d_bl2.ptr; ay.w_off = wyo; ay.bounds = d_bndy.ptr; ay.blk_off = d_blky.ptr; ay.n_experts = 2; ay.hidden = Ky;
    ay.ff = N; ay.blocks = 65536; ay.w_rows = N; ay.w_cols = Ky; ay.a4 = d_a4y.ptr; ay.a4_rows = My; ay.dst_f32 = d_yy.ptr; ay.ld_dst = N; ay.small_m = true;
    ozaki_moe_type40(ay, nullptr); d_yy.d2h(hyy.data(), hyy.size());
    const OpRef ry = fp64_t40_op(std::vector<double>(hxy.begin(), hxy.end()), hby.data() + wyo, My, N, Ky, false, tl);
    const ErrStats ey = eval_err(ry.y, hyy, My, N, &ry.bwd_den);
    check(cudaGetLastError() == cudaSuccess && ey.finite && ey.sqnr_db > 55.0 && ey.bwd < 5e-4, "T40U y_blocks=65536 (>65535 chunking)");
    const int Kf = 320, Mf = 4; std::vector<uint8_t> hbf(20u + (size_t) (2 * N) * (size_t) (Kf / 64) * 36u, 0);
    const float tf[4] = {1e-3f, 1e-3f, 1e-3f, 0.0f}; std::memcpy(hbf.data(), tf, 16); fill_t40(hbf, 20u, 2 * N, Kf, rng, true);
    std::vector<float> hxf((size_t) Mf * Kf, 0.0f), hyf, hyf2;
    hxf[0] = std::numeric_limits<float>::max(); hxf[Kf] = -std::numeric_limits<float>::max(); hxf[2 * Kf] = 1e-38f;
    run_t40_1e(hbf, 20u, Mf, N, Kf, false, true, {}, hxf, hyf); run_t40_1e(hbf, 20u, Mf, N, Kf, true, true, {false, 0.0f, 30.0f, 30.0f}, hxf, hyf2);
    check(cudaGetLastError() == cudaSuccess && std::all_of(hyf.begin(), hyf.end(), [](float v) { return std::isfinite(v); }) &&
          std::all_of(hyf2.begin(), hyf2.end(), [](float v) { return std::isfinite(v); }), "T40U FLT_MAX / -FLT_MAX / 1e-38 -> 0 NaN/Inf");
    const int Mt = 13, Nt = 256, Kh = 320; const size_t wtb = (size_t) Nt * (size_t) (Kh / 64) * 36u;
    std::vector<uint8_t> tb0(20u + wtb, 0), tb1(28u + wtb, 0); const float tt0[4] = {1.0f, 1.0f, 0.002f, 0.0f}, tt1[4] = {1.0f, 1.0f, 1.0f, 0.0f};
    std::memcpy(tb0.data(), tt0, 16); std::memcpy(tb1.data(), tt1, 16); fill_t40(tb0, 20u, Nt, Kh, rng, true); fill_t40(tb1, 28u, Nt, Kh, rng, true);
    std::vector<float> tx0((size_t) Mt * Kh), tx1((size_t) Mt * Kh), ty0, ty1, tys((size_t) Mt * Nt);
    for (size_t i = 0; i < tx0.size(); ++i) { tx0[i] = ud(rng) * 500.0f; tx1[i] = ud(rng); }
    run_t40_1e(tb0, 20u, Mt, Nt, Kh, false, false, {}, tx0, ty0); run_t40_1e(tb1, 28u, Mt, Nt, Kh, false, false, {}, tx1, ty1);
    for (size_t i = 0; i < tys.size(); ++i) tys[i] = ty0[i] + ty1[i];
    const OpRef r0 = fp64_t40_op(std::vector<double>(tx0.begin(), tx0.end()), tb0.data() + 20u, Mt, Nt, Kh, false, tt0);
    const OpRef r1 = fp64_t40_op(std::vector<double>(tx1.begin(), tx1.end()), tb1.data() + 28u, Mt, Nt, Kh, false, tt1);
    std::vector<double> rsum(r0.y.size()), dsum(r0.bwd_den.size());
    for (size_t i = 0; i < rsum.size(); ++i) { rsum[i] = r0.y[i] + r1.y[i]; dsum[i] = r0.bwd_den[i] + r1.bwd_den[i]; }
    const ErrStats etp = eval_err(rsum, tys, Mt, Nt, &dsum);
    char lb[140]; std::snprintf(lb, sizeof(lb), "W4-M-10 TP=2 2x(K=320) 500x skew vs K=640 SQNR=%.2fdB bwd=%.2e", etp.sqnr_db, etp.bwd);
    check(cudaGetLastError() == cudaSuccess && etp.finite && etp.sqnr_db > 55.0 && etp.bwd < 5e-4, lb);
}
void test_p1_host_scratch_checks() {
    auto al256 = [](size_t n) { return (n + 255u) & ~(size_t) 255u; };
    bool g_ok = true, h_ok = true, i_ok = true, cf13 = false;
    for (int64_t E : {int64_t{2816}, int64_t{3840}}) {
        const int64_t C = 2048, Fe = 704, NE = 128, P = C * 8, Fk = (Fe + 127) / 128 * 128;
        const size_t xs = token_bytes(C, 2 * E), xo = ozaki_a4_bytes(C, E), hs = a4_bytes(P, 2 * Fk, (int) NE), ho = ozaki_a4_bytes(P, Fe);
        if (std::max(xs, xo) <= xs || std::max(hs, ho) < ho) g_ok = false;
    }
    for (int64_t L : {int64_t{1536}, int64_t{2048}, int64_t{2304}, int64_t{2816}})
        for (int64_t F : {int64_t{512}, int64_t{1152}, int64_t{1536}}) for (int NE : {64, 256, 512})
            for (int64_t R : {int64_t{64}, int64_t{256}, int64_t{2048}, int64_t{8192}, int64_t{32768}}) {
                const int64_t np = R * 8, lr = std::min<int64_t>(4096, np);
                int64_t gn = std::max<int64_t>({2 * R * F, 2 * lr * F}), hn = std::max<int64_t>({R * F, lr * F});
                const size_t pr = (size_t) np * (size_t) L * 4u, ob = al256((size_t) np * std::max<size_t>((size_t) F * 2u, (size_t) L * 4u));
                const size_t hb = std::max(al256(a4_bytes(np, 2 * F, NE)), al256(ozaki_a4_bytes(np, F)));
                const size_t xb = std::max(al256(2 * token_bytes(R, L)), al256(ozaki_a4_bytes(R, L)));
                gn = std::max<int64_t>(gn, (int64_t) ((hb + 3u) / 4u));
                hn = std::max<int64_t>(hn, (int64_t) ((xb + 3u) / 4u));
                if (!(al256(ozaki_a4_bytes(R, L)) <= (size_t) hn * 4u && ob <= pr && al256(ozaki_a4_bytes(np, F)) <= (size_t) gn * 4u)) h_ok = false;
            }
    for (int nu : {4, 8}) for (int NE : {256, 1024}) for (int64_t R : {int64_t{4096}, int64_t{8192}}) {
        const int64_t E = 2304, F = 1152, P = R * nu;
        const size_t ha = al256(std::max(a4_bytes(P, 2 * F, NE), ozaki_a4_bytes(P, F))), xa = std::max(token_bytes(R, 2 * E), ozaki_a4_bytes(R, E));
        const size_t q8 = basalt::prefill::mmq::q8_bytes(P, E), xq = std::max(q8, ha + xa);
        const size_t nrm = al256((size_t) (4 * R * E * 4)) + al256((size_t) (3 * R * E * 4)) + al256((size_t) (R * 256 * 4));
        if (nu == 4 && ha + xa > q8) cf13 = true;
        if (!(ha + xa <= xq && xq <= nrm)) i_ok = false;
    }
    check(g_ok && h_ok && i_ok && cf13, "W7-TG-11 P1 host scratch checks (gemma4 F=704, hy4flash R<=32768, inkling2 CF-13)");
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
    for (bool tp : {false, true}) for (bool hc : {false, true}) { g.hc_bf16 = hc;
        for (int64_t ff : {int64_t{256}, int64_t{320}, int64_t{640}}) { g.n_ff = ff;
            for (int64_t T : {int64_t{1}, int64_t{64}, int64_t{256}, int64_t{512}, int64_t{1023}, int64_t{1024}, int64_t{2048}, int64_t{8192}})
                for (bool src : {false, true}) { if (!src && ff == 256) continue; uint64_t u = 0, c = 0; if (!Prefill::layout_fits(g, ss, T, src, &u, &c, tp)) ok = false; }
        }
    }
    ss.qsa_states = nullptr; check(ok, "W7-TG-11 qwen4exp Prefill::layout_fits() (tp x hc_bf16 x T={1..8192} x FF={256,320,640})");
}
#endif
}  // namespace
int main() {
    int n_dev = 0; if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    std::mt19937 rng(202604);
    run_shape_case(1, 512, 512, false, true, rng); run_shape_case(5, 640, 640, true, true, rng);
    run_shape_case(13, 640, 1024, true, false, rng); run_shape_case(64, 2048, 640, false, false, rng);
    run_shape_case(128, 512, 2048, true, false, rng); run_shape_case(5, 2560, 512, true, false, rng);
    test_invariance_permutation_and_crest(rng); test_chained_2stage_moe(rng);
    test_unaligned_and_tp2(rng); test_p1_host_scratch_checks();
#ifdef BASALT_HAS_QWEN4EXP
    test_qwen4exp_layout_containment();
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all passed"); return g_fail ? 1 : 0;
}
