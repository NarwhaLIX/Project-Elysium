// tests/kernels/nvfp4_planes_ozaki_parity.cu - Exact-redzone GPU FP64 parity for dense NVFP4_PLANES (Type-45)
// Ozaki-S3 GEMM: smallm/prefill128/prefill256, K%128==64 half-K tail, high-bit E4M3FN/UE4M3 scale stress,
// device-resident w_ws2_dev, 0-ULP fused add_bf16, 0-ULP row-count invariance, and 5000x crest vs S=1 fp4_dense.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "prefill/moe_fp4_ozaki_quant.cuh"
#include "redzone.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace np = basalt::kernels::nvfp4p;
namespace fd = basalt::prefill::fp4_dense;
using namespace basalt::prefill::fp4;

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    explicit DevBuf(size_t n = 0) : ptr(n ? static_cast<T*>(redzone::exact_alloc(n * sizeof(T))) : nullptr) {}
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void h2d(const T* s, size_t n) { cudaMemcpy(ptr, s, n * sizeof(T), cudaMemcpyHostToDevice); }
    void d2h(T* d, size_t n, size_t off = 0) const { cudaMemcpy(d, ptr + off, n * sizeof(T), cudaMemcpyDeviceToHost); }
};

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
double e2m1(uint8_t nib) { return (nib & 8u) ? -(double) kE2M1[nib & 7u] : (double) kE2M1[nib & 7u]; }
double e4m3fn(uint8_t sc) {
    const uint8_t u = sc & 0x7Fu;
    if (u == 0x7Fu) return 0.0;
    const int e = (u >> 3) & 15, m = u & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m / 8.0, e - 7);
    return (sc & 0x80u) ? -v : v;
}
uint16_t to_bf16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float bf16_f32(uint16_t b) {
    float f = 0.0f; const uint32_t u = (uint32_t) b << 16; std::memcpy(&f, &u, 4); return f;
}

void fill_planes(std::vector<uint8_t>& buf, int N, int K, std::mt19937& rng, bool high_bit_sc) {
    constexpr uint8_t kEdge[8] = {0x00, 0x01, 0x07, 0x7E, 0x7F, 0x80, 0xFE, 0xFF};
    buf.assign(np::bytes(N, K), 0);
    std::uniform_int_distribution<int> bd(0, 255);
    const size_t sc_off = np::scale_offset(N, K);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 2; ++b) buf[(size_t) r * (size_t) (K / 2) + (size_t) b] = (uint8_t) bd(rng);
        for (int g = 0; g < K / 16; ++g) {
            const size_t idx = (size_t) r * (size_t) (K / 16) + (size_t) g;
            uint8_t sc = (uint8_t) (0x20 + (idx % 0x28));
            if (high_bit_sc) sc = (idx % 13u == 0u) ? kEdge[(idx / 13u) & 7u] : ((idx & 3u) == 1u ? (uint8_t) (sc | 0x80u) : sc);
            buf[sc_off + (size_t) np::scale_index(r, g, K)] = sc;
        }
    }
}

void fp64_planes_rows(const std::vector<double>& x, const uint8_t* wbuf, const std::vector<int>& rows_m,
                      int N, int K, double ws2, std::vector<double>& y) {
    y.assign(rows_m.size() * (size_t) N, 0.0);
    const uint8_t* sc_base = wbuf + np::scale_offset(N, K);
    std::vector<double> wr((size_t) K);
    for (int n = 0; n < N; ++n) {
        const uint8_t* cr = wbuf + (size_t) n * (size_t) (K / 2);
        for (int g = 0; g < K / 16; ++g) {
            const double sc = e4m3fn(sc_base[np::scale_index(n, g, K)]) * ws2;
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = cr[(size_t) g * 8 + (size_t) j];
                wr[(size_t) g * 16 + 2 * j] = e2m1(by & 0xFu) * sc;
                wr[(size_t) g * 16 + 2 * j + 1] = e2m1(by >> 4) * sc;
            }
        }
        for (size_t mi = 0; mi < rows_m.size(); ++mi) {
            double acc = 0.0;
            const double* xr = x.data() + (size_t) rows_m[mi] * (size_t) K;
            for (int k = 0; k < K; ++k) acc += xr[k] * wr[(size_t) k];
            y[mi * (size_t) N + (size_t) n] = acc;
        }
    }
}

void dequant_a4_adj(const std::vector<uint8_t>& a4, int M, int K, std::vector<double>& x3) {
    x3.assign((size_t) M * (size_t) K, 0.0);
    const size_t sc_off = oz::a4_codes_bytes(M, K);
    const float* gs = reinterpret_cast<const float*>(a4.data() + oz::a4_gs_offset(M, K));
    for (int m = 0; m < M; ++m) for (int sl = 0; sl < 3; ++sl) {
        const double g = (double) gs[m * 3 + sl];
        const uint8_t* cr = a4.data() + (size_t) (m * 3 + sl) * (size_t) (K / 2);
        const uint8_t* sr = a4.data() + sc_off + (size_t) (m * 3 + sl) * (size_t) (K / 16);
        for (int sb = 0; sb < K / 16; ++sb) {
            const double eff = e4m3fn(sr[sb] & 0x7Fu) * g;
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = cr[(size_t) sb * 8 + (size_t) j];
                x3[(size_t) m * K + sb * 16 + 2 * j] += e2m1(by & 0xFu) * eff;
                x3[(size_t) m * K + sb * 16 + 2 * j + 1] += e2m1(by >> 4) * eff;
            }
        }
    }
}

struct ErrStats { double sqnr_db = 0.0, row_l2 = 0.0; bool finite = true; };
ErrStats eval_err(const std::vector<double>& ref, const std::vector<float>& est, int M, int N) {
    ErrStats r; double sig = 0.0, err = 0.0;
    for (int m = 0; m < M; ++m) {
        double r2 = 0.0, e2 = 0.0;
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t) m * N + n;
            if (!std::isfinite(est[i])) r.finite = false;
            const double d = std::fabs(ref[i] - (double) est[i]);
            r2 += ref[i] * ref[i]; e2 += d * d; sig += ref[i] * ref[i]; err += d * d;
        }
        r.row_l2 = std::max(r.row_l2, std::sqrt(e2) / std::max(std::sqrt(r2), 1e-6));
    }
    r.sqnr_db = err <= 0.0 ? 200.0 : 10.0 * std::log10(sig / err);
    return r;
}

void run_shape_case(int M, int N, int K, float ws2, bool high_bit_sc, std::mt19937& rng) {
    std::vector<uint8_t> hw;
    fill_planes(hw, N, K, rng, high_bit_sc);
    std::uniform_real_distribution<float> ud(-0.02f, 0.02f);
    std::vector<float> hx((size_t) M * K), hy((size_t) M * N);
    for (float& v : hx) v = ud(rng);
    DevBuf<uint8_t> d_w(hw.size()), d_a4(ozaki_a4_bytes(M, K));
    DevBuf<float> d_ws2(1), d_x(hx.size()), d_y(hy.size());
    d_w.h2d(hw.data(), hw.size());
    d_ws2.h2d(&ws2, 1);
    d_x.h2d(hx.data(), hx.size());
    ozaki_quantize_f32(d_x.ptr, nullptr, M, K, K, d_a4.ptr, nullptr);
    ozaki_dense_planes_gemm(d_w.ptr, d_ws2.ptr, d_a4.ptr, M, N, K, d_y.ptr, nullptr, N, nullptr, false);
    d_y.d2h(hy.data(), hy.size());

    std::vector<int> all_rows(M);
    for (int m = 0; m < M; ++m) all_rows[m] = m;
    std::vector<double> xd(hx.begin(), hx.end()), ref, x3, ref3;
    fp64_planes_rows(xd, hw.data(), all_rows, N, K, (double) ws2, ref);
    const ErrStats es = eval_err(ref, hy, M, N);

    std::vector<uint8_t> ha4(ozaki_a4_bytes(M, K), 0);
    const size_t cs_b = oz::a4_codes_bytes(M, K) + oz::a4_scales_bytes(M, K), gs_o = oz::a4_gs_offset(M, K);
    d_a4.d2h(ha4.data(), cs_b);
    d_a4.d2h(ha4.data() + gs_o, (size_t) M * 12u, gs_o);
    dequant_a4_adj(ha4, M, K, x3);
    fp64_planes_rows(x3, hw.data(), all_rows, N, K, (double) ws2, ref3);
    const ErrStats e3 = eval_err(ref3, hy, M, N);

    // Fused add_bf16=true must match to_bf16(bf16_f32(init) + hy) bit-for-bit (0-ULP).
    std::vector<uint16_t> h_init((size_t) M * N), h_got((size_t) M * N), h_ref((size_t) M * N);
    for (size_t i = 0; i < h_init.size(); ++i) {
        h_init[i] = to_bf16(ud(rng) * 25.0f);
        h_ref[i] = to_bf16(bf16_f32(h_init[i]) + hy[i]);
    }
    DevBuf<uint16_t> d_bf(h_init.size());
    d_bf.h2d(h_init.data(), h_init.size());
    ozaki_dense_planes_gemm(d_w.ptr, d_ws2.ptr, d_a4.ptr, M, N, K, nullptr, d_bf.ptr, N, nullptr, true);
    d_bf.d2h(h_got.data(), h_got.size());
    const bool add_exact = std::memcmp(h_got.data(), h_ref.data(), h_got.size() * 2) == 0;

    char label[220];
    std::snprintf(label, sizeof(label), "T45 M=%d N=%d K=%d ws2=%.2f hb=%d SQNR=%.2fdB rowL2=%.2e e3L2=%.2e add0ULP=%d",
                  M, N, K, ws2, (int) high_bit_sc, es.sqnr_db, es.row_l2, e3.row_l2, (int) add_exact);
    check(cudaGetLastError() == cudaSuccess && es.finite && es.sqnr_db > 58.0 && es.row_l2 < 1.8e-3 &&
          e3.finite && e3.row_l2 < 2e-6 && add_exact, label);
}

void test_invariance_tiles_and_crest(std::mt19937& rng) {
    // 1. 0-ULP invariance across all 3 kernel paths: smallm(128), prefill(128), prefill(256) + half-K tail K=192
    //    + odd-128 N % 256 == 128 under ROWS_N=256 (N=3968 -> n256=15, M=480 -> yb=12 >= ceil(170/15)=12).
    const int N256 = 3968, K192 = 192, M_big = 480, M_mid = 40;
    std::vector<uint8_t> hw;
    fill_planes(hw, N256, K192, rng, true);
    const float ws2 = 0.39f;
    std::uniform_real_distribution<float> ud(-0.2f, 0.2f);
    std::vector<float> hx((size_t) M_big * K192);
    for (float& v : hx) v = ud(rng);
    // Extreme dynamic-range & subnormal rows inside the big batch.
    hx[0 * K192 + 5] = 1000.0f; hx[0 * K192 + 6] = 433.0f;
    hx[1 * K192 + 0] = 100000.0f; hx[1 * K192 + 1] = -100000.0f;
    std::fill_n(hx.data() + 2u * K192, K192, 1e-36f);
    std::fill_n(hx.data() + 3u * K192, K192, 1e-40f);

    DevBuf<uint8_t> d_w(hw.size()), d_a_big(ozaki_a4_bytes(M_big, K192)), d_a_mid(ozaki_a4_bytes(M_mid, K192)), d_a_1(ozaki_a4_bytes(1, K192));
    DevBuf<float> d_ws2(1), d_x(hx.size()), d_y_big((size_t) M_big * N256), d_y_mid((size_t) M_mid * N256), d_y_1(N256);
    d_w.h2d(hw.data(), hw.size()); d_ws2.h2d(&ws2, 1); d_x.h2d(hx.data(), hx.size());
    ozaki_quantize_f32(d_x.ptr, nullptr, M_big, K192, K192, d_a_big.ptr, nullptr);
    ozaki_quantize_f32(d_x.ptr, nullptr, M_mid, K192, K192, d_a_mid.ptr, nullptr);
    ozaki_quantize_f32(d_x.ptr, nullptr, 1, K192, K192, d_a_1.ptr, nullptr);
    ozaki_dense_planes_gemm(d_w.ptr, d_ws2.ptr, d_a_big.ptr, M_big, N256, K192, d_y_big.ptr, nullptr, N256, nullptr, false);
    ozaki_dense_planes_gemm(d_w.ptr, d_ws2.ptr, d_a_mid.ptr, M_mid, N256, K192, d_y_mid.ptr, nullptr, N256, nullptr, false);
    ozaki_dense_planes_gemm(d_w.ptr, d_ws2.ptr, d_a_1.ptr, 1, N256, K192, d_y_1.ptr, nullptr, N256, nullptr, false);
    std::vector<float> hy_big((size_t) M_big * N256), hy_mid((size_t) M_mid * N256), hy_1(N256);
    d_y_big.d2h(hy_big.data(), hy_big.size()); d_y_mid.d2h(hy_mid.data(), hy_mid.size()); d_y_1.d2h(hy_1.data(), N256);

    check(std::all_of(hy_big.begin(), hy_big.end(), [](float v) { return std::isfinite(v); }),
          "T45 +-100,000 & near-subnormals (1e-36, 1e-40) -> 0 NaN/Inf");
    check(std::memcmp(hy_big.data(), hy_mid.data(), (size_t) M_mid * N256 * 4) == 0,
          "T45 prefill(256) vs prefill(128) bit-exact memcmp == 0");
    check(std::memcmp(hy_big.data(), hy_1.data(), (size_t) N256 * 4) == 0,
          "T45 prefill(256) vs smallm(128) row-0 bit-exact memcmp == 0");
    std::vector<double> xd(hx.begin(), hx.end()), ref_s;
    const std::vector<int> sample_rows = {0, 17, 255, M_big - 1};
    fp64_planes_rows(xd, hw.data(), sample_rows, N256, K192, (double) ws2, ref_s);
    std::vector<float> est_s(sample_rows.size() * (size_t) N256);
    for (size_t i = 0; i < sample_rows.size(); ++i)
        std::memcpy(est_s.data() + i * N256, hy_big.data() + (size_t) sample_rows[i] * N256, (size_t) N256 * 4);
    const ErrStats es256 = eval_err(ref_s, est_s, (int) sample_rows.size(), N256);
    check(es256.finite && es256.sqnr_db > 58.0 && es256.row_l2 < 1.8e-3,
          "T45 prefill(256) N%256==128 half-K K=192 sampled-row FP64 parity");
    // Null w_ws2_dev defaults safely to unit scale 1.0f with zero host sync.
    DevBuf<float> d_y_null(N256);
    ozaki_dense_planes_gemm(d_w.ptr, nullptr, d_a_1.ptr, 1, N256, K192, d_y_null.ptr, nullptr, N256, nullptr, false);
    std::vector<float> hy_null(N256);
    d_y_null.d2h(hy_null.data(), N256);
    std::vector<double> ref_u;
    fp64_planes_rows(xd, hw.data(), {0}, N256, K192, 1.0, ref_u);
    const ErrStats eu = eval_err(ref_u, hy_null, 1, N256);
    check(eu.finite && eu.sqnr_db > 58.0 && eu.row_l2 < 1.8e-3, "T45 w_ws2_dev==nullptr unit-scale fallback");

    // 2. 5,000x dynamic-range crest: Ozaki-S3 vs S=1 fp4_dense::quantize + product (positive UE4M3 scales for S=1 TMA).
    const int Nc = 512, Kc = 512;
    std::vector<uint8_t> hwc;
    fill_planes(hwc, Nc, Kc, rng, false);
    std::vector<float> hxc((size_t) Kc);
    for (float& v : hxc) v = ud(rng);
    hxc[3] = 1000.0f; hxc[4] = 433.0f;
    const float ws_c = 1.73f;
    DevBuf<uint8_t> d_wc(hwc.size()), d_a_oz(ozaki_a4_bytes(1, Kc)), d_a_s1(fd::act_bytes(1, Kc));
    DevBuf<float> d_wsc(1), d_xc(Kc), d_gs1(1), d_yoz(Nc), d_ys1(Nc);
    d_wc.h2d(hwc.data(), hwc.size()); d_wsc.h2d(&ws_c, 1); d_xc.h2d(hxc.data(), Kc);
    ozaki_quantize_f32(d_xc.ptr, nullptr, 1, Kc, Kc, d_a_oz.ptr, nullptr);
    ozaki_dense_planes_gemm(d_wc.ptr, d_wsc.ptr, d_a_oz.ptr, 1, Nc, Kc, d_yoz.ptr, nullptr, Nc, nullptr, false);
    fd::quantize(d_xc.ptr, 1, Kc, Kc, d_a_s1.ptr, d_gs1.ptr, nullptr);
    fd::product(d_wc.ptr, d_wsc.ptr, Nc, Kc, d_a_s1.ptr, d_gs1.ptr, 1, d_ys1.ptr, Nc, false, nullptr);
    std::vector<float> hy_oz(Nc), hy_s1(Nc);
    d_yoz.d2h(hy_oz.data(), Nc); d_ys1.d2h(hy_s1.data(), Nc);
    std::vector<double> xcd(hxc.begin(), hxc.end()), ref_c;
    fp64_planes_rows(xcd, hwc.data(), {0}, Nc, Kc, (double) ws_c, ref_c);
    const ErrStats e_oz = eval_err(ref_c, hy_oz, 1, Nc), e_s1 = eval_err(ref_c, hy_s1, 1, Nc);
    std::printf("info T45 5000x crest SQNR: Ozaki-S3=%.2fdB vs S=1=%.2fdB (delta=+%.2fdB)\n",
                e_oz.sqnr_db, e_s1.sqnr_db, e_oz.sqnr_db - e_s1.sqnr_db);
    check(cudaGetLastError() == cudaSuccess && e_oz.sqnr_db >= e_s1.sqnr_db + 20.0,
          "T45 Ozaki-S3 >= +20 dB SQNR win over S=1 fp4_dense on 5000x crest");
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    std::mt19937 rng(202605);
    run_shape_case(1, 128, 192, 1.73f, true, rng);
    run_shape_case(5, 256, 320, 0.39f, true, rng);
    run_shape_case(15, 384, 512, 1.73f, true, rng);
    run_shape_case(16, 256, 192, 0.39f, true, rng);
    run_shape_case(64, 512, 1024, 1.73f, true, rng);
    run_shape_case(128, 512, 512, 0.39f, false, rng);
    test_invariance_tiles_and_crest(rng);
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
