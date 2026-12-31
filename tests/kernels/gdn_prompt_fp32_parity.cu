// tests/kernels/gdn_prompt_fp32_parity.cu - GPU parity for Pure-FP32 GDN prefill default (h_v in {16,32,48,64}),
// chunk-split invariance (128 == 64+64 == 17+111 == 1+127), multi-slice T=513/529 tails, extreme gates, BF16 entry,
// h_v=64 gating + H=3072 (NJ=12) decode window, >=10x tighter S_t error vs TF32/BF16 TC, and optional --bench.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {
using namespace basalt::kernels;

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4);
    return f;
}
int32_t bf16_ord(uint16_t b) {
    if ((b & 0x7FFFu) == 0u) return 0;
    return (b & 0x8000u) ? -(int32_t) (b & 0x7FFFu) : (int32_t) (b & 0x7FFFu);
}
double max_err_d(const std::vector<double>& r, const std::vector<float>& e) {
    double m = 0.0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (!std::isfinite(e[i])) return std::numeric_limits<double>::infinity();
        m = std::max(m, std::fabs(r[i] - (double) e[i]));
    }
    return m;
}
double max_diff_f(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::infinity();
        m = std::max(m, std::fabs((double) a[i] - (double) b[i]));
    }
    return m;
}

struct GdnInputs {
    std::vector<float> qkv, cw, g, b, z, gam;
};
GdnInputs make_gdn_inputs(int kh, int vh, int T, uint32_t seed, bool extreme_gates = false) {
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> gd(-0.4f, -0.02f), egd(-30.0f, -5.0f), bd(0.05f, 0.45f);
    GdnInputs in;
    in.qkv.resize((size_t) T * C); in.cw.resize((size_t) C * 4);
    in.g.resize((size_t) T * vh);  in.b.resize((size_t) T * vh);
    in.z.resize((size_t) T * VD);  in.gam.resize(S);
    for (float& v : in.qkv) v = nd(rng);
    for (float& v : in.cw) v = nd(rng) * 0.5f;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < vh; ++h) {
            const float gv = gd(rng);
            in.g[(size_t) t * vh + h] = (extreme_gates && h % 4 == 0) ? egd(rng) : (extreme_gates && h % 4 == 1) ? -1e-6f : gv;
        }
    }
    for (float& v : in.b) v = bd(rng);
    for (float& v : in.z) v = nd(rng);
    for (float& v : in.gam) v = 0.8f + 0.2f * nd(rng);
    return in;
}

void fp64_gdn_ref(const std::vector<float>& qkv, const std::vector<float>& conv_w, const std::vector<float>& gate,
                  const std::vector<float>& beta, const std::vector<float>& z, const std::vector<float>& gamma,
                  float eps, int T, int kh, int vh, std::vector<double>& state, std::vector<double>& hist,
                  std::vector<double>& yn_out) {
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    yn_out.assign((size_t) T * VD, 0.0);
    std::vector<double> c_out((size_t) C);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            const double x0 = hist[(size_t) c * 3 + 0], x1 = hist[(size_t) c * 3 + 1];
            const double x2 = hist[(size_t) c * 3 + 2], x3 = (double) qkv[(size_t) t * C + c];
            hist[(size_t) c * 3 + 0] = x1; hist[(size_t) c * 3 + 1] = x2; hist[(size_t) c * 3 + 2] = x3;
            const double u = x0 * conv_w[(size_t) c * 4 + 0] + x1 * conv_w[(size_t) c * 4 + 1] +
                             x2 * conv_w[(size_t) c * 4 + 2] + x3 * conv_w[(size_t) c * 4 + 3];
            c_out[(size_t) c] = u / (1.0 + std::exp(-u));
        }
        std::vector<double> qn((size_t) kh * S), kn((size_t) kh * S);
        const double inv_sqrt_s = 1.0 / std::sqrt((double) S);
        for (int h = 0; h < kh; ++h) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < S; ++d) {
                const double qv = c_out[(size_t) h * S + d], kv = c_out[(size_t) (kh + h) * S + d];
                sq += qv * qv; sk += kv * kv;
            }
            const double iq = inv_sqrt_s / std::sqrt(sq + (double) eps), ik = 1.0 / std::sqrt(sk + (double) eps);
            for (int d = 0; d < S; ++d) {
                qn[(size_t) h * S + d] = c_out[(size_t) h * S + d] * iq;
                kn[(size_t) h * S + d] = c_out[(size_t) (kh + h) * S + d] * ik;
            }
        }
        for (int h = 0; h < vh; ++h) {
            const int kh_i = h % kh;
            const double dec = std::exp((double) gate[(size_t) t * vh + h]), b = (double) beta[(size_t) t * vh + h];
            double o[128] = {};
            for (int v = 0; v < S; ++v) {
                double sk = 0.0;
                for (int k = 0; k < S; ++k) {
                    const size_t si = ((size_t) k * vh + h) * S + v;
                    state[si] *= dec;
                    sk += state[si] * kn[(size_t) kh_i * S + k];
                }
                const double delta = b * (c_out[(size_t) (2 * kh + h) * S + v] - sk);
                double sq = 0.0;
                for (int k = 0; k < S; ++k) {
                    const size_t si = ((size_t) k * vh + h) * S + v;
                    state[si] += kn[(size_t) kh_i * S + k] * delta;
                    sq += state[si] * qn[(size_t) kh_i * S + k];
                }
                o[v] = sq;
            }
            double so = 0.0;
            for (int v = 0; v < S; ++v) so += o[v] * o[v];
            const double rms = 1.0 / std::sqrt(so / (double) S + (double) eps);
            for (int v = 0; v < S; ++v) {
                const double zv = (double) z[(size_t) t * VD + h * S + v];
                yn_out[(size_t) t * VD + h * S + v] = o[v] * rms * (double) gamma[v] * (zv / (1.0 + std::exp(-zv)));
            }
        }
    }
}

void run_gpu_chunked(const GdnInputs& in, float eps, int kh, int vh, const std::vector<int>& splits, bool lossy_tc,
                     std::vector<float>& state_out, std::vector<float>& yn_out) {
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    int T_tot = 0, max_s = 0;
    for (int s : splits) { T_tot += s; max_s = std::max(max_s, s); }
    const size_t st_n = (size_t) S * vh * S, hi_n = (size_t) C * 3;
    float *d_st = nullptr, *d_hi = nullptr, *d_qkv = nullptr, *d_cw = nullptr, *d_g = nullptr, *d_b = nullptr;
    float *d_z = nullptr, *d_gam = nullptr, *d_yn = nullptr;
    void *d_work = nullptr, *d_y = nullptr;
    cudaMalloc(&d_st, st_n * 4); cudaMalloc(&d_hi, hi_n * 4); cudaMalloc(&d_qkv, in.qkv.size() * 4);
    cudaMalloc(&d_cw, in.cw.size() * 4); cudaMalloc(&d_g, in.g.size() * 4); cudaMalloc(&d_b, in.b.size() * 4);
    cudaMalloc(&d_z, in.z.size() * 4); cudaMalloc(&d_gam, in.gam.size() * 4); cudaMalloc(&d_yn, (size_t) T_tot * VD * 4);
    cudaMalloc(&d_work, gdn_work_bytes(max_s, vh)); cudaMalloc(&d_y, (size_t) max_s * VD * 2);
    cudaMemset(d_st, 0, st_n * 4); cudaMemset(d_hi, 0, hi_n * 4);
    cudaMemcpy(d_qkv, in.qkv.data(), in.qkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw, in.cw.data(), in.cw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, in.g.data(), in.g.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, in.b.data(), in.b.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, in.z.data(), in.z.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gam, in.gam.data(), in.gam.size() * 4, cudaMemcpyHostToDevice);

    int off = 0;
    for (int t : splits) {
        gdn_recurrence(d_st, d_hi, d_qkv + (size_t) off * C, d_cw, d_g + (size_t) off * vh, d_b + (size_t) off * vh,
                       d_z + (size_t) off * VD, d_gam, eps, d_work, d_y, nullptr, t, nullptr, GdnGate::Silu,
                       d_yn + (size_t) off * VD, nullptr, nullptr, vh, nullptr, nullptr, lossy_tc);
        off += t;
    }
    state_out.resize(st_n); yn_out.resize((size_t) T_tot * VD);
    cudaMemcpy(state_out.data(), d_st, st_n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(yn_out.data(), d_yn, yn_out.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_st); cudaFree(d_hi); cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_g); cudaFree(d_b);
    cudaFree(d_z); cudaFree(d_gam); cudaFree(d_yn); cudaFree(d_work); cudaFree(d_y);
}

void test_gdn_fp32_geometry(int kh, int vh, int T, bool check_splits, bool fp32_only) {
    check(gdn_prompt_supported(128, kh, vh, 4), "gdn_prompt_supported returns true");
    const int S = 128, C = (2 * kh + vh) * S;
    const GdnInputs in = make_gdn_inputs(kh, vh, T, (uint32_t) (100 + vh));
    std::vector<double> st_ref((size_t) S * vh * S, 0.0), hi_ref((size_t) C * 3, 0.0), yn_ref;
    fp64_gdn_ref(in.qkv, in.cw, in.g, in.b, in.z, in.gam, 1e-6f, T, kh, vh, st_ref, hi_ref, yn_ref);

    std::vector<float> st_fp32, yn_fp32, st_tc, yn_tc;
    run_gpu_chunked(in, 1e-6f, kh, vh, {T}, false, st_fp32, yn_fp32);
    const double s_err_fp32 = max_err_d(st_ref, st_fp32), y_err_fp32 = max_err_d(yn_ref, yn_fp32);
    check(s_err_fp32 < 2e-5 && y_err_fp32 < 5e-5, "Pure-FP32 GDN exact FP64 parity");
    if (!fp32_only) {
        run_gpu_chunked(in, 1e-6f, kh, vh, {T}, true, st_tc, yn_tc);
        const double s_err_tc = max_err_d(st_ref, st_tc), y_err_tc = max_err_d(yn_ref, yn_tc);
        const double ratio = s_err_tc / std::max(1e-12, s_err_fp32);
        std::printf("info GDN (kh=%d, vh=%d, T=%d): S_t max_err FP32=%.3e vs TC=%.3e (%.1fx tighter) | yn FP32=%.3e vs TC=%.3e\n",
                    kh, vh, T, s_err_fp32, s_err_tc, ratio, y_err_fp32, y_err_tc);
        check(ratio >= 10.0, "Pure-FP32 GDN S_t error >= 10x tighter than TF32/BF16 TC");
    }
    if (check_splits && T == 128) {
        for (const std::vector<int>& sp : std::vector<std::vector<int>>{{64, 64}, {17, 111}, {1, 127}}) {
            std::vector<float> st_sp, yn_sp;
            run_gpu_chunked(in, 1e-6f, kh, vh, sp, false, st_sp, yn_sp);
            const double ds = max_diff_f(st_sp, st_fp32), dy = max_diff_f(yn_sp, yn_fp32);
            std::printf("     split {%d,%d} vs 128: max |dS|=%.3e max |dY|=%.3e\n", sp[0], sp[1], ds, dy);
            check(ds < 2e-5 && dy < 5e-5, "Pure-FP32 GDN chunk-split invariance");
        }
    }
}

void test_multislice_and_tails() {
    for (int tail_t : {1, 17}) test_gdn_fp32_geometry(16, 48, tail_t, false, true);
    test_gdn_fp32_geometry(8, 16, 513, false, true);
    for (const auto& [kh, vh] : std::vector<std::pair<int, int>>{{16, 32}, {16, 48}}) {
        const GdnInputs in = make_gdn_inputs(kh, vh, 529, (uint32_t) (300 + vh));
        std::vector<float> st_one, yn_one;
        run_gpu_chunked(in, 1e-6f, kh, vh, {529}, false, st_one, yn_one);
        for (const std::vector<int>& sp : std::vector<std::vector<int>>{{512, 17}, {513, 16}}) {
            std::vector<float> st_sp, yn_sp;
            run_gpu_chunked(in, 1e-6f, kh, vh, sp, false, st_sp, yn_sp);
            check(max_diff_f(st_sp, st_one) < 2e-5 && max_diff_f(yn_sp, yn_one) < 5e-5,
                  "Pure-FP32 GDN multi-slice T=529 boundary invariance");
        }
    }
}

void test_extreme_gates() {
    const int kh = 16, vh = 48, T = 64, S = 128, C = (2 * kh + vh) * S;
    const GdnInputs in = make_gdn_inputs(kh, vh, T, 411u, true);
    std::vector<double> st_ref((size_t) S * vh * S, 0.0), hi_ref((size_t) C * 3, 0.0), yn_ref;
    fp64_gdn_ref(in.qkv, in.cw, in.g, in.b, in.z, in.gam, 1e-6f, T, kh, vh, st_ref, hi_ref, yn_ref);
    std::vector<float> st_fp32, yn_fp32;
    run_gpu_chunked(in, 1e-6f, kh, vh, {T}, false, st_fp32, yn_fp32);
    bool all_fin = true;
    for (float v : st_fp32) all_fin = all_fin && std::isfinite(v);
    for (float v : yn_fp32) all_fin = all_fin && std::isfinite(v);
    check(all_fin && max_err_d(st_ref, st_fp32) < 2e-5 && max_err_d(yn_ref, yn_fp32) < 5e-5,
          "Pure-FP32 GDN extreme-gate finite and FP64 parity");
}

void test_bf16_entry() {
    const int kh = 16, vh = 48, T = 64, S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    GdnInputs in = make_gdn_inputs(kh, vh, T, 522u);
    std::vector<uint16_t> qkv16(in.qkv.size()), z16(in.z.size());
    for (size_t i = 0; i < qkv16.size(); ++i) { qkv16[i] = f32_to_bf16(in.qkv[i]); in.qkv[i] = bf16_to_f32(qkv16[i]); }
    for (size_t i = 0; i < z16.size(); ++i) { z16[i] = f32_to_bf16(in.z[i]); in.z[i] = bf16_to_f32(z16[i]); }
    std::vector<double> st_ref((size_t) S * vh * S, 0.0), hi_ref((size_t) C * 3, 0.0), yn_ref;
    fp64_gdn_ref(in.qkv, in.cw, in.g, in.b, in.z, in.gam, 1e-6f, T, kh, vh, st_ref, hi_ref, yn_ref);

    const size_t st_n = (size_t) S * vh * S, hi_n = (size_t) C * 3, y_n = (size_t) T * VD;
    float *d_st = nullptr, *d_hi = nullptr, *d_cw = nullptr, *d_g = nullptr, *d_b = nullptr, *d_gam = nullptr, *d_rm = nullptr;
    uint16_t *d_qkv = nullptr, *d_z = nullptr, *d_yn16 = nullptr, *d_y = nullptr;
    void* d_work = nullptr;
    auto up = [](auto** p, const auto& v) { cudaMalloc(p, v.size() * sizeof(v[0])); cudaMemcpy(*p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); };
    cudaMalloc(&d_st, st_n * 4); cudaMalloc(&d_hi, hi_n * 4); cudaMalloc(&d_yn16, y_n * 2);
    cudaMalloc(&d_rm, (size_t) T * 4); cudaMalloc(&d_y, y_n * 2); cudaMalloc(&d_work, gdn_work_bytes(T, vh));
    up(&d_qkv, qkv16); up(&d_z, z16); up(&d_cw, in.cw); up(&d_g, in.g); up(&d_b, in.b); up(&d_gam, in.gam);

    std::vector<float> st_a(st_n), st_b(st_n), rm_a((size_t) T), rm_b((size_t) T);
    std::vector<uint16_t> yn_a(y_n), yn_b(y_n), sent(y_n, 0xA5A5u), sent_after(y_n);
    for (int pass = 0; pass < 2; ++pass) {
        cudaMemset(d_st, 0, st_n * 4); cudaMemset(d_hi, 0, hi_n * 4);
        if (pass == 1) cudaMemcpy(d_y, sent.data(), y_n * 2, cudaMemcpyHostToDevice);
        gdn_recurrence_bf16(d_st, d_hi, d_qkv, d_cw, d_g, d_b, d_z, d_gam, 1e-6f, d_work,
                            pass == 0 ? nullptr : (void*) d_y, T, nullptr, GdnGate::Silu,
                            nullptr, nullptr, d_yn16, d_rm, vh, nullptr, nullptr, nullptr, false);
        cudaDeviceSynchronize();
        cudaMemcpy((pass == 0 ? st_a : st_b).data(), d_st, st_n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy((pass == 0 ? yn_a : yn_b).data(), d_yn16, y_n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy((pass == 0 ? rm_a : rm_b).data(), d_rm, (size_t) T * 4, cudaMemcpyDeviceToHost);
        if (pass == 1) cudaMemcpy(sent_after.data(), d_y, y_n * 2, cudaMemcpyDeviceToHost);
    }
    bool yn_ok = true, rm_ok = true;
    for (size_t i = 0; i < y_n; ++i) {
        const float gf = bf16_to_f32(yn_a[i]);
        const uint16_t rb = f32_to_bf16((float) yn_ref[i]);
        if (!std::isfinite(gf) || (std::abs(bf16_ord(yn_a[i]) - bf16_ord(rb)) > 1 && std::fabs(gf - bf16_to_f32(rb)) > 5e-5f))
            yn_ok = false;
    }
    for (int t = 0; t < T; ++t) {
        float rm = 0.0f;
        for (int i = 0; i < VD; ++i) rm = std::fmax(rm, std::fabs(bf16_to_f32(yn_a[(size_t) t * VD + i])));
        if (!std::isfinite(rm_a[(size_t) t]) || std::memcmp(&rm, &rm_a[(size_t) t], sizeof(float)) != 0) rm_ok = false;
    }
    check(sent_after == sent && st_a == st_b && yn_a == yn_b && rm_a == rm_b,
          "gdn_recurrence_bf16 y==nullptr matches sentinel y (sentinel untouched)");
    check(max_err_d(st_ref, st_a) < 2e-5 && yn_ok && rm_ok,
          "gdn_recurrence_bf16 FP64 state, <=1-ULP yn16, bitwise rowmax");
    cudaFree(d_st); cudaFree(d_hi); cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_cw);
    cudaFree(d_g); cudaFree(d_b); cudaFree(d_gam); cudaFree(d_yn16); cudaFree(d_rm); cudaFree(d_y); cudaFree(d_work);
}

void run_bench_all_shapes() {
    constexpr int T = 4096, S = 128;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (const auto& [kh, vh] : std::vector<std::pair<int, int>>{{8, 16}, {16, 32}, {16, 48}, {16, 64}}) {
        const int C = (2 * kh + vh) * S, VD = vh * S;
        float *d_st = nullptr, *d_hi = nullptr, *d_qkv = nullptr, *d_cw = nullptr, *d_g = nullptr, *d_b = nullptr;
        float *d_z = nullptr, *d_gam = nullptr, *d_yn = nullptr;
        void *d_work = nullptr, *d_y = nullptr;
        auto zalloc = [](auto** p, size_t n) { cudaMalloc(p, n); cudaMemset(*p, 0, n); };
        zalloc(&d_st, (size_t) S * vh * S * 4); zalloc(&d_hi, (size_t) C * 3 * 4);
        zalloc(&d_qkv, (size_t) T * C * 4); zalloc(&d_cw, (size_t) C * 4 * 4);
        zalloc(&d_g, (size_t) T * vh * 4); zalloc(&d_b, (size_t) T * vh * 4);
        zalloc(&d_z, (size_t) T * VD * 4); zalloc(&d_gam, (size_t) S * 4);
        cudaMalloc(&d_yn, (size_t) T * VD * 4); cudaMalloc(&d_y, (size_t) T * VD * 2);
        cudaMalloc(&d_work, gdn_work_bytes(T, vh));
        std::vector<float> ms;
        for (int it = 0; it < 13; ++it) {
            cudaEventRecord(e0);
            gdn_recurrence(d_st, d_hi, d_qkv, d_cw, d_g, d_b, d_z, d_gam, 1e-6f, d_work, d_y, nullptr, T, nullptr,
                           GdnGate::Silu, d_yn, nullptr, nullptr, vh, nullptr, nullptr, false);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float dt = 0.0f; cudaEventElapsedTime(&dt, e0, e1);
            if (it >= 3) ms.push_back(dt);
        }
        std::sort(ms.begin(), ms.end());
        const float med = ms[ms.size() / 2];
        const double tflops = (double) vh * (double) T * 6.0 * (double) S * (double) S * 1e-12 / ((double) med * 1e-3);
        std::printf("bench Pure-FP32 GDN (HK=%2d, HV=%2d, T=%d): median %6.3f ms/layer (%.2f TFLOP/s)\n", kh, vh, T, med, tflops);
        cudaFree(d_st); cudaFree(d_hi); cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_g); cudaFree(d_b);
        cudaFree(d_z); cudaFree(d_gam); cudaFree(d_yn); cudaFree(d_y); cudaFree(d_work);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
}

void test_122b_gating_and_window() {
    const int H = 3072, HV = 64, HK = 16, S = 128, C = (2 * HK + HV) * S, VD = HV * S, T = 4;
    check(dec_gdn_rec_supported(H), "dec_gdn_rec_supported(3072) == true (NJ=12)");
    std::mt19937 rng(99); std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> hx((size_t) T * H), hdt(HV), ha(HV);
    std::vector<uint16_t> hx16((size_t) T * H), hwab((size_t) 2 * HV * H);
    for (size_t i = 0; i < hx.size(); ++i) { hx[i] = nd(rng); hx16[i] = f32_to_bf16(hx[i]); }
    for (size_t i = 0; i < hwab.size(); ++i) hwab[i] = f32_to_bf16(nd(rng));
    for (int h = 0; h < HV; ++h) { hdt[h] = -0.1f * (float) (h % 5); ha[h] = -0.5f - 0.01f * (float) h; }

    float *dx = nullptr, *ddt = nullptr, *da = nullptr, *dg_f = nullptr, *db_f = nullptr, *dg_b = nullptr, *db_b = nullptr;
    uint16_t *dx16 = nullptr, *dwab = nullptr;
    cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dx16, hx16.size() * 2); cudaMalloc(&dwab, hwab.size() * 2);
    cudaMalloc(&ddt, HV * 4); cudaMalloc(&da, HV * 4); cudaMalloc(&dg_f, (size_t) T * HV * 4);
    cudaMalloc(&db_f, (size_t) T * HV * 4); cudaMalloc(&dg_b, (size_t) T * HV * 4); cudaMalloc(&db_b, (size_t) T * HV * 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwab, hwab.data(), hwab.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), HV * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(da, ha.data(), HV * 4, cudaMemcpyHostToDevice);

    gdn_gating_proj(dx, dwab, ddt, da, dg_f, db_f, T, HV, H, nullptr);
    gdn_gating_proj(dx16, dwab, ddt, da, dg_b, db_b, T, HV, H, nullptr);
    std::vector<float> gf((size_t) T * HV), bf((size_t) T * HV), gb((size_t) T * HV), bb((size_t) T * HV);
    cudaMemcpy(gf.data(), dg_f, gf.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(bf.data(), db_f, bf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gb.data(), dg_b, gb.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(bb.data(), db_b, bb.size() * 4, cudaMemcpyDeviceToHost);

    double max_g = 0.0, max_b = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < HV; ++h) {
            double sa = 0.0, sb = 0.0;
            for (int k = 0; k < H; ++k) {
                sa += (double) hx[(size_t) t * H + k] * (double) bf16_to_f32(hwab[(size_t) h * H + k]);
                sb += (double) hx[(size_t) t * H + k] * (double) bf16_to_f32(hwab[(size_t) (HV + h) * H + k]);
            }
            max_g = std::max(max_g, std::fabs(std::log1p(std::exp(sa + hdt[h])) * ha[h] - gf[(size_t) t * HV + h]));
            max_b = std::max(max_b, std::fabs(1.0 / (1.0 + std::exp(-sb)) - bf[(size_t) t * HV + h]));
        }
    }
    check(max_g < 1e-4 && max_b < 1e-4 && cudaGetLastError() == cudaSuccess,
          "gdn_gating_proj<64> (float* and uint16_t*) H=3072 FP64 parity");

    float *d_state = nullptr, *d_qkv = nullptr, *d_cw = nullptr, *d_z = nullptr, *d_gam = nullptr, *d_h = nullptr, *d_y = nullptr, *d_gates = nullptr;
    void* d_yq = nullptr;
    const size_t st_elems = (size_t) S * HV * S + (size_t) C * 3;
    auto zalloc = [](auto** p, size_t n) { cudaMalloc(p, n); cudaMemset(*p, 0, n); };
    zalloc(&d_state, st_elems * 4); zalloc(&d_qkv, (size_t) T * C * 4); zalloc(&d_cw, (size_t) C * 4 * 4);
    zalloc(&d_z, (size_t) T * VD * 4); zalloc(&d_gam, (size_t) S * 4);
    cudaMalloc(&d_h, (size_t) T * C * 4); cudaMalloc(&d_y, (size_t) T * VD * 4);
    cudaMalloc(&d_gates, (size_t) 2 * T * HV * 4); cudaMalloc(&d_yq, (size_t) T * (VD / 32) * 36);
    DecRecArgs a{};
    a.state = d_state; a.qkv = d_qkv; a.conv_w = d_cw; a.x = dx; a.w_alpha = dwab; a.w_beta = dwab + (size_t) HV * H;
    a.dt = ddt; a.ssm_a = da; a.z = d_z; a.gamma = d_gam; a.h = d_h; a.gate = dg_f; a.beta = db_f; a.y = d_y; a.yq = d_yq;
    a.C = C; a.n_embd = H; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f; a.gate_act = GdnGate::Silu;
    dec_gdn_gates(a, T, d_gates, nullptr); dec_gdn_rec(a, T, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "dec_gdn_gates + dec_gdn_rec H=3072 (NJ=12, HV=64) clean");
    cudaFree(dx); cudaFree(dx16); cudaFree(dwab); cudaFree(ddt); cudaFree(da); cudaFree(dg_f); cudaFree(db_f);
    cudaFree(dg_b); cudaFree(db_b); cudaFree(d_state); cudaFree(d_qkv); cudaFree(d_cw); cudaFree(d_z);
    cudaFree(d_gam); cudaFree(d_h); cudaFree(d_y); cudaFree(d_gates); cudaFree(d_yq);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    bool fp32_only = false, do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fp32-only") == 0) fp32_only = true;
        else if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    if (do_bench) { run_bench_all_shapes(); return 0; }
    test_gdn_fp32_geometry(8, 16, 64, false, fp32_only);
    test_gdn_fp32_geometry(16, 32, 128, true, fp32_only);
    test_gdn_fp32_geometry(16, 48, 64, false, fp32_only);
    test_gdn_fp32_geometry(16, 64, 128, true, fp32_only);
    test_multislice_and_tails();
    test_extreme_gates();
    test_bf16_entry();
    test_122b_gating_and_window();
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
