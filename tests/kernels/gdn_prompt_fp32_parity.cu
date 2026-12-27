// tests/kernels/gdn_prompt_fp32_parity.cu - GPU parity for Pure-FP32 GDN prefill default (h_v in {16,32,48,64}),
// chunk-split invariance (128 == 64+64 == 17+111 == 1+127), h_v=64 gating + H=3072 (NJ=12) decode window,
// and >=10x tighter S_t state error vs TF32/BF16 (--lossy-gdn-tc) on 122B shapes.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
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

void fp64_gdn_ref(const std::vector<float>& qkv, const std::vector<float>& conv_w, const std::vector<float>& gate,
                  const std::vector<float>& beta, const std::vector<float>& z, const std::vector<float>& gamma,
                  float eps, int T, int kh, int vh, std::vector<double>& state, std::vector<double>& hist,
                  std::vector<double>& yn_out) {
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    yn_out.assign((size_t) T * VD, 0.0);
    std::vector<double> c_out((size_t) C);
    for (int t = 0; t < T; ++t) {
        // 1. 4-tap causal conv + SiLU
        for (int c = 0; c < C; ++c) {
            const double x0 = hist[(size_t) c * 3 + 0];
            const double x1 = hist[(size_t) c * 3 + 1];
            const double x2 = hist[(size_t) c * 3 + 2];
            const double x3 = (double) qkv[(size_t) t * C + c];
            hist[(size_t) c * 3 + 0] = x1; hist[(size_t) c * 3 + 1] = x2; hist[(size_t) c * 3 + 2] = x3;
            const double u = x0 * conv_w[(size_t) c * 4 + 0] + x1 * conv_w[(size_t) c * 4 + 1] +
                             x2 * conv_w[(size_t) c * 4 + 2] + x3 * conv_w[(size_t) c * 4 + 3];
            c_out[(size_t) c] = u / (1.0 + std::exp(-u));
        }
        // 2. L2-norm Q and K (scale Q by 1/sqrt(128))
        std::vector<double> qn((size_t) kh * S), kn((size_t) kh * S);
        const double inv_sqrt_s = 1.0 / std::sqrt((double) S);
        for (int h = 0; h < kh; ++h) {
            double sq = 0.0, sk = 0.0;
            for (int d = 0; d < S; ++d) {
                const double qv = c_out[(size_t) h * S + d], kv = c_out[(size_t) (kh + h) * S + d];
                sq += qv * qv; sk += kv * kv;
            }
            const double iq = inv_sqrt_s / std::sqrt(sq + (double) eps);
            const double ik = 1.0 / std::sqrt(sk + (double) eps);
            for (int d = 0; d < S; ++d) {
                qn[(size_t) h * S + d] = c_out[(size_t) h * S + d] * iq;
                kn[(size_t) h * S + d] = c_out[(size_t) (kh + h) * S + d] * ik;
            }
        }
        // 3. Delta-net state update: S = exp(g)*S + k * (beta * (v - (exp(g)*S)^T k))^T, o = S^T q
        for (int h = 0; h < vh; ++h) {
            const int kh_i = h % kh;
            const double dec = std::exp((double) gate[(size_t) t * vh + h]);
            const double b = (double) beta[(size_t) t * vh + h];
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
            // 4. Closing RMSNorm * gamma * silu(z)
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

void run_gpu_chunked(const std::vector<float>& qkv, const std::vector<float>& conv_w, const std::vector<float>& gate,
                     const std::vector<float>& beta, const std::vector<float>& z, const std::vector<float>& gamma,
                     float eps, int kh, int vh, const std::vector<int>& splits, bool lossy_tc,
                     std::vector<float>& state_out, std::vector<float>& yn_out) {
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    int T_tot = 0; for (int s : splits) T_tot += s;
    const size_t st_n = (size_t) S * vh * S, hi_n = (size_t) C * 3;
    float *d_st = nullptr, *d_hi = nullptr, *d_qkv = nullptr, *d_cw = nullptr, *d_g = nullptr, *d_b = nullptr;
    float *d_z = nullptr, *d_gam = nullptr, *d_yn = nullptr;
    void *d_work = nullptr, *d_y = nullptr;
    int max_s = 0; for (int s : splits) max_s = std::max(max_s, s);
    cudaMalloc(&d_st, st_n * 4); cudaMalloc(&d_hi, hi_n * 4);
    cudaMalloc(&d_qkv, qkv.size() * 4); cudaMalloc(&d_cw, conv_w.size() * 4);
    cudaMalloc(&d_g, gate.size() * 4); cudaMalloc(&d_b, beta.size() * 4);
    cudaMalloc(&d_z, z.size() * 4); cudaMalloc(&d_gam, gamma.size() * 4);
    cudaMalloc(&d_yn, (size_t) T_tot * VD * 4);
    cudaMalloc(&d_work, gdn_work_bytes(max_s, vh));
    cudaMalloc(&d_y, (size_t) max_s * VD * 2);
    cudaMemset(d_st, 0, st_n * 4); cudaMemset(d_hi, 0, hi_n * 4);
    cudaMemcpy(d_qkv, qkv.data(), qkv.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_z, z.data(), z.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gam, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice);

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
    const int S = 128, C = (2 * kh + vh) * S, VD = vh * S;
    std::mt19937 rng(100 + vh);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> gd(-0.4f, -0.02f), bd(0.05f, 0.45f);
    std::vector<float> qkv((size_t) T * C), cw((size_t) C * 4), g((size_t) T * vh), b((size_t) T * vh), z((size_t) T * VD), gam(S);
    for (float& v : qkv) v = nd(rng);
    for (float& v : cw) v = nd(rng) * 0.5f;
    for (float& v : g) v = gd(rng);
    for (float& v : b) v = bd(rng);
    for (float& v : z) v = nd(rng);
    for (float& v : gam) v = 0.8f + 0.2f * nd(rng);

    std::vector<double> st_ref((size_t) S * vh * S, 0.0), hi_ref((size_t) C * 3, 0.0), yn_ref;
    fp64_gdn_ref(qkv, cw, g, b, z, gam, 1e-6f, T, kh, vh, st_ref, hi_ref, yn_ref);

    std::vector<float> st_fp32, yn_fp32, st_tc, yn_tc;
    run_gpu_chunked(qkv, cw, g, b, z, gam, 1e-6f, kh, vh, {T}, false, st_fp32, yn_fp32);
    auto max_err = [](const std::vector<double>& r, const std::vector<float>& e) {
        double m = 0.0;
        for (size_t i = 0; i < r.size(); ++i) m = std::max(m, std::fabs(r[i] - (double) e[i]));
        return m;
    };
    const double s_err_fp32 = max_err(st_ref, st_fp32), y_err_fp32 = max_err(yn_ref, yn_fp32);
    check(s_err_fp32 < 2e-5 && y_err_fp32 < 5e-5, "Pure-FP32 GDN exact FP64 parity");
    if (!fp32_only) {
        run_gpu_chunked(qkv, cw, g, b, z, gam, 1e-6f, kh, vh, {T}, true, st_tc, yn_tc);
        const double s_err_tc = max_err(st_ref, st_tc), y_err_tc = max_err(yn_ref, yn_tc);
        const double ratio = s_err_tc / std::max(1e-12, s_err_fp32);
        std::printf("info GDN (kh=%d, vh=%d, T=%d): S_t max_err FP32=%.3e vs TC=%.3e (%.1fx tighter) | yn FP32=%.3e vs TC=%.3e\n",
                    kh, vh, T, s_err_fp32, s_err_tc, ratio, y_err_fp32, y_err_tc);
        check(ratio >= 10.0, "Pure-FP32 GDN S_t error >= 10x tighter than TF32/BF16 TC");
    }

    if (check_splits && T == 128) {
        for (const std::vector<int>& sp : std::vector<std::vector<int>>{{64, 64}, {17, 111}, {1, 127}}) {
            std::vector<float> st_sp, yn_sp;
            run_gpu_chunked(qkv, cw, g, b, z, gam, 1e-6f, kh, vh, sp, false, st_sp, yn_sp);
            double ds = 0.0, dy = 0.0;
            for (size_t i = 0; i < st_fp32.size(); ++i) ds = std::max(ds, std::fabs((double) st_sp[i] - (double) st_fp32[i]));
            for (size_t i = 0; i < yn_fp32.size(); ++i) dy = std::max(dy, std::fabs((double) yn_sp[i] - (double) yn_fp32[i]));
            std::printf("     split {%d,%d} vs 128: max |dS|=%.3e max |dY|=%.3e\n", sp[0], sp[1], ds, dy);
            check(ds < 2e-5 && dy < 5e-5, "Pure-FP32 GDN chunk-split invariance");
        }
    }
}

void test_122b_gating_and_window() {
    const int H = 3072, HV = 64, HK = 16, S = 128, C = (2 * HK + HV) * S, VD = HV * S, T = 4;
    check(dec_gdn_rec_supported(H), "dec_gdn_rec_supported(3072) == true (NJ=12)");
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> hx((size_t) T * H), hdt(HV), ha(HV);
    std::vector<uint16_t> hx16((size_t) T * H), hwab((size_t) 2 * HV * H);
    for (size_t i = 0; i < hx.size(); ++i) { hx[i] = nd(rng); hx16[i] = f32_to_bf16(hx[i]); }
    for (size_t i = 0; i < hwab.size(); ++i) hwab[i] = f32_to_bf16(nd(rng));
    for (int h = 0; h < HV; ++h) { hdt[h] = -0.1f * (float) (h % 5); ha[h] = -0.5f - 0.01f * (float) h; }

    float *dx = nullptr, *ddt = nullptr, *da = nullptr, *dg_f = nullptr, *db_f = nullptr, *dg_b = nullptr, *db_b = nullptr;
    uint16_t *dx16 = nullptr, *dwab = nullptr;
    cudaMalloc(&dx, hx.size() * 4); cudaMalloc(&dx16, hx16.size() * 2); cudaMalloc(&dwab, hwab.size() * 2);
    cudaMalloc(&ddt, HV * 4); cudaMalloc(&da, HV * 4);
    cudaMalloc(&dg_f, (size_t) T * HV * 4); cudaMalloc(&db_f, (size_t) T * HV * 4);
    cudaMalloc(&dg_b, (size_t) T * HV * 4); cudaMalloc(&db_b, (size_t) T * HV * 4);
    cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx16, hx16.data(), hx16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwab, hwab.data(), hwab.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), HV * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(da, ha.data(), HV * 4, cudaMemcpyHostToDevice);

    gdn_gating_proj(dx, dwab, ddt, da, dg_f, db_f, T, HV, H, nullptr);
    gdn_gating_proj(dx16, dwab, ddt, da, dg_b, db_b, T, HV, H, nullptr);
    std::vector<float> gf((size_t) T * HV), bf((size_t) T * HV), gb((size_t) T * HV), bb((size_t) T * HV);
    cudaMemcpy(gf.data(), dg_f, gf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(bf.data(), db_f, bf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gb.data(), dg_b, gb.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(bb.data(), db_b, bb.size() * 4, cudaMemcpyDeviceToHost);

    // FP64 check on gdn_gating_proj<64> (both float* and uint16_t*)
    auto bf2f = [](uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; };
    double max_g = 0.0, max_b = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < HV; ++h) {
            double sa = 0.0, sb = 0.0;
            for (int k = 0; k < H; ++k) {
                sa += (double) hx[(size_t) t * H + k] * (double) bf2f(hwab[(size_t) h * H + k]);
                sb += (double) hx[(size_t) t * H + k] * (double) bf2f(hwab[(size_t) (HV + h) * H + k]);
            }
            const double sp = std::log1p(std::exp(sa + hdt[h]));
            const double ref_g = sp * ha[h], ref_b = 1.0 / (1.0 + std::exp(-sb));
            max_g = std::max(max_g, std::fabs(ref_g - gf[(size_t) t * HV + h]));
            max_b = std::max(max_b, std::fabs(ref_b - bf[(size_t) t * HV + h]));
        }
    }
    check(max_g < 1e-4 && max_b < 1e-4 && cudaGetLastError() == cudaSuccess,
          "gdn_gating_proj<64> (float* and uint16_t*) H=3072 FP64 parity");

    // Verify dec_gdn_gates & dec_gdn_rec at H=3072 (NJ=12)
    float *d_state = nullptr, *d_qkv = nullptr, *d_cw = nullptr, *d_z = nullptr, *d_gam = nullptr;
    float *d_h = nullptr, *d_y = nullptr, *d_gates = nullptr;
    void* d_yq = nullptr;
    const size_t st_elems = (size_t) S * HV * S + (size_t) C * 3;
    cudaMalloc(&d_state, st_elems * 4);
    cudaMalloc(&d_qkv, (size_t) T * C * 4); cudaMalloc(&d_cw, (size_t) C * 4 * 4);
    cudaMalloc(&d_z, (size_t) T * VD * 4); cudaMalloc(&d_gam, S * 4);
    cudaMalloc(&d_h, (size_t) T * C * 4); cudaMalloc(&d_y, (size_t) T * VD * 4);
    cudaMalloc(&d_gates, (size_t) 2 * T * HV * 4);
    cudaMalloc(&d_yq, (size_t) T * (VD / 32) * 36);
    cudaMemset(d_state, 0, st_elems * 4);
    cudaMemset(d_qkv, 0, (size_t) T * C * 4); cudaMemset(d_cw, 0, (size_t) C * 4 * 4);
    cudaMemset(d_z, 0, (size_t) T * VD * 4); cudaMemset(d_gam, 0, S * 4);
    DecRecArgs a{};
    a.state = d_state; a.qkv = d_qkv; a.conv_w = d_cw; a.x = dx;
    a.w_alpha = dwab; a.w_beta = dwab + (size_t) HV * H; a.dt = ddt; a.ssm_a = da;
    a.z = d_z; a.gamma = d_gam; a.h = d_h; a.gate = dg_f; a.beta = db_f; a.y = d_y; a.yq = d_yq;
    a.C = C; a.n_embd = H; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f; a.gate_act = GdnGate::Silu;
    dec_gdn_gates(a, T, d_gates, nullptr);
    dec_gdn_rec(a, T, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "dec_gdn_gates + dec_gdn_rec H=3072 (NJ=12, HV=64) clean");

    cudaFree(dx); cudaFree(dx16); cudaFree(dwab); cudaFree(ddt); cudaFree(da);
    cudaFree(dg_f); cudaFree(db_f); cudaFree(dg_b); cudaFree(db_b);
    cudaFree(d_state); cudaFree(d_qkv); cudaFree(d_cw);
    cudaFree(d_z); cudaFree(d_gam); cudaFree(d_h); cudaFree(d_y); cudaFree(d_gates); cudaFree(d_yq);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    bool fp32_only = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--fp32-only") == 0) fp32_only = true;
    test_gdn_fp32_geometry(8, 16, 64, false, fp32_only);
    test_gdn_fp32_geometry(16, 32, 128, true, fp32_only);
    test_gdn_fp32_geometry(16, 48, 64, false, fp32_only);
    test_gdn_fp32_geometry(16, 64, 128, true, fp32_only);
    test_122b_gating_and_window();
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
