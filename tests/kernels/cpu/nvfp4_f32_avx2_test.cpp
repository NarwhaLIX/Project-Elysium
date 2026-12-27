// tests/kernels/cpu/nvfp4_f32_avx2_test.cpp - FP64 oracle parity, bit-exact split/fused, ExpertPool dispatch,
// and opt-in lossy Q8 per-token outlier bypass for NVFP4_SPLIT (type 47) and GGML NVFP4 (type 40).
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace kc = basalt::kernels::cpu;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& msg) {
    std::printf("  %-86s %s\n", msg.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

double e2m1_f64(uint8_t nib) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (nib & 8u) ? -kMag[nib & 7u] : kMag[nib & 7u];
}

double e4m3fn_f64(uint8_t c, bool is_signed) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    if (e == 15u && m == 7u) return 0.0;
    const double v = e == 0u ? (double) m / 512.0 : std::ldexp(1.0 + (double) m / 8.0, (int) e - 7);
    return (is_signed && (c & 0x80u)) ? -v : v;
}

double swiglu_f64(const kc::SwiGlu& s, double g, double u) {
    if (s.gelu) return 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    if (s.gate_softcap > 0.0f) {
        const double cg = s.gate_softcap, cu = s.up_softcap;
        const double uc = cu > 0.0 ? cu * std::tanh(u / cu) : u;
        return (cg * std::tanh(g / cg)) * (1.0 / (1.0 + std::exp(-g))) * uc;
    }
    if (s.limit > 0.0f) {
        g = std::min(g, (double) s.limit);
        u = std::max(std::min(u, (double) s.limit), -(double) s.limit);
    }
    return (g / (1.0 + std::exp(-g))) * u;
}

double rel_err(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) return 1e9;
        const double d = (double) got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

// Build a synthetic Type-47 blob with positive, negative, subnormal, zero, and 0x7F/0xFF NaN E4M3FN scales.
std::vector<uint8_t> make_split_blob(int n_embd, int n_ff, uint32_t seed, float sg, float su, float sd) {
    const size_t pc = (size_t) n_embd * (size_t) n_ff / 2, ps = pc / 8;
    const size_t total = (3 * pc + 3 * ps + 16 + 15) & ~(size_t) 15;
    std::vector<uint8_t> blob(total, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < 3 * pc; ++i) blob[i] = (uint8_t) (rng() & 0xFFu);
    static constexpr uint8_t kScales[] = {
        0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0, 0x28, 0xA8, // +-1.0, +-0.5, +-2.0, +-0.25
        0x01, 0x81, 0x05, 0x85, 0x07, 0x87, 0x00, 0x80, // +-subnormals, +-0
        0x7F, 0xFF, 0x3C, 0xBC, 0x44, 0xC4, 0x22, 0xA2  // NaN (->0), normal signed scales
    };
    for (size_t i = 0; i < 3 * ps; ++i) blob[3 * pc + i] = kScales[rng() % (sizeof(kScales) / sizeof(kScales[0]))];
    const float tail[4] = {sg, su, sd, 0.0f};
    std::memcpy(blob.data() + 3 * pc + 3 * ps, tail, sizeof(tail));
    return blob;
}

void split_oracle_f64(const uint8_t* blob, int H, int F, const kc::SwiGlu& glu, const float* const* x, int nt,
                      std::vector<double>& out_ref) {
    const size_t pc = (size_t) H * (size_t) F / 2, ps = pc / 8;
    const uint8_t *dw = blob, *gw = blob + pc, *uw = blob + 2 * pc;
    const uint8_t *ds = blob + 3 * pc, *gs = blob + 3 * pc + ps, *us = blob + 3 * pc + 2 * ps;
    float tail[4] = {};
    std::memcpy(tail, blob + 3 * pc + 3 * ps, 16);
    out_ref.assign((size_t) nt * (size_t) H, 0.0);
    std::vector<double> h((size_t) F, 0.0);
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < F; ++r) {
            double g = 0.0, u = 0.0;
            for (int k = 0; k < H; ++k) {
                const uint8_t gb = gw[(size_t) r * (H / 2) + (k >> 1)];
                const uint8_t ub = uw[(size_t) r * (H / 2) + (k >> 1)];
                const double gsc = e4m3fn_f64(gs[(size_t) r * (H / 16) + (k >> 4)], true);
                const double usc = e4m3fn_f64(us[(size_t) r * (H / 16) + (k >> 4)], true);
                const double xv = (double) x[t][k];
                g += xv * e2m1_f64((k & 1) ? (gb >> 4) : (gb & 15u)) * gsc;
                u += xv * e2m1_f64((k & 1) ? (ub >> 4) : (ub & 15u)) * usc;
            }
            h[(size_t) r] = swiglu_f64(glu, g * tail[0], u * tail[1]);
        }
        for (int r = 0; r < H; ++r) {
            double acc = 0.0;
            for (int k = 0; k < F; ++k) {
                const uint8_t db = dw[(size_t) r * (F / 2) + (k >> 1)];
                const double dsc = e4m3fn_f64(ds[(size_t) r * (F / 16) + (k >> 4)], true);
                acc += h[(size_t) k] * e2m1_f64((k & 1) ? (db >> 4) : (db & 15u)) * dsc;
            }
            out_ref[(size_t) t * (size_t) H + (size_t) r] = acc * tail[2];
        }
    }
}

void test_type47_parity_and_bitexact() {
    if (!kc::cpu_avx2_ok()) {
        std::printf("  AVX2 unavailable; skipping AVX2 direct kernel check\n");
        return;
    }
    const kc::SwiGlu glu{};
    // Include odd n_g16 (48x48 -> 3 groups of 16) to exercise dot_g16_nv_fma tail + standard 128x64.
    for (const auto [H, F] : std::vector<std::pair<int, int>>{{48, 48}, {128, 64}}) {
        const auto blob = make_split_blob(H, F, (uint32_t) (H * 31 + F), 0.125f, 0.25f, 0.0625f);
        std::mt19937 rng(777 + H);
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<std::vector<float>> xs(8, std::vector<float>((size_t) H));
        const float* xp[8];
        for (int t = 0; t < 8; ++t) {
            for (float& v : xs[(size_t) t]) v = nd(rng);
            xp[t] = xs[(size_t) t].data();
        }
        // Precompute M==1 reference per token to verify batch-size bit-invariance across M=1..8.
        std::vector<std::vector<float>> m1_out(8, std::vector<float>((size_t) H, 0.0f));
        for (int t = 0; t < 8; ++t) {
            float* op = m1_out[(size_t) t].data();
            kc::nvfp4_split_f32_256_expert(blob.data(), H, F, glu, &xp[t], 1, &op);
        }
        bool all_m_ok = true, all_bitexact = true, all_batch_inv = true;
        for (int M = 1; M <= 8; ++M) {
            std::vector<double> ref;
            split_oracle_f64(blob.data(), H, F, glu, xp, M, ref);
            std::vector<float> fused((size_t) M * H, 0.0f), split((size_t) M * H, 0.0f), chunked((size_t) M * H, 0.0f);
            std::vector<float> hbuf((size_t) M * F, 0.0f), hchk((size_t) M * F, 0.0f);
            float *fp[8], *sp[8], *cp[8], *hp[8], *hcp[8];
            const float *chp[8], *chcp[8];
            for (int t = 0; t < M; ++t) {
                fp[t] = fused.data() + (size_t) t * H;
                sp[t] = split.data() + (size_t) t * H;
                cp[t] = chunked.data() + (size_t) t * H;
                hp[t] = hbuf.data() + (size_t) t * F;
                chp[t] = hp[t];
                hcp[t] = hchk.data() + (size_t) t * F;
                chcp[t] = hcp[t];
            }
            kc::nvfp4_split_f32_256_expert(blob.data(), H, F, glu, xp, M, fp);
            kc::nvfp4_split_f32_256_gu_swiglu(blob.data(), H, F, glu, xp, M, hp);
            kc::nvfp4_split_f32_256_down(blob.data(), H, F, chp, M, sp);
            // Arbitrary odd row-range chunks matching ExpertPool work-stealing slices.
            kc::nvfp4_split_f32_256_gu_rows(blob.data(), H, F, glu, xp, M, hcp, 0, 13);
            kc::nvfp4_split_f32_256_gu_rows(blob.data(), H, F, glu, xp, M, hcp, 13, 37);
            kc::nvfp4_split_f32_256_gu_rows(blob.data(), H, F, glu, xp, M, hcp, 37, F);
            kc::nvfp4_split_f32_256_down_rows(blob.data(), H, F, chcp, M, cp, 0, 17);
            kc::nvfp4_split_f32_256_down_rows(blob.data(), H, F, chcp, M, cp, 17, H);

            if (rel_err(fused, ref) > 1e-5) all_m_ok = false;
            if (std::memcmp(fused.data(), split.data(), fused.size() * 4) != 0) all_bitexact = false;
            if (std::memcmp(fused.data(), chunked.data(), fused.size() * 4) != 0) all_bitexact = false;
            for (int t = 0; t < M; ++t)
                if (std::memcmp(fp[t], m1_out[(size_t) t].data(), (size_t) H * 4) != 0) all_batch_inv = false;
        }
        check(all_m_ok, "Type-47 " + std::to_string(H) + "x" + std::to_string(F) + " M=1..8 FP64 oracle parity (<1e-5, signed E4M3FN + NaN->0)");
        check(all_bitexact, "Type-47 " + std::to_string(H) + "x" + std::to_string(F) + " split vs fused vs row-chunked 0.000e+00 bit-exact");
        check(all_batch_inv, "Type-47 " + std::to_string(H) + "x" + std::to_string(F) + " batch-size invariance M=1 vs M=2..8 bit-exact");
    }

    // Scalar fallback parity against FP64 oracle (also exercises Arm64/non-AVX2 path).
    {
        const int H = 48, F = 48;
        const auto blob = make_split_blob(H, F, 991, 0.2f, 0.3f, 0.1f);
        std::vector<float> x(H);
        for (int i = 0; i < H; ++i) x[(size_t) i] = 0.25f * std::sin((float) i * 0.7f);
        const float* xp = x.data();
        std::vector<double> ref;
        split_oracle_f64(blob.data(), H, F, glu, &xp, 1, ref);
        const size_t pc = (size_t) H * F / 2, ps = pc / 8;
        float tail[4] = {};
        std::memcpy(tail, blob.data() + 3 * pc + 3 * ps, 16);
        std::vector<float> h(F), got(H);
        for (int r = 0; r < F; ++r) {
            const float g = kc::nvfp4_f32_scalar_dot(true, blob.data() + pc + (size_t) r * (H / 2),
                                                     blob.data() + 3 * pc + ps + (size_t) r * (H / 16), H, x.data()) * tail[0];
            const float u = kc::nvfp4_f32_scalar_dot(true, blob.data() + 2 * pc + (size_t) r * (H / 2),
                                                     blob.data() + 3 * pc + 2 * ps + (size_t) r * (H / 16), H, x.data()) * tail[1];
            h[(size_t) r] = kc::swiglu(glu, g, u);
        }
        for (int r = 0; r < H; ++r)
            got[(size_t) r] = kc::nvfp4_f32_scalar_dot(true, blob.data() + (size_t) r * (F / 2),
                                                       blob.data() + 3 * pc + (size_t) r * (F / 16), F, h.data()) * tail[2];
        check(rel_err(got, ref) < 1e-5, "Type-47 portable scalar FP32 fallback matches FP64 oracle (<1e-5)");
    }
}

void test_type40_f32_and_native_dispatch() {
    // Verify native_fmt(40, 40) preserves default Q8_0 for existing tests, and native_fmt_set_nvfp4_act switches to F32.
    const int H = 128, F = 64;
    kc::NativeFmt f;
    std::string err;
    check(kc::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, H, F, f, err) && f.gu_act == GGML_TYPE_Q8_0 &&
              f.d_act == GGML_TYPE_Q8_0,
          "Type-40 direct native_fmt keeps Q8_0 default for upstream test parity");
    kc::native_fmt_set_nvfp4_act(f, false);
    check(f.gu_act == kc::kNativeActF32 && f.d_act == kc::kNativeActF32 && f.act_bytes == (size_t) H * 4 &&
              f.h_bytes == (size_t) F * 4 && !f.lossy_q8,
          "Type-40 native_fmt_set_nvfp4_act(false) enables lossless FP32 activations");

    std::vector<uint8_t> blob(f.bytes, 0);
    std::mt19937 rng(4040);
    static constexpr uint8_t kUsc[] = {0x38, 0x30, 0x40, 0x01, 0x07, 0x00, 0x7F, 0xB8, 0xFF}; // bit7 ignored, 0x7F/0xFF->0
    auto fill_mat = [&](size_t off, int rows, int cols) {
        const int nb = cols / 64;
        for (int r = 0; r < rows; ++r)
            for (int ib = 0; ib < nb; ++ib) {
                uint8_t* blk = blob.data() + off + ((size_t) r * nb + ib) * 36;
                for (int s = 0; s < 4; ++s) blk[s] = kUsc[rng() % (sizeof(kUsc) / sizeof(kUsc[0]))];
                for (int j = 0; j < 32; ++j) blk[4 + j] = (uint8_t) (rng() & 0xFFu);
            }
    };
    fill_mat(0, F, H);
    fill_mat(f.up_off, F, H);
    fill_mat(f.down_off, H, F);
    const float tail[4] = {0.2f, 0.15f, 0.1f, 0.0f};
    std::memcpy(blob.data() + f.bytes - f.tail, tail, 16);

    std::normal_distribution<float> nd(0.0f, 0.9f);
    std::vector<std::vector<float>> xs(8, std::vector<float>((size_t) H));
    const void* xp[8];
    const float* xfp[8];
    for (int t = 0; t < 8; ++t) {
        for (float& v : xs[(size_t) t]) v = nd(rng);
        xp[t] = xs[(size_t) t].data();
        xfp[t] = xs[(size_t) t].data();
    }
    const kc::SwiGlu glu{};
    auto ref_blk = [&](int M) {
        std::vector<double> out((size_t) M * H, 0.0);
        auto dot_b = [&](const uint8_t* row, int cols, const float* xv) {
            double acc = 0.0;
            for (int ib = 0; ib < cols / 64; ++ib) {
                const uint8_t* blk = row + (size_t) ib * 36;
                for (int s = 0; s < 4; ++s) {
                    const double d = e4m3fn_f64(blk[s] & 0x7Fu, false);
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t b = blk[4 + 8 * s + j];
                        acc += d * (e2m1_f64(b & 15u) * xv[ib * 64 + s * 16 + j] +
                                    e2m1_f64(b >> 4) * xv[ib * 64 + s * 16 + j + 8]);
                    }
                }
            }
            return acc;
        };
        std::vector<double> h(F);
        for (int t = 0; t < M; ++t) {
            for (int r = 0; r < F; ++r) {
                const double g = dot_b(blob.data() + (size_t) r * f.gu_row, H, xfp[t]) * tail[0];
                const double u = dot_b(blob.data() + f.up_off + (size_t) r * f.up_row, H, xfp[t]) * tail[1];
                h[(size_t) r] = swiglu_f64(glu, g, u);
            }
            for (int r = 0; r < H; ++r) {
                std::vector<float> hf(F);
                for (int i = 0; i < F; ++i) hf[(size_t) i] = (float) h[(size_t) i];
                out[(size_t) t * H + r] = dot_b(blob.data() + f.down_off + (size_t) r * f.d_row, F, hf.data()) * tail[2];
            }
        }
        return out;
    };
    bool blk_ok = true;
    for (int M : {1, 2, 3, 4, 5, 8}) {
        std::vector<float> h((size_t) M * F), y((size_t) M * H);
        float *hp[8], *yp[8];
        const void* hvp[8];
        for (int t = 0; t < M; ++t) {
            hp[t] = h.data() + (size_t) t * F;
            hvp[t] = hp[t];
            yp[t] = y.data() + (size_t) t * H;
        }
        kc::native_gu_rows(f, blob.data(), xp, M, hp, 0, F);
        kc::native_down_rows(f, blob.data(), hvp, M, yp, 0, H);
        if (rel_err(y, ref_blk(M)) > 1e-5) blk_ok = false;
    }
    check(blk_ok, "Type-40 lossless FP32 native_gu_rows + native_down_rows matches FP64 oracle (<1e-5)");
}

void test_flagship_pool_and_layout() {
    kc::ExpertPool pool(4);
    for (const auto [H, F] : std::vector<std::pair<int, int>>{{2048, 512}, {3072, 1024}}) {
        kc::NativeFmt f;
        std::string err;
        const size_t pc = (size_t) H * (size_t) F / 2, ps = pc / 8;
        const size_t expect_bytes = (3 * pc + 3 * ps + 16 + 15) & ~(size_t) 15;
        const bool ok = kc::native_fmt(kc::kNativeTypeNvfp4Split, kc::kNativeTypeNvfp4Split, H, F, f, err);
        const double gu_share = (double) f.down_off / (double) (f.down_off + f.d_row * (size_t) f.n_embd);
        check(ok && f.gu_row == (size_t) H / 2 && f.d_row == (size_t) F / 2 && f.up_off == pc &&
                  f.down_off == 2 * pc && f.bytes == expect_bytes && f.tail == 16 &&
                  f.gu_act == kc::kNativeActF32 && f.d_act == kc::kNativeActF32 && std::fabs(gu_share - 2.0 / 3.0) < 1e-12,
              "native_fmt(47, 47, " + std::to_string(H) + ", " + std::to_string(F) + ") geometry & pool gu_share==2/3");

        const auto blob = make_split_blob(H, F, (uint32_t) (H + F), 0.05f, 0.05f, 0.05f);
        std::mt19937 rng(H * 7);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        constexpr int M = 4;
        std::vector<float> x((size_t) M * H), y_pool((size_t) M * H, 0.0f), y_direct((size_t) M * H, 0.0f);
        for (float& v : x) v = nd(rng);
        kc::ExpertJobMulti job{};
        job.blob = blob.data();
        job.nt = M;
        const float* xp[M];
        float* dp[M];
        for (int t = 0; t < M; ++t) {
            job.nact[t] = x.data() + (size_t) t * H;
            job.out[t] = y_pool.data() + (size_t) t * H;
            xp[t] = x.data() + (size_t) t * H;
            dp[t] = y_direct.data() + (size_t) t * H;
        }
        check(pool.start_split_multi_native(f, &job, 1), "ExpertPool starts Type-47 " + std::to_string(H) + "x" + std::to_string(F));
        pool.finish_split_multi_native();
        if (kc::cpu_avx2_ok()) {
            kc::nvfp4_split_f32_256_expert(blob.data(), H, F, kc::SwiGlu{}, xp, M, dp);
            check(std::memcmp(y_pool.data(), y_direct.data(), y_pool.size() * 4) == 0,
                  "ExpertPool Type-47 " + std::to_string(H) + "x" + std::to_string(F) + " M=4 bit-exact with nvfp4_split_f32_256_expert");
        }
    }

    // Verify v6 & v8 layout parsing accepts Type 47 and rejects mixed Type 47 / 40.
    kc::NativeFmt f47;
    std::string err;
    kc::native_fmt(47, 47, 2048, 512, f47, err);
    const std::string v6 = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total " +
                           std::to_string(2 * f47.bytes) + ")\n0 47 47 0 " + std::to_string(f47.bytes) + "\n";
    check(kc::expert_layout_load_text(v6, 1, 2, err, 2048, 512) && kc::expert_layout().fmt[0].gu_type == 47,
          "expert_layout_load_text v6 accepts Type-47 uniform layout");
    const std::string v8 = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 2, total " +
                           std::to_string(2 * f47.bytes) + ")\n0 47 47 0 " + std::to_string(f47.bytes) + " 47\n" +
                           "e 0 0 47 47 47 " + std::to_string(f47.bytes) + "\n" +
                           "e 0 1 47 47 47 " + std::to_string(f47.bytes) + "\n";
    check(kc::expert_layout_load_text(v8, 1, 2, err, 2048, 512) && kc::expert_layout().gu_type(0, 1) == 47,
          "expert_layout_load_text v8 accepts Type-47 per-expert layout");
    kc::NativeFmt bad;
    check(!kc::native_fmt(47, 40, 2048, 512, bad, err), "native_fmt rejects mixed Type-47 / Type-40");
}

void test_lossy_q8_outlier_bypass() {
    if (!kc::cpu_avx2_ok()) return;
    const int H = 256, F = 128;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<std::vector<float>> xs(6, std::vector<float>((size_t) H, 0.0f));
    for (float& v : xs[0]) v = nd(rng);                                           // normal -> bit 0 = 0
    for (float& v : xs[1]) v = 70.0f;                                             // amax > 64 -> bit 1 = 1
    for (float& v : xs[2]) v = nd(rng) * 0.5f;
    xs[2][17] = 20.0f;                                                            // amax > 12*rms -> bit 2 = 1
    for (float& v : xs[3]) v = nd(rng);
    xs[3][5] = std::numeric_limits<float>::quiet_NaN();                           // NaN -> bit 3 = 1
    for (float& v : xs[4]) v = nd(rng);
    xs[4][9] = std::numeric_limits<float>::infinity();                            // Inf -> bit 4 = 1
    // xs[5] is all zeros -> bit 5 = 0

    const float* xp[6] = {xs[0].data(), xs[1].data(), xs[2].data(), xs[3].data(), xs[4].data(), xs[5].data()};
    const uint32_t mask = kc::nvfp4_outlier_mask_f32(xp, 6, H);
    check(mask == 0x1Eu, "nvfp4_outlier_mask_f32 flags amax>64, amax>12*rms, NaN, Inf and clears normal/zero");

    // Type-47 lossy_q8=true: normal token uses Q8, finite outlier tokens match lossless FP32 at 0-ULP!
    const auto blob47 = make_split_blob(H, F, 555, 0.1f, 0.1f, 0.05f);
    const kc::SwiGlu glu{};
    const float* x4[4] = {xs[0].data(), xs[1].data(), xs[2].data(), xs[5].data()};
    std::vector<float> h_f32(4 * F), h_q8(4 * F), y_f32(4 * H), y_q8(4 * H);
    float *hf[4], *hq[4], *yf[4], *yq[4];
    const float *chf[4], *chq[4];
    for (int t = 0; t < 4; ++t) {
        hf[t] = h_f32.data() + t * F; chf[t] = hf[t];
        hq[t] = h_q8.data() + t * F;  chq[t] = hq[t];
        yf[t] = y_f32.data() + t * H;
        yq[t] = y_q8.data() + t * H;
    }
    kc::nvfp4_split_f32_256_gu_rows(blob47.data(), H, F, glu, x4, 4, hf, 0, F, false);
    kc::nvfp4_split_f32_256_gu_rows(blob47.data(), H, F, glu, x4, 4, hq, 0, F, true);
    const bool t0_q8_used = std::memcmp(hf[0], hq[0], (size_t) F * 4) != 0;
    std::vector<double> t0_ref((size_t) F);
    for (int i = 0; i < F; ++i) t0_ref[(size_t) i] = hf[0][i];
    std::vector<float> t0_got(hq[0], hq[0] + F);
    check(t0_q8_used && rel_err(t0_got, t0_ref) < 3e-2,
          "Type-47 lossy_q8=true runs Q8 on normal token within 3e-2 rel err");
    check(std::memcmp(hf[1], hq[1], (size_t) F * 4) == 0 && std::memcmp(hf[2], hq[2], (size_t) F * 4) == 0,
          "Type-47 lossy_q8=true outlier tokens (amax>64 & amax>12*rms) 0-ULP bit-exact with FP32");

    // Also verify down_rows outlier bypass directly on Type 47.
    kc::nvfp4_split_f32_256_down_rows(blob47.data(), H, F, chf, 4, yf, 0, H, false);
    kc::nvfp4_split_f32_256_down_rows(blob47.data(), H, F, chf, 4, yq, 0, H, true);
    const uint32_t hmask = kc::nvfp4_outlier_mask_f32(chf, 4, F);
    bool down_bypass_ok = true;
    for (int t = 0; t < 4; ++t)
        if ((hmask >> t) & 1u)
            down_bypass_ok = down_bypass_ok && (std::memcmp(yf[t], yq[t], (size_t) H * 4) == 0);
    check(hmask != 0u && down_bypass_ok, "Type-47 down_rows lossy_q8=true outlier bypass 0-ULP bit-exact");

    // Type-40 lossy_q8=true with FP32 input: normal token uses Q8_0, outlier tokens 0-ULP bit-exact with FP32!
    kc::NativeFmt f40;
    std::string err;
    kc::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, H, F, f40, err);
    kc::native_fmt_set_nvfp4_act(f40, true);
    std::vector<uint8_t> blob40(f40.bytes, 0);
    for (size_t i = 0; i < f40.bytes - 16; ++i) blob40[i] = (uint8_t) (rng() & 0x7Eu);
    const float tail40[4] = {0.1f, 0.1f, 0.05f, 0.0f};
    std::memcpy(blob40.data() + f40.bytes - 16, tail40, 16);
    std::vector<float> b_f32(4 * F), b_q8(4 * F);
    float *bf[4], *bq[4];
    for (int t = 0; t < 4; ++t) { bf[t] = b_f32.data() + t * F; bq[t] = b_q8.data() + t * F; }
    kc::nvfp4_blk_f32_256_gu_rows(blob40.data(), f40.gu_row, f40.up_off, H, tail40[0], tail40[1], glu, x4, 4, bf, 0, F, false);
    kc::nvfp4_blk_f32_256_gu_rows(blob40.data(), f40.gu_row, f40.up_off, H, tail40[0], tail40[1], glu, x4, 4, bq, 0, F, true);
    std::vector<double> b0_ref(bf[0], bf[0] + F);
    std::vector<float> b0_got(bq[0], bq[0] + F);
    check(std::memcmp(bf[0], bq[0], (size_t) F * 4) != 0 && rel_err(b0_got, b0_ref) < 3e-2,
          "Type-40 lossy_q8=true runs Q8_0 on normal token within 3e-2 rel err");
    check(std::memcmp(bf[1], bq[1], (size_t) F * 4) == 0 && std::memcmp(bf[2], bq[2], (size_t) F * 4) == 0,
          "Type-40 lossy_q8=true outlier tokens (amax>64 & amax>12*rms) 0-ULP bit-exact with FP32");
}

}  // namespace

int main() {
    std::printf("nvfp4_f32_avx2_test\n");
    test_type47_parity_and_bitexact();
    test_type40_f32_and_native_dispatch();
    test_flagship_pool_and_layout();
    test_lossy_q8_outlier_bypass();
    std::printf(g_fail ? "nvfp4_f32_avx2_test: %d FAILED\n" : "nvfp4_f32_avx2_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
