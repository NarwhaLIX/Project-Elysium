// src/kernels/cpu/certified_q8_vhead_avx2.cpp - Portable AVX2 CPU kernels for CertifiedQ8LmHead (0 B GPU VRAM).
// Matches GPU certified_q8_vhead_kernels.cu (Block-64 symmetric INT8 + FP16-ceil err_l2 + P0-06 FP32 fallback +
// mask64 tile early-out + Cauchy-Schwarz/Higham certificate). Zero static constructors, zero EVEX, zero OS macros.
#include "basalt/kernels/certified_q8_vhead.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

constexpr int kBlockQ8 = 64;
constexpr float kUf32 = 5.9604644775390625e-8f;   // 2^-24
constexpr float kInf = std::numeric_limits<float>::infinity();

inline float bf16_to_f32(uint16_t raw) noexcept {
    const uint32_t u = (uint32_t) raw << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float rn_bf16(float x) noexcept {
    if (!std::isfinite(x)) return x;
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0u) {
        if (m == 0u) { float z = 0.0f; std::memcpy(&z, &s, 4); return z; }
        const float v = (float) m * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    const uint32_t u = s | (e == 31u ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline uint16_t f32_to_fp16_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) return (uint16_t) (sign | 0x7C00u | ((absx > 0x7F800000u) ? 0x0200u : 0u));
    if (absx >= 0x477FE000u) return (uint16_t) (sign | 0x7BFFu);
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t) sign;
        const int shift = 113 - (int) (absx >> 23);
        const uint32_t mant = 0x800000u | (absx & 0x7FFFFFu), half_bit = 1u << (shift + 12);
        const uint32_t rem = mant & ((half_bit << 1) - 1u);
        uint32_t q = mant >> (shift + 13);
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return (uint16_t) (sign | q);
    }
    const uint32_t e = ((absx >> 23) - 112u) << 10, m = absx & 0x7FFFFFu;
    return (uint16_t) (sign | (e + ((m + 0x0FFFu + ((m >> 13) & 1u)) >> 13)));
}

inline uint16_t f32_to_fp16_ru(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    if (!std::isfinite(x) || x >= 65504.0f) return 0x7BFFu;
    uint16_t h = f32_to_fp16_rn(x);
    if (fp16_to_f32(h) < x && h < 0x7BFFu) ++h;
    return h;
}

inline bool mask64_allows(const uint64_t* mask64, int v) noexcept {
    if (!mask64) return true;
    const uint64_t w = mask64[v >> 6];
    return w != 0ULL && ((w >> (v & 63)) & 1ULL) != 0ULL;
}

template <typename Fn>
void run_pool_jobs(ExpertPool* pool, int n_jobs, Fn&& fn) {
    if (n_jobs <= 0) return;
    if (!pool || pool->workers() <= 1 || n_jobs == 1) {
        for (int j = 0; j < n_jobs; ++j) fn(j);
        return;
    }
    struct Ctx {
        Fn* f;
        std::vector<std::atomic<uint8_t>> done;
        Ctx(Fn* fn_in, int n) : f(fn_in), done((size_t) n) {
            for (int i = 0; i < n; ++i) done[(size_t) i].store(0, std::memory_order_relaxed);
        }
    } ctx{&fn, n_jobs};
    auto tramp = [](void* p, int job, int, const std::atomic<bool>& stop) {
        auto* c = static_cast<Ctx*>(p);
        if (stop.load(std::memory_order_relaxed)) return;
        (*c->f)(job);
        c->done[(size_t) job].store(1, std::memory_order_release);
    };
    pool->idle_start(tramp, &ctx, n_jobs);
    if (!pool->idle_finish(&ctx))
        for (int j = 0; j < n_jobs; ++j)
            if (ctx.done[(size_t) j].load(std::memory_order_acquire) == 0) fn(j);
}

#if defined(__AVX2__)

inline float hsum8(__m256 v) noexcept {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline __m256 load8_bf16(const uint16_t* p) noexcept {
    alignas(16) uint16_t tmp[8];
    std::memcpy(tmp, p, 16);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(tmp))), 16));
}

inline __m256 load8_i8_f32(const int8_t* p) noexcept {
    alignas(16) int8_t tmp[16]{};
    std::memcpy(tmp, p, 8);
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(tmp))));
}

float dot_bf16_f32(const uint16_t* w, const float* x, int H) noexcept {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= H; i += 16) {
        a0 = _mm256_fmadd_ps(load8_bf16(w + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(load8_bf16(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 8 <= H; i += 8) a0 = _mm256_fmadd_ps(load8_bf16(w + i), _mm256_loadu_ps(x + i), a0);
    float s = hsum8(_mm256_add_ps(a0, a1));
    for (; i < H; ++i) s = std::fmaf(bf16_to_f32(w[i]), x[i], s);
    return s;
}

float dot_q8_blk64(const int8_t* q, const float* x, int len) noexcept {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        a0 = _mm256_fmadd_ps(load8_i8_f32(q + i), _mm256_loadu_ps(x + i), a0);
        a1 = _mm256_fmadd_ps(load8_i8_f32(q + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 8 <= len; i += 8) a0 = _mm256_fmadd_ps(load8_i8_f32(q + i), _mm256_loadu_ps(x + i), a0);
    float s = hsum8(_mm256_add_ps(a0, a1));
    for (; i < len; ++i) s = std::fmaf((float) q[i], x[i], s);
    return s;
}

#else

float dot_bf16_f32(const uint16_t* w, const float* x, int H) noexcept {
    float s = 0.0f;
    for (int i = 0; i < H; ++i) s = std::fmaf(bf16_to_f32(w[i]), x[i], s);
    return s;
}

float dot_q8_blk64(const int8_t* q, const float* x, int len) noexcept {
    float s = 0.0f;
    for (int i = 0; i < len; ++i) s = std::fmaf((float) q[i], x[i], s);
    return s;
}

#endif

void prepare_x(const float* x_f32, int M, int H, bool round_x_bf16, std::vector<float>& xb) {
    xb.resize((size_t) M * (size_t) H);
    if (!round_x_bf16) { std::memcpy(xb.data(), x_f32, xb.size() * sizeof(float)); return; }
    for (size_t i = 0; i < xb.size(); ++i) xb[i] = rn_bf16(x_f32[i]);
}

}  // namespace

void certified_q8_quantize_tail_cpu(ExpertPool* pool, const uint16_t* w_bf16_tail, int V_tail, int H, int8_t* w_q8,
                                    uint16_t* w_scale_fp16, float* err_l2_f32, uint16_t* err_l2_fp16,
                                    bool& err_l2_use_fp32) {
    err_l2_use_fp32 = false;
    if (!w_bf16_tail || !w_q8 || !w_scale_fp16 || V_tail <= 0 || H <= 0) return;
    const int nb = (H + kBlockQ8 - 1) / kBlockQ8;
    const double fp_slack = (double) (H + 8) * (double) kUf32, res_mul = 1.0 + std::max(1e-5, fp_slack);
    std::atomic<int> overflow{0};
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && V_tail >= 32) ? std::min(V_tail / 16, workers * 4) : 1;

    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int r0 = (int) ((int64_t) V_tail * j / n_jobs), r1 = (int) ((int64_t) V_tail * (j + 1) / n_jobs);
        for (int r = r0; r < r1; ++r) {
            const uint16_t* wrow = w_bf16_tail + (size_t) r * (size_t) H;
            int8_t* qrow = w_q8 + (size_t) r * (size_t) H;
            for (int b = 0; b < nb; ++b) {
                const int c0 = b * kBlockQ8, c1 = std::min(H, c0 + kBlockQ8);
                bool blk_bad = false;
                float amax = 0.0f, wf[kBlockQ8];
                for (int c = c0; c < c1; ++c) {
                    const float wv = bf16_to_f32(wrow[c]);
                    wf[c - c0] = wv;
                    if (!std::isfinite(wv)) blk_bad = true; else amax = std::max(amax, std::fabs(wv));
                }
                const uint16_t s_h = f32_to_fp16_rn((!blk_bad && amax > 0.0f) ? std::min(amax / 127.0f, 65504.0f) : 0.0f);
                const float s = fp16_to_f32(s_h), inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
                double res_sq = 0.0, w_sq = 0.0;
                for (int i = 0; i < c1 - c0; ++i) {
                    const float wv = wf[i];
                    const int8_t qv = (s > 0.0f && std::isfinite(wv)) ? (int8_t) std::clamp(std::nearbyintf(wv * inv_s), -127.0f, 127.0f) : 0;
                    qrow[c0 + i] = qv;
                    const double d = (double) wv - (double) qv * (double) s;
                    res_sq += d * d;
                    w_sq += (double) wv * (double) wv;
                }
                const size_t wid = (size_t) r * (size_t) nb + (size_t) b;
                w_scale_fp16[wid] = s_h;
                const double err_d = (blk_bad || !std::isfinite(res_sq) || !std::isfinite(w_sq))
                                         ? (double) kInf : (std::sqrt(res_sq) * res_mul + fp_slack * std::sqrt(w_sq));
                const float err_f = std::isfinite((float) err_d) ? std::nextafterf((float) err_d, kInf) : kInf;
                if (err_l2_f32) err_l2_f32[wid] = err_f;
                if (!std::isfinite(err_f) || err_f > 65504.0f) {
                    overflow.store(1, std::memory_order_relaxed);
                    if (err_l2_fp16) err_l2_fp16[wid] = 0x7BFFu;
                } else if (err_l2_fp16) {
                    err_l2_fp16[wid] = f32_to_fp16_ru(err_f);
                }
            }
        }
    });
    err_l2_use_fp32 = (overflow.load(std::memory_order_relaxed) != 0);
}

void certified_q8_hot_bf16_gemm_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_hot_bf16, int M, int V_hot,
                                    int H, float* out_f32, int out_stride, bool round_x_bf16, const uint64_t* mask64) {
    if (!x_f32 || !w_hot_bf16 || !out_f32 || M <= 0 || V_hot <= 0 || H <= 0) return;
    const int ld = out_stride > 0 ? out_stride : V_hot;
    std::vector<float> xb;
    prepare_x(x_f32, M, H, round_x_bf16, xb);
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && V_hot >= 64) ? std::min(V_hot / 32, workers * 4) : 1;

    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int v0 = (int) ((int64_t) V_hot * j / n_jobs), v1 = (int) ((int64_t) V_hot * (j + 1) / n_jobs);
        for (int v = v0; v < v1; ++v) {
            if (mask64 && !mask64_allows(mask64, v)) {
                for (int m = 0; m < M; ++m) out_f32[(size_t) m * (size_t) ld + (size_t) v] = -kInf;
                continue;
            }
            const uint16_t* wrow = w_hot_bf16 + (size_t) v * (size_t) H;
            for (int m = 0; m < M; ++m)
                out_f32[(size_t) m * (size_t) ld + (size_t) v] = dot_bf16_f32(wrow, xb.data() + (size_t) m * (size_t) H, H);
        }
    });
}

void certified_q8_tail_q8_gemm_cpu(ExpertPool* pool, const float* x_f32, const int8_t* w_q8,
                                   const uint16_t* w_scale_fp16, const void* err_l2, bool err_l2_fp32, int M, int V_hot,
                                   int V_tail, int H, float* out_f32, float* eps_out_f32, bool round_x_bf16,
                                   const uint64_t* mask64) {
    if (!x_f32 || !w_q8 || !w_scale_fp16 || !err_l2 || !out_f32 || M <= 0 || V_tail <= 0 || H <= 0) return;
    const int nb = (H + kBlockQ8 - 1) / kBlockQ8, V = V_hot + V_tail;
    std::vector<float> xb;
    prepare_x(x_f32, M, H, round_x_bf16, xb);

    std::vector<float> x_blk_l2((size_t) M * (size_t) nb, 0.0f);
    for (int m = 0; m < M; ++m) {
        const float* xm = xb.data() + (size_t) m * (size_t) H;
        for (int b = 0; b < nb; ++b) {
            const int c0 = b * kBlockQ8, c1 = std::min(H, c0 + kBlockQ8);
            double sq = 0.0;
            bool bad = false;
            for (int c = c0; c < c1; ++c) {
                if (!std::isfinite(xm[c])) { bad = true; break; }
                sq += (double) xm[c] * (double) xm[c];
            }
            x_blk_l2[(size_t) m * (size_t) nb + (size_t) b] = (bad || !std::isfinite(sq)) ? kInf : (float) std::sqrt(sq);
        }
    }

    const auto* e_f32 = err_l2_fp32 ? static_cast<const float*>(err_l2) : nullptr;
    const auto* e_f16 = !err_l2_fp32 ? static_cast<const uint16_t*>(err_l2) : nullptr;
    const float higham_mul = 1.0f + (float) (nb + 2) * kUf32;
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && V_tail >= 64) ? std::min(V_tail / 32, workers * 4) : 1;

    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int r0 = (int) ((int64_t) V_tail * j / n_jobs), r1 = (int) ((int64_t) V_tail * (j + 1) / n_jobs);
        std::vector<float> acc((size_t) M, 0.0f), err_sum((size_t) M, 0.0f);
        for (int r = r0; r < r1; ) {
            const int v = V_hot + r;
            if (mask64 && ((v & 63) == 0) && mask64[v >> 6] == 0ULL) {
                const int r_end = std::min(r1, r + 64);
                for (int rr = r; rr < r_end; ++rr)
                    for (int m = 0; m < M; ++m) {
                        out_f32[(size_t) m * (size_t) V + (size_t) (V_hot + rr)] = -kInf;
                        if (eps_out_f32) eps_out_f32[(size_t) m * (size_t) V_tail + (size_t) rr] = 0.0f;
                    }
                r = r_end;
                continue;
            }
            if (mask64 && !mask64_allows(mask64, v)) {
                for (int m = 0; m < M; ++m) {
                    out_f32[(size_t) m * (size_t) V + (size_t) v] = -kInf;
                    if (eps_out_f32) eps_out_f32[(size_t) m * (size_t) V_tail + (size_t) r] = 0.0f;
                }
                ++r;
                continue;
            }
            std::fill(acc.begin(), acc.end(), 0.0f);
            std::fill(err_sum.begin(), err_sum.end(), 0.0f);
            const int8_t* qrow = w_q8 + (size_t) r * (size_t) H;
            const uint16_t* srow = w_scale_fp16 + (size_t) r * (size_t) nb;
            const float* er32 = e_f32 ? (e_f32 + (size_t) r * (size_t) nb) : nullptr;
            const uint16_t* er16 = e_f16 ? (e_f16 + (size_t) r * (size_t) nb) : nullptr;
            for (int b = 0; b < nb; ++b) {
                const int c0 = b * kBlockQ8, len = std::min(kBlockQ8, H - c0);
                const float sc = fp16_to_f32(srow[b]), e_blk = err_l2_fp32 ? er32[b] : fp16_to_f32(er16[b]);
                for (int m = 0; m < M; ++m) {
                    const float bd = dot_q8_blk64(qrow + c0, xb.data() + (size_t) m * (size_t) H + c0, len);
                    acc[(size_t) m] = std::fmaf(sc, bd, acc[(size_t) m]);
                    const float xl = x_blk_l2[(size_t) m * (size_t) nb + (size_t) b];
                    if (!std::isfinite(e_blk) || !std::isfinite(xl)) err_sum[(size_t) m] = kInf;
                    else if (e_blk > 0.0f && xl > 0.0f) err_sum[(size_t) m] = std::fmaf(e_blk, xl, err_sum[(size_t) m]);
                }
            }
            for (int m = 0; m < M; ++m) {
                const float s = acc[(size_t) m];
                out_f32[(size_t) m * (size_t) V + (size_t) v] = s;
                if (eps_out_f32)
                    eps_out_f32[(size_t) m * (size_t) V_tail + (size_t) r] =
                        err_sum[(size_t) m] * higham_mul + std::fabs(s) * kUf32 + 1e-5f;
            }
            ++r;
        }
    });
}

void certified_q8_rescore_rows_bf16_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_bf16,
                                        const int32_t* row_ids, int M, int n_rows, int H, float* out_f32,
                                        bool round_x_bf16) {
    if (!x_f32 || !w_bf16 || !row_ids || !out_f32 || M <= 0 || n_rows <= 0 || H <= 0) return;
    std::vector<float> xb;
    prepare_x(x_f32, M, H, round_x_bf16, xb);
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && n_rows >= 32) ? std::min(n_rows / 16, workers * 4) : 1;

    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int i0 = (int) ((int64_t) n_rows * j / n_jobs), i1 = (int) ((int64_t) n_rows * (j + 1) / n_jobs);
        for (int i = i0; i < i1; ++i) {
            const uint16_t* wrow = w_bf16 + (size_t) row_ids[i] * (size_t) H;
            for (int m = 0; m < M; ++m)
                out_f32[(size_t) m * (size_t) n_rows + (size_t) i] = dot_bf16_f32(wrow, xb.data() + (size_t) m * (size_t) H, H);
        }
    });
}

void certified_q8_score_draft_logits_1d_cpu(ExpertPool* pool, const float* x_f32, const uint16_t* w_bf16,
                                            const int32_t* tok_ids, int n_tok, int H, float* out_f32,
                                            bool round_x_bf16, float logits_scaling) {
    if (!x_f32 || !w_bf16 || !tok_ids || !out_f32 || n_tok <= 0 || H <= 0) return;
    std::vector<float> xb;
    prepare_x(x_f32, 1, H, round_x_bf16, xb);
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && n_tok >= 32) ? std::min(n_tok / 16, workers * 4) : 1;

    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int i0 = (int) ((int64_t) n_tok * j / n_jobs), i1 = (int) ((int64_t) n_tok * (j + 1) / n_jobs);
        for (int i = i0; i < i1; ++i) {
            const float s = dot_bf16_f32(w_bf16 + (size_t) tok_ids[i] * (size_t) H, xb.data(), H);
            float y = round_x_bf16 ? rn_bf16(s) : s;
            if (logits_scaling != 1.0f && logits_scaling > 0.0f) y /= logits_scaling;
            out_f32[i] = y;
        }
    });
}

}  // namespace basalt::kernels::cpu
