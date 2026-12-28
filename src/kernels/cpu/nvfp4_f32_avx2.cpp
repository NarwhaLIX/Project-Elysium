// src/kernels/cpu/nvfp4_f32_avx2.cpp - lossless FP32 AVX2 kernels for NVFP4_SPLIT (type 47) and GGML NVFP4 (type 40),
// plus opt-in Q8 activation quantization with per-token outlier bypass to exact FP32.
// Zero static constructors: both scale LUTs are constexpr structs so check_isa_isolation.py passes cleanly.
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/ggml/ggml.h"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace basalt::kernels::cpu {
namespace {

// Signed E4M3FN pre-halved LUT (256 entries, bit 7 = sign, 0x7F/0xFF -> 0.0f) for 2x-scaled E2M1 nibbles.
struct E4m3HalfLut {
    float v[256];
    constexpr E4m3HalfLut() : v{} {
        for (uint32_t c = 0; c < 256u; ++c) {
            const uint32_t e = (c >> 3) & 15u, m = c & 7u;
            const float h = (e == 15u && m == 7u) ? 0.0f
                          : (e == 0u ? (float) m * (1.0f / 1024.0f) : std::bit_cast<float>((uint32_t) (((e + 119u) << 23) | (m << 20))));
            v[c] = (c & 0x80u) ? -h : h;
        }
    }
};
constexpr E4m3HalfLut kE4m3Half{};

// Unsigned E4M3 pre-halved LUT (128 entries, bit 7 ignored, 0x00/0x7F -> 0.0f) for Type-40 block_nvfp4.
struct Ue4m3HalfLut {
    float v[128];
    constexpr Ue4m3HalfLut() : v{} {
        for (uint32_t x = 0; x < 128u; ++x) {
            const uint32_t e = x >> 3, m = x & 7u;
            v[x] = (x == 0u || x == 0x7Fu) ? 0.0f
                 : (e == 0u ? (float) m * (1.0f / 1024.0f) : std::bit_cast<float>((uint32_t) (((e + 119u) << 23) | (m << 20))));
        }
    }
};
constexpr Ue4m3HalfLut kUe4m3Half{};

constexpr int kMaxN = 16384, kMaxT = 8;

#if defined(__AVX2__)

struct alignas(64) DeintScratch { float xe[kMaxT][kMaxN / 2]; float xo[kMaxT][kMaxN / 2]; };
struct alignas(32) Q8Pair { int8_t q[32]; int32_t bias[8]; float d[8]; };
struct alignas(64) Q8SplitScratch { Q8Pair p[kMaxT][kMaxN / 32 + 1]; };
struct alignas(64) ExpertHScratch { float h[kMaxT][kMaxN]; };
struct alignas(64) Q80BlkScratch { uint8_t q[kMaxT][kMaxN / 32 * 34]; };

DeintScratch& deint_buf() { static thread_local DeintScratch b; return b; }
Q8SplitScratch& q8_split_buf() { static thread_local Q8SplitScratch b; return b; }
ExpertHScratch& expert_h_buf() { static thread_local ExpertHScratch b; return b; }
Q80BlkScratch& q80_blk_buf() { static thread_local Q80BlkScratch b; return b; }

inline __m128i lut_e2m1_2x() { return _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12); }
inline __m128i lut_e2m1_u8() { return _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); }

inline float hsum8(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline float swiglu_exact_f32(const SwiGlu& s, float g, float u) {
    if (s.gelu || s.gate_softcap > 0.f) return swiglu(s, g, u);
    if (s.limit > 0.f) { g = std::fmin(g, s.limit); u = std::fmax(std::fmin(u, s.limit), -s.limit); }
    return (g / (1.f + (float) std::exp(-(double) g))) * u;
}

template <typename Fn>
inline void dispatch_bm(int bm, Fn&& fn) {
    switch (bm) {
        case 1: fn(std::integral_constant<int, 1>{}); break; case 2: fn(std::integral_constant<int, 2>{}); break;
        case 3: fn(std::integral_constant<int, 3>{}); break; case 4: fn(std::integral_constant<int, 4>{}); break;
        case 5: fn(std::integral_constant<int, 5>{}); break; case 6: fn(std::integral_constant<int, 6>{}); break;
        case 7: fn(std::integral_constant<int, 7>{}); break; case 8: fn(std::integral_constant<int, 8>{}); break;
    }
}

inline void deinterleave_f32(const float* x, int n, float* xe, float* xo) {
    for (int i = 0; i < n; i += 16) {
        const __m256 a = _mm256_loadu_ps(x + i), b = _mm256_loadu_ps(x + i + 8);
        _mm256_store_ps(xe + (i >> 1), _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88)), 0xD8)));
        _mm256_store_ps(xo + (i >> 1), _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD)), 0xD8)));
    }
}

// 2-group (32 weights = 16B) and 1-group (16 weights = 8B) FMA helpers; identical rounding order across all M.
template <int BM>
inline void dot_g32_nv_fma(const uint8_t* br, const uint8_t* sr, int g, __m128i lut128, __m128i m4,
                           const DeintScratch& d, __m256* acc) {
    const __m128i raw = _mm_loadu_si128((const __m128i*) (br + (size_t) g * 8));
    const __m128i ev = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, m4)), od = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
    const __m256 we0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ev)), wo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(od));
    const __m256 we1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ev, 8))), wo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(od, 8)));
    const __m256 s0 = _mm256_set1_ps(kE4m3Half.v[sr[g]]), s1 = _mm256_set1_ps(kE4m3Half.v[sr[g + 1]]);
    const size_t xoff = (size_t) g * 8;
    for (int t = 0; t < BM; ++t) {
        acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(wo0, _mm256_load_ps(d.xo[t] + xoff), _mm256_mul_ps(we0, _mm256_load_ps(d.xe[t] + xoff))), s0, acc[t]);
        acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(wo1, _mm256_load_ps(d.xo[t] + xoff + 8), _mm256_mul_ps(we1, _mm256_load_ps(d.xe[t] + xoff + 8))), s1, acc[t]);
    }
}

template <int BM>
inline void dot_g16_nv_fma(const uint8_t* br, const uint8_t* sr, int g, __m128i lut128, __m128i m4,
                           const DeintScratch& d, __m256* acc) {
    const __m128i raw = _mm_loadl_epi64((const __m128i*) (br + (size_t) g * 8));
    const __m256 we0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut128, _mm_and_si128(raw, m4))));
    const __m256 wo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), m4))));
    const __m256 s0 = _mm256_set1_ps(kE4m3Half.v[sr[g]]);
    const size_t xoff = (size_t) g * 8;
    for (int t = 0; t < BM; ++t)
        acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(wo0, _mm256_load_ps(d.xo[t] + xoff), _mm256_mul_ps(we0, _mm256_load_ps(d.xe[t] + xoff))), s0, acc[t]);
}

// M==1 R-row register-blocked dot: R=4 for Down (a0..a3) and fused 2-row GU+SwiGLU (ga0,ga1,ua0,ua1).
template <int R>
inline void split_rows_m1(const uint8_t* const (&wr)[R], const uint8_t* const (&sr)[R], int n_g16,
                          const DeintScratch& d, float (&out)[R]) {
    const __m128i lut128 = lut_e2m1_2x(), m4 = _mm_set1_epi8(0x0F);
    __m256 a[R];
    for (int i = 0; i < R; ++i) a[i] = _mm256_setzero_ps();
    int g = 0;
    for (; g + 1 < n_g16; g += 2) {
        if ((g & 7) == 0 && g + 48 < n_g16)
            for (int i = 0; i < R; ++i) _mm_prefetch((const char*) (wr[i] + (size_t) g * 8 + 384), _MM_HINT_NTA);
        for (int i = 0; i < R; ++i) dot_g32_nv_fma<1>(wr[i], sr[i], g, lut128, m4, d, &a[i]);
    }
    if (g < n_g16) for (int i = 0; i < R; ++i) dot_g16_nv_fma<1>(wr[i], sr[i], g, lut128, m4, d, &a[i]);
    for (int i = 0; i < R; ++i) out[i] = hsum8(a[i]);
}

// Type-47 single-matrix tiled matvec for BM in [2..8]: 2-row tiled (<=8 accs) for BM<=4, 1-row tiled for BM in [5..8].
template <int BM>
void split_mat_multi(const uint8_t* w, const uint8_t* sc, int k, float scale, const DeintScratch& d,
                     float* const* out, int r0, int r1) {
    const int n_g16 = k >> 4; const size_t ws = (size_t) k >> 1, ss = (size_t) n_g16;
    const __m128i lut128 = lut_e2m1_2x(), m4 = _mm_set1_epi8(0x0F);
    int r = r0;
    if constexpr (BM <= 4) {
        for (; r + 2 <= r1; r += 2) {
            const uint8_t *w0 = w + (size_t) r * ws, *w1 = w0 + ws, *s0 = sc + (size_t) r * ss, *s1 = s0 + ss;
            __m256 a0[BM], a1[BM];
            for (int t = 0; t < BM; ++t) a0[t] = a1[t] = _mm256_setzero_ps();
            int g = 0;
            for (; g + 1 < n_g16; g += 2) {
                if ((g & 7) == 0 && g + 48 < n_g16) {
                    _mm_prefetch((const char*) (w0 + (size_t) g * 8 + 384), _MM_HINT_NTA);
                    _mm_prefetch((const char*) (w1 + (size_t) g * 8 + 384), _MM_HINT_NTA);
                }
                dot_g32_nv_fma<BM>(w0, s0, g, lut128, m4, d, a0); dot_g32_nv_fma<BM>(w1, s1, g, lut128, m4, d, a1);
            }
            if (g < n_g16) { dot_g16_nv_fma<BM>(w0, s0, g, lut128, m4, d, a0); dot_g16_nv_fma<BM>(w1, s1, g, lut128, m4, d, a1); }
            for (int t = 0; t < BM; ++t) { out[t][r] = hsum8(a0[t]) * scale; out[t][r + 1] = hsum8(a1[t]) * scale; }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t *w0 = w + (size_t) r * ws, *s0 = sc + (size_t) r * ss;
        __m256 a0[BM];
        for (int t = 0; t < BM; ++t) a0[t] = _mm256_setzero_ps();
        int g = 0;
        for (; g + 1 < n_g16; g += 2) {
            if ((g & 7) == 0 && g + 48 < n_g16) _mm_prefetch((const char*) (w0 + (size_t) g * 8 + 384), _MM_HINT_NTA);
            dot_g32_nv_fma<BM>(w0, s0, g, lut128, m4, d, a0);
        }
        if (g < n_g16) dot_g16_nv_fma<BM>(w0, s0, g, lut128, m4, d, a0);
        for (int t = 0; t < BM; ++t) out[t][r] = hsum8(a0[t]) * scale;
    }
}

void split_gu_f32_chunk(const uint8_t* gw, const uint8_t* uw, const uint8_t* gs, const uint8_t* us, int k, float sg,
                        float su, const SwiGlu& glu, const float* const* x, int bm, float* const* ff, int r0, int r1) {
    DeintScratch& d = deint_buf();
    for (int t = 0; t < bm; ++t) deinterleave_f32(x[t], k, d.xe[t], d.xo[t]);
    const int n_g16 = k >> 4; const size_t ws = (size_t) k >> 1, ss = (size_t) n_g16;
    if (bm == 1) {
        int r = r0;
        for (; r + 2 <= r1; r += 2) {
            const uint8_t* wr[4] = {gw + (size_t) r * ws, gw + (size_t) (r + 1) * ws, uw + (size_t) r * ws, uw + (size_t) (r + 1) * ws};
            const uint8_t* sr[4] = {gs + (size_t) r * ss, gs + (size_t) (r + 1) * ss, us + (size_t) r * ss, us + (size_t) (r + 1) * ss};
            float res[4]; split_rows_m1<4>(wr, sr, n_g16, d, res);
            ff[0][r] = swiglu_exact_f32(glu, res[0] * sg, res[2] * su); ff[0][r + 1] = swiglu_exact_f32(glu, res[1] * sg, res[3] * su);
        }
        if (r < r1) {
            const uint8_t *wr[2] = {gw + (size_t) r * ws, uw + (size_t) r * ws}, *sr[2] = {gs + (size_t) r * ss, us + (size_t) r * ss};
            float res[2]; split_rows_m1<2>(wr, sr, n_g16, d, res); ff[0][r] = swiglu_exact_f32(glu, res[0] * sg, res[1] * su);
        }
        return;
    }
    dispatch_bm(bm, [&](auto tag) {
        constexpr int BM = decltype(tag)::value, kTile = 64;
        float ub[BM][kTile]; float* up[BM];
        for (int t = 0; t < BM; ++t) up[t] = ub[t];
        for (int a = r0; a < r1; a += kTile) {
            const int b = std::min(a + kTile, r1);
            split_mat_multi<BM>(gw, gs, k, sg, d, ff, a, b);
            split_mat_multi<BM>(uw + (size_t) a * ws, us + (size_t) a * ss, k, su, d, up, 0, b - a);
            for (int t = 0; t < BM; ++t) for (int r = a; r < b; ++r) ff[t][r] = swiglu_exact_f32(glu, ff[t][r], ub[t][r - a]);
        }
    });
}

void split_down_f32_chunk(const uint8_t* dw, const uint8_t* ds, int k, float sd, const float* const* h, int bm,
                          float* const* out, int r0, int r1) {
    DeintScratch& d = deint_buf();
    for (int t = 0; t < bm; ++t) deinterleave_f32(h[t], k, d.xe[t], d.xo[t]);
    const int n_g16 = k >> 4; const size_t ws = (size_t) k >> 1, ss = (size_t) n_g16;
    if (bm == 1) {
        int r = r0;
        for (; r + 4 <= r1; r += 4) {
            const uint8_t* wr[4] = {dw + (size_t) r * ws, dw + (size_t) (r + 1) * ws, dw + (size_t) (r + 2) * ws, dw + (size_t) (r + 3) * ws};
            const uint8_t* sr[4] = {ds + (size_t) r * ss, ds + (size_t) (r + 1) * ss, ds + (size_t) (r + 2) * ss, ds + (size_t) (r + 3) * ss};
            float res[4]; split_rows_m1<4>(wr, sr, n_g16, d, res);
            for (int i = 0; i < 4; ++i) out[0][r + i] = res[i] * sd;
        }
        for (; r < r1; ++r) {
            const uint8_t* wr[1] = {dw + (size_t) r * ws}; const uint8_t* sr[1] = {ds + (size_t) r * ss};
            float res[1]; split_rows_m1<1>(wr, sr, n_g16, d, res); out[0][r] = res[0] * sd;
        }
        return;
    }
    dispatch_bm(bm, [&](auto tag) { split_mat_multi<decltype(tag)::value>(dw, ds, k, sd, d, out, r0, r1); });
}

// Per-16 symmetric INT8 quantizer with pre-seeded -12 * 4-sum biases for portable AVX2 +12-offset maddubs dot.
void prep_q8_split(const float* x, int k, Q8Pair* dst) {
    const int n_g16 = k >> 4, np = (n_g16 + 1) >> 1;
    auto q16 = [](const float* s, int8_t* q, int32_t* bias, float* d4) {
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(s[i]));
        const float d = amax / 127.0f, inv = d > 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 8; ++j) {
            q[j] = (int8_t) std::clamp((int) std::lrintf(s[2 * j] * inv), -127, 127);
            q[8 + j] = (int8_t) std::clamp((int) std::lrintf(s[2 * j + 1] * inv), -127, 127);
        }
        for (int c = 0; c < 4; ++c) { bias[c] = -12 * ((int32_t) q[4 * c] + q[4 * c + 1] + q[4 * c + 2] + q[4 * c + 3]); d4[c] = d; }
    };
    for (int ip = 0; ip < np; ++ip) {
        q16(x + (size_t) (2 * ip) * 16, dst[ip].q, dst[ip].bias, dst[ip].d);
        if (2 * ip + 1 < n_g16) q16(x + (size_t) (2 * ip + 1) * 16, dst[ip].q + 16, dst[ip].bias + 4, dst[ip].d + 4);
        else { std::memset(dst[ip].q + 16, 0, 16); std::memset(dst[ip].bias + 4, 0, 16); std::memset(dst[ip].d + 4, 0, 16); }
    }
}

void split_mat_q8(const uint8_t* w, const uint8_t* sc, int k, float scale, const Q8SplitScratch& qs, int nq,
                  float* const* out, int r0, int r1) {
    const int n_g16 = k >> 4, np = (n_g16 + 1) >> 1;
    const size_t ws = (size_t) k >> 1, ss = (size_t) n_g16;
    const __m128i lut_u = lut_e2m1_u8(), m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t *wr = w + (size_t) r * ws, *sr = sc + (size_t) r * ss;
        __m256 acc[kMaxT];
        for (int t = 0; t < nq; ++t) acc[t] = _mm256_setzero_ps();
        for (int ip = 0; ip < np; ++ip) {
            const int g = 2 * ip; const bool pair = g + 1 < n_g16;
            if ((g & 7) == 0 && g + 48 < n_g16) _mm_prefetch((const char*) (wr + (size_t) g * 8 + 384), _MM_HINT_NTA);
            const __m128i raw = pair ? _mm_loadu_si128((const __m128i*) (wr + (size_t) g * 8)) : _mm_loadl_epi64((const __m128i*) (wr + (size_t) g * 8));
            const __m128i ev = _mm_shuffle_epi8(lut_u, _mm_and_si128(raw, m4)), od = _mm_shuffle_epi8(lut_u, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
            const __m256i u256 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi64(ev, od)), pair ? _mm_unpackhi_epi64(ev, od) : _mm_setzero_si128(), 1);
            const __m256 s256 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(kE4m3Half.v[sr[g]])), _mm_set1_ps(pair ? kE4m3Half.v[sr[g + 1]] : 0.0f), 1);
            for (int t = 0; t < nq; ++t) {
                const Q8Pair& qp = qs.p[t][ip];
                const __m256i p32 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(u256, _mm256_load_si256((const __m256i*) qp.q)), ones), _mm256_load_si256((const __m256i*) qp.bias));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_mul_ps(_mm256_load_ps(qp.d), s256), acc[t]);
            }
        }
        for (int t = 0; t < nq; ++t) out[t][r] = hsum8(acc[t]) * scale;
    }
}

// Type-40 GGML block_nvfp4 (36B/64 vals: 4 UE4M3 scales + 32 split-half bytes) lossless FP32 matvec.
void blk_mat_f32(const uint8_t* w, size_t row_bytes, int n, float scale, const float* const* x, int bm,
                 float* const* out, int r0, int r1) {
    dispatch_bm(bm, [&](auto tag) {
        constexpr int BM = decltype(tag)::value;
        const int nb = n / 64; const __m128i lut128 = lut_e2m1_2x(), m4 = _mm_set1_epi8(0x0F);
        auto step_pair = [&](const uint8_t* qs16, const uint8_t* d2, int base, __m256* acc) {
            const __m128i raw = _mm_loadu_si128((const __m128i*) qs16);
            const __m128i lo = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, m4));
            const __m128i hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), m4));
            const __m256 w0l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), w0h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            const __m256 w1l = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)));
            const __m256 w1h = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)));
            const __m256 s0 = _mm256_set1_ps(kUe4m3Half.v[d2[0] & 0x7Fu]), s1 = _mm256_set1_ps(kUe4m3Half.v[d2[1] & 0x7Fu]);
            for (int t = 0; t < BM; ++t) {
                const float* xt = x[t] + base;
                acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(w0h, _mm256_loadu_ps(xt + 8), _mm256_mul_ps(w0l, _mm256_loadu_ps(xt))), s0, acc[t]);
                acc[t] = _mm256_fmadd_ps(_mm256_fmadd_ps(w1h, _mm256_loadu_ps(xt + 24), _mm256_mul_ps(w1l, _mm256_loadu_ps(xt + 16))), s1, acc[t]);
            }
        };
        for (int r = r0; r < r1; ++r) {
            const uint8_t* wr = w + (size_t) r * row_bytes;
            __m256 acc[BM];
            for (int t = 0; t < BM; ++t) acc[t] = _mm256_setzero_ps();
            for (int ib = 0; ib < nb; ++ib) {
                if ((ib & 1) == 0 && ib + 10 < nb) _mm_prefetch((const char*) (wr + (size_t) (ib + 10) * 36), _MM_HINT_NTA);
                const uint8_t* blk = wr + (size_t) ib * 36;
                step_pair(blk + 4, blk, ib * 64, acc); step_pair(blk + 20, blk + 2, ib * 64 + 32, acc);
            }
            for (int t = 0; t < BM; ++t) out[t][r] = hsum8(acc[t]) * scale;
        }
    });
}

void blk_gu_f32_chunk(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                      const float* const* x, int bm, float* const* ff, int r0, int r1) {
    constexpr int kTile = 64; float ub[kMaxT][kTile]; float* up[kMaxT];
    for (int t = 0; t < bm; ++t) up[t] = ub[t];
    for (int a = r0; a < r1; a += kTile) {
        const int b = std::min(a + kTile, r1);
        blk_mat_f32(blob, gu_row, n, sg, x, bm, ff, a, b);
        blk_mat_f32(blob + up_off + (size_t) a * gu_row, gu_row, n, su, x, bm, up, 0, b - a);
        for (int t = 0; t < bm; ++t) for (int r = a; r < b; ++r) ff[t][r] = swiglu_exact_f32(glu, ff[t][r], ub[t][r - a]);
    }
}

template <typename PrepQ8, typename RunQ8, typename RunF32>
void run_chunked(const float* const* x, float* const* out, int nt, int n, bool try_q8, PrepQ8&& prep_q8,
                 RunQ8&& run_q8, RunF32&& run_f32) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int bm = std::min(kMaxT, nt - t0);
        const uint32_t mask = try_q8 ? nvfp4_outlier_mask_f32(x + t0, bm, n) : ((1u << bm) - 1u);
        if (mask == ((1u << bm) - 1u)) { run_f32(x + t0, bm, out + t0); continue; }
        float* q_out[kMaxT]; int nq = 0;
        for (int t = 0; t < bm; ++t)
            if (!((mask >> t) & 1u)) { prep_q8(nq, x[t0 + t]); q_out[nq++] = out[t0 + t]; }
        if (nq > 0) run_q8(nq, q_out);
        for (int t = 0; t < bm; ++t)
            if ((mask >> t) & 1u) run_f32(x + t0 + t, 1, out + t0 + t);
    }
}

#endif  // defined(__AVX2__)
}  // namespace

uint32_t nvfp4_outlier_mask_f32(const float* const* x, int nt, int n) noexcept {
    uint32_t mask = 0u;
    for (int t = 0; t < std::min(nt, 32); ++t) {
        float amax = 0.0f; double s2 = 0.0; bool bad = false;
        for (int i = 0; i < n; ++i) {
            const float v = x[t][i];
            if (!std::isfinite(v)) { bad = true; break; }
            amax = std::max(amax, std::fabs(v)); s2 += (double) v * (double) v;
        }
        const double rms = n > 0 ? std::sqrt(s2 / (double) n) : 0.0;
        if (bad || !std::isfinite(amax) || !std::isfinite(s2) || amax > 64.0f || (double) amax > 12.0 * rms) mask |= (1u << t);
    }
    return mask;
}

#if defined(__AVX2__)

void nvfp4_split_f32_256_gu_rows(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* act,
                                 int nt, float* const* ff, int r0, int r1, bool lossy_q8) {
    if (nt <= 0 || r0 >= r1 || n_embd <= 0 || n_ff <= 0 || n_embd > kMaxN) return;
    const size_t pc = (size_t) n_embd * (size_t) n_ff / 2, ps = pc / 8;
    const uint8_t *gw = blob + pc, *uw = blob + 2 * pc, *gs = blob + 3 * pc + ps, *us = blob + 3 * pc + 2 * ps;
    float sg = 1.0f, su = 1.0f; std::memcpy(&sg, blob + 3 * pc + 3 * ps, 4); std::memcpy(&su, blob + 3 * pc + 3 * ps + 4, 4);
    Q8SplitScratch& qs = q8_split_buf();
    run_chunked(act, ff, nt, n_embd, lossy_q8,
                [&](int idx, const float* xt) { prep_q8_split(xt, n_embd, qs.p[idx]); },
                [&](int nq, float* const* qf) {
                    constexpr int kTile = 64; float ub[kMaxT][kTile]; float* up[kMaxT];
                    for (int t = 0; t < nq; ++t) up[t] = ub[t];
                    for (int a = r0; a < r1; a += kTile) {
                        const int b = std::min(a + kTile, r1);
                        split_mat_q8(gw, gs, n_embd, sg, qs, nq, qf, a, b);
                        split_mat_q8(uw + (size_t) a * ((size_t) n_embd >> 1), us + (size_t) a * ((size_t) n_embd >> 4), n_embd, su, qs, nq, up, 0, b - a);
                        for (int t = 0; t < nq; ++t) for (int r = a; r < b; ++r) qf[t][r] = swiglu_exact_f32(glu, qf[t][r], ub[t][r - a]);
                    }
                },
                [&](const float* const* xp, int bm, float* const* fp) { split_gu_f32_chunk(gw, uw, gs, us, n_embd, sg, su, glu, xp, bm, fp, r0, r1); });
}

void nvfp4_split_f32_256_down_rows(const uint8_t* blob, int n_embd, int n_ff, const float* const* h, int nt,
                                   float* const* out, int r0, int r1, bool lossy_q8) {
    if (nt <= 0 || r0 >= r1 || n_embd <= 0 || n_ff <= 0 || n_ff > kMaxN) return;
    const size_t pc = (size_t) n_embd * (size_t) n_ff / 2, ps = pc / 8;
    const uint8_t *dw = blob, *ds = blob + 3 * pc;
    float sd = 1.0f; std::memcpy(&sd, blob + 3 * pc + 3 * ps + 8, 4);
    Q8SplitScratch& qs = q8_split_buf();
    run_chunked(h, out, nt, n_ff, lossy_q8,
                [&](int idx, const float* ht) { prep_q8_split(ht, n_ff, qs.p[idx]); },
                [&](int nq, float* const* qo) { split_mat_q8(dw, ds, n_ff, sd, qs, nq, qo, r0, r1); },
                [&](const float* const* hp, int bm, float* const* op) { split_down_f32_chunk(dw, ds, n_ff, sd, hp, bm, op, r0, r1); });
}

void nvfp4_split_f32_256_gu_swiglu(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* x, int nt, float* const* h, bool lossy_q8) { nvfp4_split_f32_256_gu_rows(blob, n_embd, n_ff, glu, x, nt, h, 0, n_ff, lossy_q8); }
void nvfp4_split_f32_256_down(const uint8_t* blob, int n_embd, int n_ff, const float* const* h, int nt, float* const* out, bool lossy_q8) { nvfp4_split_f32_256_down_rows(blob, n_embd, n_ff, h, nt, out, 0, n_embd, lossy_q8); }

void nvfp4_split_f32_256_expert(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* x, int nt, float* const* out, bool lossy_q8) {
    if (nt <= 0 || n_embd <= 0 || n_ff <= 0 || n_ff > kMaxN) return;
    ExpertHScratch& hb = expert_h_buf();
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int bm = std::min(kMaxT, nt - t0);
        float* hp[kMaxT]; const float* chp[kMaxT];
        for (int t = 0; t < bm; ++t) { hp[t] = hb.h[t]; chp[t] = hb.h[t]; }
        nvfp4_split_f32_256_gu_rows(blob, n_embd, n_ff, glu, x + t0, bm, hp, 0, n_ff, lossy_q8);
        nvfp4_split_f32_256_down_rows(blob, n_embd, n_ff, chp, bm, out + t0, 0, n_embd, lossy_q8);
    }
}

void nvfp4_blk_f32_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
                               const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1, bool lossy_q8) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || n > kMaxN) return;
    static const bool avx512 = cpu_avx512_ok();
    const auto* q8 = lossy_q8 ? ggml_get_type_traits_cpu(GGML_TYPE_Q8_0) : nullptr;
    Q80BlkScratch& qb = q80_blk_buf(); const void* qa[kMaxT];
    run_chunked(act, ff, nt, n, lossy_q8 && q8 && q8->from_float && nvfp4_256_fits(n, n),
                [&](int idx, const float* xt) { q8->from_float(xt, qb.q[idx], n); qa[idx] = qb.q[idx]; },
                [&](int nq, float* const* qf) { (avx512 && nvfp4_512_fits(n, n) ? nvfp4_512_gu_rows : nvfp4_256_gu_rows)(blob, gu_row, up_off, n, sg, su, glu, qa, nq, qf, r0, r1); },
                [&](const float* const* xp, int bm, float* const* fp) { blk_gu_f32_chunk(blob, gu_row, up_off, n, sg, su, glu, xp, bm, fp, r0, r1); });
}

void nvfp4_blk_f32_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* h, int nt,
                                 float* const* out, int r0, int r1, bool lossy_q8) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || n > kMaxN) return;
    static const bool avx512 = cpu_avx512_ok();
    const auto* q8 = lossy_q8 ? ggml_get_type_traits_cpu(GGML_TYPE_Q8_0) : nullptr;
    Q80BlkScratch& qb = q80_blk_buf(); const void* qa[kMaxT];
    run_chunked(h, out, nt, n, lossy_q8 && q8 && q8->from_float && nvfp4_256_fits(n, n),
                [&](int idx, const float* ht) { q8->from_float(ht, qb.q[idx], n); qa[idx] = qb.q[idx]; },
                [&](int nq, float* const* qo) { (avx512 && nvfp4_512_fits(n, n) ? nvfp4_512_down_rows : nvfp4_256_down_rows)(w, row_bytes, n, sd, qa, nq, qo, r0, r1); },
                [&](const float* const* hp, int bm, float* const* op) { blk_mat_f32(w, row_bytes, n, sd, hp, bm, op, r0, r1); });
}

#else
void nvfp4_split_f32_256_gu_rows(const uint8_t*, int, int, const SwiGlu&, const float* const*, int, float* const*, int, int, bool) {}
void nvfp4_split_f32_256_down_rows(const uint8_t*, int, int, const float* const*, int, float* const*, int, int, bool) {}
void nvfp4_split_f32_256_gu_swiglu(const uint8_t*, int, int, const SwiGlu&, const float* const*, int, float* const*, bool) {}
void nvfp4_split_f32_256_down(const uint8_t*, int, int, const float* const*, int, float* const*, bool) {}
void nvfp4_split_f32_256_expert(const uint8_t*, int, int, const SwiGlu&, const float* const*, int, float* const*, bool) {}
void nvfp4_blk_f32_256_gu_rows(const uint8_t*, size_t, size_t, int, float, float, const SwiGlu&, const float* const*, int, float* const*, int, int, bool) {}
void nvfp4_blk_f32_256_down_rows(const uint8_t*, size_t, int, float, const float* const*, int, float* const*, int, int, bool) {}
#endif

}  // namespace basalt::kernels::cpu
