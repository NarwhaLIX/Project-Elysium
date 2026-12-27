// src/kernels/cpu/mtp_swiglu_avx2.cpp - Portable AVX2 CPU kernels for zero-VRAM MTP-1L drafting over ExpertPool.
// Zero static constructors (constexpr LUTs only), zero AVX-512/EVEX, zero OS macros, UBSan unaligned-load clean,
// and 0-ULP deterministic across arbitrary ExpertPool worker counts.
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace basalt::kernels::cpu {
namespace {

inline size_t dtype_bytes(int dt) noexcept { return dt == 2 ? 4u : 2u; }

inline float load1_s(const uint8_t* p, int dt) noexcept {
    if (dt == 2) { float v = 0.0f; std::memcpy(&v, p, 4); return v; }
    uint16_t b = 0;
    std::memcpy(&b, p, 2);
    if (dt == 0) { const uint32_t u = (uint32_t) b << 16; float v = 0.0f; std::memcpy(&v, &u, 4); return v; }
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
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

inline float silu_f32(float x) noexcept { return x / (1.0f + std::exp(-x)); }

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

inline __m256 load8_u(const uint8_t* p, int dt) noexcept {
    if (dt == 2) { alignas(32) float tmp[8]; std::memcpy(tmp, p, 32); return _mm256_load_ps(tmp); }
    alignas(16) uint8_t tmp[16];
    std::memcpy(tmp, p, 16);
    const __m128i raw = _mm_load_si128(reinterpret_cast<const __m128i*>(tmp));
    return dt == 0 ? _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16)) : _mm256_cvtph_ps(raw);
}

inline __m256 load8_f32_u(const float* p) noexcept {
    alignas(32) float tmp[8];
    std::memcpy(tmp, p, 32);
    return _mm256_load_ps(tmp);
}

float dot_row_avx2(const uint8_t* row, int dt, const float* x, int K) noexcept {
    const size_t eb = dtype_bytes(dt);
    __m256 acc = _mm256_setzero_ps();
    int c = 0;
    for (; c + 8 <= K; c += 8) acc = _mm256_fmadd_ps(load8_u(row + (size_t) c * eb, dt), load8_f32_u(x + c), acc);
    float s = hsum8(acc);
    for (; c < K; ++c) s = std::fmaf(load1_s(row + (size_t) c * eb, dt), x[c], s);
    return s;
}

void matvec_range_avx2(const uint8_t* w, int dt, const float* x, float* out, int r0, int r1, int K) noexcept {
    const size_t eb = dtype_bytes(dt), rb = (size_t) K * eb;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *p0 = w + (size_t) r * rb, *p1 = p0 + rb, *p2 = p1 + rb, *p3 = p2 + rb;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= K; c += 8) {
            const __m256 vx = load8_f32_u(x + c);
            const size_t off = (size_t) c * eb;
            a0 = _mm256_fmadd_ps(load8_u(p0 + off, dt), vx, a0);
            a1 = _mm256_fmadd_ps(load8_u(p1 + off, dt), vx, a1);
            a2 = _mm256_fmadd_ps(load8_u(p2 + off, dt), vx, a2);
            a3 = _mm256_fmadd_ps(load8_u(p3 + off, dt), vx, a3);
        }
        float s0 = hsum8(a0), s1 = hsum8(a1), s2 = hsum8(a2), s3 = hsum8(a3);
        for (; c < K; ++c) {
            const float xv = x[c];
            const size_t off = (size_t) c * eb;
            s0 = std::fmaf(load1_s(p0 + off, dt), xv, s0);
            s1 = std::fmaf(load1_s(p1 + off, dt), xv, s1);
            s2 = std::fmaf(load1_s(p2 + off, dt), xv, s2);
            s3 = std::fmaf(load1_s(p3 + off, dt), xv, s3);
        }
        out[r] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    }
    for (; r < r1; ++r) out[r] = dot_row_avx2(w + (size_t) r * rb, dt, x, K);
}

void axpy_row_avx2(float scalar, const uint8_t* w_row, int dt, float* dst, int N) noexcept {
    if (scalar == 0.0f) return;
    const size_t eb = dtype_bytes(dt);
    const __m256 vs = _mm256_set1_ps(scalar);
    int i = 0;
    for (; i + 8 <= N; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vs, load8_u(w_row + (size_t) i * eb, dt), load8_f32_u(dst + i)));
    for (; i < N; ++i) dst[i] = std::fmaf(scalar, load1_s(w_row + (size_t) i * eb, dt), dst[i]);
}

#else

float dot_row_avx2(const uint8_t* row, int dt, const float* x, int K) noexcept {
    const size_t eb = dtype_bytes(dt);
    float s = 0.0f;
    for (int c = 0; c < K; ++c) s = std::fmaf(load1_s(row + (size_t) c * eb, dt), x[c], s);
    return s;
}

void matvec_range_avx2(const uint8_t* w, int dt, const float* x, float* out, int r0, int r1, int K) noexcept {
    const size_t rb = (size_t) K * dtype_bytes(dt);
    for (int r = r0; r < r1; ++r) out[r] = dot_row_avx2(w + (size_t) r * rb, dt, x, K);
}

void axpy_row_avx2(float scalar, const uint8_t* w_row, int dt, float* dst, int N) noexcept {
    if (scalar == 0.0f) return;
    const size_t eb = dtype_bytes(dt);
    for (int i = 0; i < N; ++i) dst[i] = std::fmaf(scalar, load1_s(w_row + (size_t) i * eb, dt), dst[i]);
}

#endif

void swiglu_gate_up_range(const uint8_t* gp, const uint8_t* up, int dt, const float* x, float* hk, int r0, int r1, int H) noexcept {
    const size_t rb = (size_t) H * dtype_bytes(dt);
    for (int i = r0; i < r1; ++i) {
        const float g = dot_row_avx2(gp + (size_t) i * rb, dt, x, H);
        const float u = dot_row_avx2(up + (size_t) i * rb, dt, x, H);
        hk[i] = silu_f32(g) * u;
    }
}

}  // namespace

void mtp_matvec_f32_avx2(ExpertPool* pool, const void* w_ptr, int dtype_code, const float* x_f32, float* out_f32,
                         int M_rows, int K_cols) {
    if (!w_ptr || !x_f32 || !out_f32 || M_rows <= 0 || K_cols <= 0) return;
    const auto* w = static_cast<const uint8_t*>(w_ptr);
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;
    const int n_jobs = (workers > 1 && M_rows >= 32) ? std::min(M_rows / 8, workers * 4) : 1;
    run_pool_jobs(pool, n_jobs, [&](int j) {
        const int r0 = (int) ((int64_t) M_rows * j / n_jobs), r1 = (int) ((int64_t) M_rows * (j + 1) / n_jobs);
        if (r0 < r1) matvec_range_avx2(w, dtype_code, x_f32, out_f32, r0, r1, K_cols);
    });
}

void mtp_swiglu_experts_f32_avx2(ExpertPool* pool, const void* const* gate_ptrs, const void* const* up_ptrs,
                                 const void* const* down_ptrs, const float* route_weights, const float* x_f32,
                                 float* out_f32, int K, int H, int I, int dtype_code, int layout_code) {
    if (!out_f32 || H <= 0) return;
    std::memset(out_f32, 0, (size_t) H * sizeof(float));
    if (!gate_ptrs || !down_ptrs || !route_weights || !x_f32 || K <= 0 || I <= 0) return;

    const size_t eb = dtype_bytes(dtype_code);
    std::vector<float> y_exp((size_t) K * (size_t) H, 0.0f), h_exp((size_t) K * (size_t) I, 0.0f);
    const int workers = (pool && pool->workers() > 1) ? pool->workers() : 1;

    if (layout_code == 1) {
        run_pool_jobs(pool, K, [&](int k) {
            const auto* gp = static_cast<const uint8_t*>(gate_ptrs[k]);
            const auto* up_in = (up_ptrs && up_ptrs[k]) ? static_cast<const uint8_t*>(up_ptrs[k]) : nullptr;
            const auto* up = (up_in && up_in != gp) ? up_in : (gp ? gp + (size_t) I * eb : nullptr);
            const auto* dp = static_cast<const uint8_t*>(down_ptrs[k]);
            if (!gp || !up || !dp) return;
            std::vector<float> gv((size_t) I, 0.0f), uv((size_t) I, 0.0f);
            const size_t gu_rb = (size_t) (2 * I) * eb, dn_rb = (size_t) H * eb;
            for (int h = 0; h < H; ++h) {
                axpy_row_avx2(x_f32[h], gp + (size_t) h * gu_rb, dtype_code, gv.data(), I);
                axpy_row_avx2(x_f32[h], up + (size_t) h * gu_rb, dtype_code, uv.data(), I);
            }
            float* hk = h_exp.data() + (size_t) k * (size_t) I;
            for (int i = 0; i < I; ++i) hk[i] = silu_f32(gv[(size_t) i]) * uv[(size_t) i];
            float* yk = y_exp.data() + (size_t) k * (size_t) H;
            for (int i = 0; i < I; ++i) axpy_row_avx2(hk[i], dp + (size_t) i * dn_rb, dtype_code, yk, H);
        });
    } else if (workers <= K) {
        run_pool_jobs(pool, K, [&](int k) {
            const auto* gp = static_cast<const uint8_t*>(gate_ptrs[k]);
            const auto* up = (up_ptrs && up_ptrs[k]) ? static_cast<const uint8_t*>(up_ptrs[k]) : nullptr;
            const auto* dp = static_cast<const uint8_t*>(down_ptrs[k]);
            if (!gp || !up || !dp) return;
            float* hk = h_exp.data() + (size_t) k * (size_t) I;
            swiglu_gate_up_range(gp, up, dtype_code, x_f32, hk, 0, I, H);
            matvec_range_avx2(dp, dtype_code, hk, y_exp.data() + (size_t) k * (size_t) H, 0, H, I);
        });
    } else {
        const int chunks = std::max(1, std::min(8, (workers + K - 1) / K));
        run_pool_jobs(pool, K * chunks, [&](int job) {
            const int k = job / chunks, c = job % chunks;
            const auto* gp = static_cast<const uint8_t*>(gate_ptrs[k]);
            const auto* up = (up_ptrs && up_ptrs[k]) ? static_cast<const uint8_t*>(up_ptrs[k]) : nullptr;
            if (!gp || !up) return;
            swiglu_gate_up_range(gp, up, dtype_code, x_f32, h_exp.data() + (size_t) k * (size_t) I,
                                 (int) ((int64_t) I * c / chunks), (int) ((int64_t) I * (c + 1) / chunks), H);
        });
        run_pool_jobs(pool, K * chunks, [&](int job) {
            const int k = job / chunks, c = job % chunks;
            const auto* dp = static_cast<const uint8_t*>(down_ptrs[k]);
            if (!dp) return;
            matvec_range_avx2(dp, dtype_code, h_exp.data() + (size_t) k * (size_t) I,
                              y_exp.data() + (size_t) k * (size_t) H, (int) ((int64_t) H * c / chunks),
                              (int) ((int64_t) H * (c + 1) / chunks), I);
        });
    }

    // Main thread sums experts in fixed ascending k = 0..K-1 order for 0-ULP determinism across thread counts.
    for (int k = 0; k < K; ++k) {
        const float w = route_weights[k];
        const float* yk = y_exp.data() + (size_t) k * (size_t) H;
        for (int h = 0; h < H; ++h) out_f32[h] = std::fmaf(w, yk[h], out_f32[h]);
    }
}

}  // namespace basalt::kernels::cpu
