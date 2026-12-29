// src/prefill/moe_fp4_ozaki_quant.cuh - Ozaki-FP4 (S=3) Dyadic EFT primitives and zero-SMEM runtime-K quantizer.
// Exact IEEE expf, zero __expf, zero fast-math, zero hardcoded width literals, < 48 KiB (0 B) SMEM for all K >= 64.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4::oz {

constexpr int kSlices = 3, kTSub = 5, kKTile = 128;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
__device__ __forceinline__ uint8_t f32_to_ue4m3_rn(float v) {
    if (!(v > 0.0f)) return 0u;
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(v), "f"(0.0f));
    return (uint8_t) (out & 0x7Fu);
}
__device__ __forceinline__ float ue4m3_to_f32(uint8_t sb) {
    const uint16_t s16 = (uint16_t) (sb & 0x7Fu);
    if (s16 == 0x7Fu) return 0.0f;
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s16));
    float f0;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((uint16_t) (h2 & 0xFFFFu)));
    return f0;
}

// Dyadic Exponent Bijection: smallest exact power of 2 >= amax / (6 * 448), clamped to finite normal FP32.
__device__ __forceinline__ float dyadic_ceil_scale(float amax) {
    if (!(amax > 0.0f)) return 0.0f;
    const uint32_t bits = __float_as_uint(amax * (1.0f / (6.0f * 448.0f)));
    int exp_u = (int) ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    exp_u = exp_u < 1 ? 1 : (exp_u > 250 ? 250 : exp_u);
    return __uint_as_float((uint32_t) exp_u << 23);
}
__device__ __forceinline__ uint32_t vcmpeq4_u32(uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__)
    return __vcmpeq4(a, b);
#else
    const uint32_t d = a ^ b, z = ((d & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | d | 0x7F7F7F7Fu;
    return (((~z) & 0x80808080u) >> 7) * 0xFFu;
#endif
}
__device__ __forceinline__ void mma_fp4_m16n8k64(float* c, const uint32_t* a, uint32_t b0, uint32_t b1,
                                                 uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}
__device__ __forceinline__ int swz64(int rr, int lb) { return (((lb >> 4) ^ ((rr >> 1) & 3)) << 4) + (lb & 15); }

__device__ __forceinline__ void load_x16(const uint16_t* p, float (&v)[16]) {
    const uint4 u0 = reinterpret_cast<const uint4*>(p)[0], u1 = reinterpret_cast<const uint4*>(p)[1];
    const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[2 * i] = __uint_as_float(w[i] << 16); v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u); }
}
__device__ __forceinline__ void load_x16(const float* p, float (&v)[16]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 t = reinterpret_cast<const float4*>(p)[q];
        v[4 * q] = t.x; v[4 * q + 1] = t.y; v[4 * q + 2] = t.z; v[4 * q + 3] = t.w;
    }
}

__device__ __forceinline__ float safe_rcp(float v) {
    const float r = v > 0.0f ? 1.0f / v : 0.0f;
    return isfinite(r) ? r : 0.0f;
}
// Exact 0-ULP reciprocal for g in {0, <=0, +Inf, NaN} or normal powers of 2 (exp_u in [1..253]).
__device__ __forceinline__ float dyadic_rcp(float g) {
    const uint32_t bits = __float_as_uint(g);
    return (g > 0.0f && bits < 0x7F800000u) ? __uint_as_float(0x7F000000u - bits) : 0.0f;
}
__device__ __forceinline__ bool dyadic_fast_rcp_ok(float g) {
    const uint32_t bits = __float_as_uint(g);
    const uint32_t exp_u = bits >> 23;
    return ((bits & 0x7FFFFFu) == 0u) && (exp_u >= 10u) && (exp_u <= 244u);
}
[[maybe_unused]] static __device__ const float kInvUe4m3[128] = {
    0x0p0f, 0x1p9f, 0x1p8f, 0x1.555556p7f, 0x1p7f, 0x1.99999ap6f, 0x1.555556p6f, 0x1.24924ap6f,
    0x1p6f, 0x1.c71c72p5f, 0x1.99999ap5f, 0x1.745d18p5f, 0x1.555556p5f, 0x1.3b13b2p5f, 0x1.24924ap5f, 0x1.111112p5f,
    0x1p5f, 0x1.c71c72p4f, 0x1.99999ap4f, 0x1.745d18p4f, 0x1.555556p4f, 0x1.3b13b2p4f, 0x1.24924ap4f, 0x1.111112p4f,
    0x1p4f, 0x1.c71c72p3f, 0x1.99999ap3f, 0x1.745d18p3f, 0x1.555556p3f, 0x1.3b13b2p3f, 0x1.24924ap3f, 0x1.111112p3f,
    0x1p3f, 0x1.c71c72p2f, 0x1.99999ap2f, 0x1.745d18p2f, 0x1.555556p2f, 0x1.3b13b2p2f, 0x1.24924ap2f, 0x1.111112p2f,
    0x1p2f, 0x1.c71c72p1f, 0x1.99999ap1f, 0x1.745d18p1f, 0x1.555556p1f, 0x1.3b13b2p1f, 0x1.24924ap1f, 0x1.111112p1f,
    0x1p1f, 0x1.c71c72p0f, 0x1.99999ap0f, 0x1.745d18p0f, 0x1.555556p0f, 0x1.3b13b2p0f, 0x1.24924ap0f, 0x1.111112p0f,
    0x1p0f, 0x1.c71c72p-1f, 0x1.99999ap-1f, 0x1.745d18p-1f, 0x1.555556p-1f, 0x1.3b13b2p-1f, 0x1.24924ap-1f, 0x1.111112p-1f,
    0x1p-1f, 0x1.c71c72p-2f, 0x1.99999ap-2f, 0x1.745d18p-2f, 0x1.555556p-2f, 0x1.3b13b2p-2f, 0x1.24924ap-2f, 0x1.111112p-2f,
    0x1p-2f, 0x1.c71c72p-3f, 0x1.99999ap-3f, 0x1.745d18p-3f, 0x1.555556p-3f, 0x1.3b13b2p-3f, 0x1.24924ap-3f, 0x1.111112p-3f,
    0x1p-3f, 0x1.c71c72p-4f, 0x1.99999ap-4f, 0x1.745d18p-4f, 0x1.555556p-4f, 0x1.3b13b2p-4f, 0x1.24924ap-4f, 0x1.111112p-4f,
    0x1p-4f, 0x1.c71c72p-5f, 0x1.99999ap-5f, 0x1.745d18p-5f, 0x1.555556p-5f, 0x1.3b13b2p-5f, 0x1.24924ap-5f, 0x1.111112p-5f,
    0x1p-5f, 0x1.c71c72p-6f, 0x1.99999ap-6f, 0x1.745d18p-6f, 0x1.555556p-6f, 0x1.3b13b2p-6f, 0x1.24924ap-6f, 0x1.111112p-6f,
    0x1p-6f, 0x1.c71c72p-7f, 0x1.99999ap-7f, 0x1.745d18p-7f, 0x1.555556p-7f, 0x1.3b13b2p-7f, 0x1.24924ap-7f, 0x1.111112p-7f,
    0x1p-7f, 0x1.c71c72p-8f, 0x1.99999ap-8f, 0x1.745d18p-8f, 0x1.555556p-8f, 0x1.3b13b2p-8f, 0x1.24924ap-8f, 0x1.111112p-8f,
    0x1p-8f, 0x1.c71c72p-9f, 0x1.99999ap-9f, 0x1.745d18p-9f, 0x1.555556p-9f, 0x1.3b13b2p-9f, 0x1.24924ap-9f, 0x0p0f
};
__device__ __forceinline__ float inv_ue4m3_g(uint8_t sb, float sd_g, float inv_g, bool fast_ok) {
    if (fast_ok) return __ldg(&kInvUe4m3[sb & 0x7Fu]) * inv_g;
    return safe_rcp(sd_g);
}

// E2M1 block packing: adjacent (2j, 2j+1) when SPLIT_HALF=false (Type-47), split-half (j, j+8) when SPLIT_HALF=true (Type-40).
template <bool SPLIT_HALF = false>
__device__ __forceinline__ void e2m1_block(const float* x, float inv, uint32_t* w) {
    w[0] = w[1] = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x0 = SPLIT_HALF ? x[j] : x[2 * j];
        const float x1 = SPLIT_HALF ? x[j + 8] : x[2 * j + 1];
        uint16_t c;
        asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
            : "=h"(c) : "f"(x0 * inv), "f"(x1 * inv));
        w[j >> 2] |= (uint32_t) (c & 0xFFu) << (8 * (j & 3));
    }
}
__device__ __forceinline__ uint32_t e2m1_byte_to_bf16x2(uint32_t byte) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
    uint32_t bf2; const uint16_t b16 = (uint16_t) (byte & 0xFFu);
    asm("{ .reg .b8 t; cvt.u8.u16 t, %1; cvt.rn.bf16x2.e2m1x2 %0, t; }" : "=r"(bf2) : "h"(b16)); return bf2;
#else
    const uint32_t sel = (byte & 7u) | (((byte >> 4) & 7u) << 4); uint32_t bf2;
    asm("{ .reg .b32 hi, lo; prmt.b32 hi, 0x3F3F3F00, 0x40404040, %1; prmt.b32 lo, 0xC0800000, 0xC0804000, %1; prmt.b32 %0, lo, hi, 0x5140; }"
        : "=r"(bf2) : "r"(sel));
    return bf2 | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
#endif
}
template <bool SPLIT_HALF = false>
__device__ __forceinline__ float e2m1_residual(float* x, const uint32_t* w, float sd_g) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i0 = SPLIT_HALF ? j : (2 * j);
        const int i1 = SPLIT_HALF ? (j + 8) : (2 * j + 1);
        const uint32_t bf2 = e2m1_byte_to_bf16x2((w[j >> 2] >> (8 * (j & 3))) & 0xFFu);
        x[i0] -= __uint_as_float(bf2 << 16) * sd_g;
        x[i1] -= __uint_as_float(bf2 & 0xFFFF0000u) * sd_g;
        m = fmaxf(m, fmaxf(fabsf(x[i0]), fabsf(x[i1])));
    }
    return m;
}
template <bool SPLIT_HALF = false>
__device__ __forceinline__ float e2m1_block_lse(const float* x, uint8_t sb0, float g, float inv_g, bool fast_ok,
                                                uint8_t& best_sb, uint32_t (&best_w)[2]) {
    constexpr int kOffs[4] = {-1, 0, 2, 4};
    float best_e = 0.0f; bool have = false; best_sb = sb0; best_w[0] = best_w[1] = 0u;
#pragma unroll
    for (int ci = 0; ci < 4; ++ci) {
        const int cand = (int) sb0 + kOffs[ci];
        if (cand < 0 || cand > 126) continue;
        const float sd_g = ue4m3_to_f32((uint8_t) cand) * g;
        const float inv_s = inv_ue4m3_g((uint8_t) cand, sd_g, inv_g, fast_ok);
        uint32_t w[2]; e2m1_block<SPLIT_HALF>(x, inv_s, w);
        float e = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i0 = SPLIT_HALF ? j : (2 * j);
            const int i1 = SPLIT_HALF ? (j + 8) : (2 * j + 1);
            const uint32_t bf2 = e2m1_byte_to_bf16x2((w[j >> 2] >> (8 * (j & 3))) & 0xFFu);
            const float d0 = x[i0] - __uint_as_float(bf2 << 16) * sd_g;
            const float d1 = x[i1] - __uint_as_float(bf2 & 0xFFFF0000u) * sd_g;
            e = fmaf(d0, d0, fmaf(d1, d1, e));
        }
        if (!have || e < best_e) { have = true; best_e = e; best_sb = (uint8_t) cand; best_w[0] = w[0]; best_w[1] = w[1]; }
    }
    return ue4m3_to_f32(best_sb) * g;
}
__device__ __forceinline__ void e2m1_block_adj(const float* x, float inv, uint32_t* w) { e2m1_block<false>(x, inv, w); }
__device__ __forceinline__ float e2m1_residual_adj(float* x, const uint32_t* w, float sd_g) { return e2m1_residual<false>(x, w, sd_g); }
__device__ __forceinline__ float e2m1_block_lse_adj(const float* x, uint8_t sb0, float g, uint8_t& best_sb, uint32_t (&best_w)[2]) {
    const bool ok = dyadic_fast_rcp_ok(g);
    return e2m1_block_lse<false>(x, sb0, g, ok ? dyadic_rcp(g) : 0.0f, ok, best_sb, best_w);
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

inline size_t a4_codes_bytes(int64_t rows, int64_t cols) { return (size_t) rows * kSlices * (size_t) (cols / 2); }
inline size_t a4_scales_bytes(int64_t rows, int64_t cols) { return (size_t) rows * kSlices * (size_t) (cols / 16); }
inline size_t a4_gs_offset(int64_t rows, int64_t cols) {
    return (a4_codes_bytes(rows, cols) + a4_scales_bytes(rows, cols) + 15u) & ~(size_t) 15u;
}
inline size_t a4_total_bytes(int64_t rows, int64_t cols) {
    return a4_gs_offset(rows, cols) + (size_t) rows * kSlices * sizeof(float);
}

template <typename XT>
__device__ __forceinline__ float quant_s3_load_blk(const XT* xr, int64_t b, float (&xv)[16]) {
    load_x16(xr + (b << 4), xv);
    float bm = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) bm = fmaxf(bm, fabsf(xv[j]));
    return bm;
}
template <bool SPLIT_HALF>
__device__ __forceinline__ float quant_s3_slice_step(int64_t b, float (&xv)[16], float bm, float amax, float g,
                                                     float inv_g, bool fast_ok, uint8_t* dst_c, uint8_t* dst_s,
                                                     int& subnorm_hit) {
    const uint8_t sb = f32_to_ue4m3_rn(bm * inv_g * (1.0f / 6.0f));
    if (bm > 0.0f && bm >= 1e-4f * amax && sb == 0u) subnorm_hit = 1;
    const float sd_g = ue4m3_to_f32(sb) * g;
    const float inv_s = inv_ue4m3_g(sb, sd_g, inv_g, fast_ok);
    uint32_t w[2];
    e2m1_block<SPLIT_HALF>(xv, inv_s, w);
    *reinterpret_cast<uint2*>(dst_c + b * 8) = make_uint2(w[0], w[1]);
    dst_s[b] = sb;
    return e2m1_residual<SPLIT_HALF>(xv, w, sd_g);
}
template <bool SPLIT_HALF>
__device__ __forceinline__ void quant_s3_slice_lse(int64_t b, const float (&xv)[16], float bm, float amax, float g,
                                                   float inv_g, bool fast_ok, uint8_t* dst_c, uint8_t* dst_s,
                                                   int& subnorm_hit) {
    const uint8_t sb0 = f32_to_ue4m3_rn(bm * inv_g * (1.0f / 6.0f));
    if (bm > 0.0f && bm >= 1e-4f * amax && sb0 == 0u) subnorm_hit = 1;
    uint8_t sb = sb0;
    uint32_t w2[2];
    (void) e2m1_block_lse<SPLIT_HALF>(xv, sb0, g, inv_g, fast_ok, sb, w2);
    *reinterpret_cast<uint2*>(dst_c + b * 8) = make_uint2(w2[0], w2[1]);
    dst_s[b] = sb;
}

// Zero-SMEM, runtime-K, 1-pass (K<=1024) + streaming dyadic S=3 EFT quantizer (1 warp/row, 8 warps/block).
template <typename XT, bool SPLIT_HALF = false>
__global__ void __launch_bounds__(256)
k_quant_s3_dyadic(const XT* __restrict__ x, const int32_t* __restrict__ ids, uint8_t* __restrict__ a_codes,
                  uint8_t* __restrict__ a_scales, float* __restrict__ a_gs, uint8_t* __restrict__ underflow_flags,
                  int64_t rows, int64_t cols, int64_t ld,
                  const int32_t* __restrict__ row_begin = nullptr, const int32_t* __restrict__ row_end = nullptr) {
    const int lane = threadIdx.x & 31;
    const int64_t idx = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int64_t tok = idx;
    if (row_begin) {
        const int64_t r0 = (int64_t) *row_begin;
        const int64_t r1 = row_end ? (int64_t) *row_end : rows;
        tok = r0 + idx;
        if (idx >= rows || tok < 0 || tok >= r1) return;
    } else if (tok >= rows) return;
    const int64_t nb = cols >> 4;
    const size_t row_c = (size_t) (cols >> 1), row_s = (size_t) (cols >> 4);
    const XT* xr = x + (ids ? (int64_t) ids[tok] : tok) * ld;
    uint8_t *c0 = a_codes + (size_t) (tok * kSlices) * row_c, *s0 = a_scales + (size_t) (tok * kSlices) * row_s;
    uint8_t *c1 = c0 + row_c, *s1 = s0 + row_s, *c2 = c1 + row_c, *s2 = s1 + row_s;
    int subnorm_hit = 0;

    if (nb <= 64) {
        float xv0[16], xv1[16];
        const int64_t b0 = lane, b1 = lane + 32;
        const bool has0 = b0 < nb, has1 = b1 < nb;
        float bm0 = has0 ? quant_s3_load_blk(xr, b0, xv0) : 0.0f;
        float bm1 = has1 ? quant_s3_load_blk(xr, b1, xv1) : 0.0f;
        const float amax0 = warp_max(fmaxf(bm0, bm1));
        const float g0 = dyadic_ceil_scale(amax0), inv_g0 = dyadic_rcp(g0);
        const bool fast0 = dyadic_fast_rcp_ok(g0);
        if (lane == 0) a_gs[tok * kSlices] = g0;

        if (has0) bm0 = quant_s3_slice_step<SPLIT_HALF>(b0, xv0, bm0, amax0, g0, inv_g0, fast0, c0, s0, subnorm_hit);
        if (has1) bm1 = quant_s3_slice_step<SPLIT_HALF>(b1, xv1, bm1, amax0, g0, inv_g0, fast0, c0, s0, subnorm_hit);
        const float amax1 = warp_max(fmaxf(bm0, bm1));
        const float g1 = dyadic_ceil_scale(amax1), inv_g1 = dyadic_rcp(g1);
        const bool fast1 = dyadic_fast_rcp_ok(g1);
        if (lane == 0) a_gs[tok * kSlices + 1] = g1;

        if (has0) bm0 = quant_s3_slice_step<SPLIT_HALF>(b0, xv0, bm0, amax1, g1, inv_g1, fast1, c1, s1, subnorm_hit);
        if (has1) bm1 = quant_s3_slice_step<SPLIT_HALF>(b1, xv1, bm1, amax1, g1, inv_g1, fast1, c1, s1, subnorm_hit);
        const float amax2 = warp_max(fmaxf(bm0, bm1));
        const float g2 = dyadic_ceil_scale(amax2), inv_g2 = dyadic_rcp(g2);
        const bool fast2 = dyadic_fast_rcp_ok(g2);
        if (lane == 0) a_gs[tok * kSlices + 2] = g2;

        if (has0) quant_s3_slice_lse<SPLIT_HALF>(b0, xv0, bm0, amax2, g2, inv_g2, fast2, c2, s2, subnorm_hit);
        if (has1) quant_s3_slice_lse<SPLIT_HALF>(b1, xv1, bm1, amax2, g2, inv_g2, fast2, c2, s2, subnorm_hit);
        const uint32_t uf_mask = __ballot_sync(0xFFFFFFFFu, subnorm_hit);
        if (underflow_flags && lane == 0) underflow_flags[tok] = uf_mask ? 1u : 0u;
        return;
    }

    float amax0 = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        float v[16];
        amax0 = fmaxf(amax0, quant_s3_load_blk(xr, b, v));
    }
    amax0 = warp_max(amax0);
    const float g0 = dyadic_ceil_scale(amax0), inv_g0 = dyadic_rcp(g0);
    const bool fast0 = dyadic_fast_rcp_ok(g0);
    if (lane == 0) a_gs[tok * kSlices] = g0;

    float amax1 = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16];
        const float bm = quant_s3_load_blk(xr, b, xv);
        amax1 = fmaxf(amax1, quant_s3_slice_step<SPLIT_HALF>(b, xv, bm, amax0, g0, inv_g0, fast0, c0, s0, subnorm_hit));
    }
    amax1 = warp_max(amax1);
    const float g1 = dyadic_ceil_scale(amax1), inv_g1 = dyadic_rcp(g1);
    const bool fast1 = dyadic_fast_rcp_ok(g1);
    if (lane == 0) a_gs[tok * kSlices + 1] = g1;

    float amax2 = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16]; load_x16(xr + (b << 4), xv);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c0 + b * 8);
        const uint32_t w0[2] = {u0.x, u0.y};
        const float bm = e2m1_residual<SPLIT_HALF>(xv, w0, ue4m3_to_f32(s0[b]) * g0);
        amax2 = fmaxf(amax2, quant_s3_slice_step<SPLIT_HALF>(b, xv, bm, amax1, g1, inv_g1, fast1, c1, s1, subnorm_hit));
    }
    amax2 = warp_max(amax2);
    const float g2 = dyadic_ceil_scale(amax2), inv_g2 = dyadic_rcp(g2);
    const bool fast2 = dyadic_fast_rcp_ok(g2);
    if (lane == 0) a_gs[tok * kSlices + 2] = g2;

    for (int64_t b = lane; b < nb; b += 32) {
        float xv[16]; load_x16(xr + (b << 4), xv);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c0 + b * 8), u1 = *reinterpret_cast<const uint2*>(c1 + b * 8);
        const uint32_t w0[2] = {u0.x, u0.y}, w1[2] = {u1.x, u1.y};
        (void) e2m1_residual<SPLIT_HALF>(xv, w0, ue4m3_to_f32(s0[b]) * g0);
        const float bm = e2m1_residual<SPLIT_HALF>(xv, w1, ue4m3_to_f32(s1[b]) * g1);
        quant_s3_slice_lse<SPLIT_HALF>(b, xv, bm, amax2, g2, inv_g2, fast2, c2, s2, subnorm_hit);
    }
    const uint32_t uf_mask = __ballot_sync(0xFFFFFFFFu, subnorm_hit);
    if (underflow_flags && lane == 0) underflow_flags[tok] = uf_mask ? 1u : 0u;
}

static __global__ void k_ozaki_plan_blocks(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off, int blk_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    bs[j] = j < n ? (bounds[j + 1] - bounds[j] + blk_tokens - 1) / blk_tokens : 0;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t a = j >= o ? bs[j - o] : 0;
        __syncthreads(); bs[j] += a; __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

}  // namespace basalt::prefill::fp4::oz
