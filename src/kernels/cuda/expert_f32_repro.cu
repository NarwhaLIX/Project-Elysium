// src/kernels/cuda/expert_f32_repro.cu - exact Block-16/32 IEEE-fmaf FP32 NVFP4 decode expert kernels matching the
// CPU AVX2 FP32 kernels bit-for-bit (0-ULP) for opt-in GPU/CPU residency invariance (--diag-residency-exact).
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

constexpr int kBlockThreads = 128;
constexpr int kRowsPerBlock = kBlockThreads / 8;

void check_repro(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(err));
        std::abort();
    }
}

__device__ __forceinline__ float e2m1_2x(uint32_t nib) {
    constexpr uint32_t kMagPack = 0xC8643210u;
    const int v = (int) ((kMagPack >> ((nib & 7u) * 4u)) & 0xFu);
    return (float) ((nib & 8u) ? -v : v);
}

__device__ __forceinline__ float e4m3_half_signed(uint32_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    const float h = (e == 15u && m == 7u) ? 0.0f
                  : (e == 0u ? (float) m * (1.0f / 1024.0f)
                             : __uint_as_float(((e + 119u) << 23) | (m << 20)));
    return (c & 0x80u) ? -h : h;
}

__device__ __forceinline__ float ue4m3_half(uint32_t raw) {
    const uint32_t x = raw & 0x7Fu;
    const uint32_t e = x >> 3, m = x & 7u;
    return (x == 0u || x == 0x7Fu) ? 0.0f
         : (e == 0u ? (float) m * (1.0f / 1024.0f)
                    : __uint_as_float(((e + 119u) << 23) | (m << 20)));
}

// Exact 8-lane reduction matching AVX2 hsum8: ((0+4)+(2+6)) + ((1+5)+(3+7)).
__device__ __forceinline__ float hsum8_lane(float v) {
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 4, 8));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 2, 8));
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 1, 8));
    return v;
}

__device__ __forceinline__ float swiglu_exact(float g, float u) {
    const float e = (float) exp(-(double) g);
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, e)), u);
}

__device__ __forceinline__ int find_group(const int32_t* __restrict__ start, int ng, int entry) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (start[mid] <= entry) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ float dot_split_acc(const uint8_t* __restrict__ w_row,
                                               const uint8_t* __restrict__ sc_row,
                                               const float* __restrict__ x_row, int K, int lane) {
    const int n_g16 = K >> 4;
    float acc = 0.0f;
    for (int g = 0; g < n_g16; ++g) {
        const uint8_t raw = w_row[(size_t) g * 8 + lane];
        const float we = e2m1_2x(raw & 0xFu);
        const float wo = e2m1_2x(raw >> 4);
        const float s = e4m3_half_signed(sc_row[g]);
        const int base = g * 16 + lane * 2;
        const float pe = __fmul_rn(we, x_row[base]);
        const float pair = __fmaf_rn(wo, x_row[base + 1], pe);
        acc = __fmaf_rn(pair, s, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot_blk_acc(const uint8_t* __restrict__ w_row,
                                             const float* __restrict__ x_row, int K, int lane) {
    const int nb = K >> 6;
    float acc = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* blk = w_row + (size_t) ib * 36;
        const int ibase = ib * 64;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float s = ue4m3_half(blk[q]);
            const uint8_t raw = blk[4 + q * 8 + lane];
            const float wl = e2m1_2x(raw & 0xFu);
            const float wh = e2m1_2x(raw >> 4);
            const int base = ibase + q * 16;
            const float pl = __fmul_rn(wl, x_row[base + lane]);
            const float pair = __fmaf_rn(wh, x_row[base + 8 + lane], pl);
            acc = __fmaf_rn(pair, s, acc);
        }
    }
    return acc;
}

__global__ void __launch_bounds__(kBlockThreads)
split_gu_repro_kernel(TilePlan p, int hidden, int ff, const float* __restrict__ x, float* __restrict__ h_f32) {
    const int ng = *p.n_groups;
    if (ng <= 0) return;
    const int entry = (int) blockIdx.y;
    if (entry >= p.start[ng]) return;
    const int grp = find_group(p.start, ng, entry);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(p.ptr[grp]);
    if (!blob) return;

    const float* x_row = x + (size_t) p.tok[entry] * (size_t) hidden;
    const int lane = (int) (threadIdx.x & 7u);
    const int r = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 3);
    const bool valid = r < ff;

    const size_t pc = (size_t) hidden * (size_t) ff / 2;
    const size_t ps = pc / 8;
    const size_t ws = (size_t) hidden >> 1;
    const size_t ss = (size_t) hidden >> 4;
    const uint8_t* gw = blob + pc;
    const uint8_t* uw = blob + 2 * pc;
    const uint8_t* gs = blob + 3 * pc + ps;
    const uint8_t* us = blob + 3 * pc + 2 * ps;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * pc + 3 * ps);

    float acc_g = 0.0f, acc_u = 0.0f;
    if (valid) {
        acc_g = dot_split_acc(gw + (size_t) r * ws, gs + (size_t) r * ss, x_row, hidden, lane);
        acc_u = dot_split_acc(uw + (size_t) r * ws, us + (size_t) r * ss, x_row, hidden, lane);
    }
    const float gv = __fmul_rn(hsum8_lane(acc_g), tail[0]);
    const float uv = __fmul_rn(hsum8_lane(acc_u), tail[1]);
    if (valid && lane == 0) h_f32[(size_t) entry * (size_t) ff + (size_t) r] = swiglu_exact(gv, uv);
}

__global__ void __launch_bounds__(kBlockThreads)
split_down_repro_kernel(TilePlan p, int hidden, int ff, const float* __restrict__ h_f32, float* __restrict__ y) {
    const int ng = *p.n_groups;
    if (ng <= 0) return;
    const int entry = (int) blockIdx.y;
    if (entry >= p.start[ng]) return;
    const int grp = find_group(p.start, ng, entry);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(p.ptr[grp]);
    if (!blob) return;

    const float* h_row = h_f32 + (size_t) entry * (size_t) ff;
    const int lane = (int) (threadIdx.x & 7u);
    const int r = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 3);
    const bool valid = r < hidden;

    const size_t pc = (size_t) hidden * (size_t) ff / 2;
    const size_t ps = pc / 8;
    const size_t ws = (size_t) ff >> 1;
    const size_t ss = (size_t) ff >> 4;
    const uint8_t* dw = blob;
    const uint8_t* ds = blob + 3 * pc;
    const float sd = reinterpret_cast<const float*>(blob + 3 * pc + 3 * ps)[2];

    const float acc = valid ? dot_split_acc(dw + (size_t) r * ws, ds + (size_t) r * ss, h_row, ff, lane) : 0.0f;
    const float out = __fmul_rn(hsum8_lane(acc), sd);
    if (valid && lane == 0) y[(size_t) p.dst[entry] * (size_t) hidden + (size_t) r] = out;
}

__global__ void __launch_bounds__(kBlockThreads)
blk_gu_repro_kernel(TilePlan p, int hidden, int ff, const float* __restrict__ x, float* __restrict__ h_f32) {
    const int ng = *p.n_groups;
    if (ng <= 0) return;
    const int entry = (int) blockIdx.y;
    if (entry >= p.start[ng]) return;
    const int grp = find_group(p.start, ng, entry);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(p.ptr[grp]);
    if (!blob) return;

    const float* x_row = x + (size_t) p.tok[entry] * (size_t) hidden;
    const int lane = (int) (threadIdx.x & 7u);
    const int r = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 3);
    const bool valid = r < ff;

    const size_t gu_row = (size_t) (hidden >> 6) * 36u;
    const size_t d_row = (size_t) (ff >> 6) * 36u;
    const size_t up_off = (size_t) ff * gu_row;
    const size_t tail_off = 2 * up_off + (size_t) hidden * d_row;
    const float* tail = reinterpret_cast<const float*>(blob + tail_off);

    float acc_g = 0.0f, acc_u = 0.0f;
    if (valid) {
        acc_g = dot_blk_acc(blob + (size_t) r * gu_row, x_row, hidden, lane);
        acc_u = dot_blk_acc(blob + up_off + (size_t) r * gu_row, x_row, hidden, lane);
    }
    const float gv = __fmul_rn(hsum8_lane(acc_g), tail[0]);
    const float uv = __fmul_rn(hsum8_lane(acc_u), tail[1]);
    if (valid && lane == 0) h_f32[(size_t) entry * (size_t) ff + (size_t) r] = swiglu_exact(gv, uv);
}

__global__ void __launch_bounds__(kBlockThreads)
blk_down_repro_kernel(TilePlan p, int hidden, int ff, const float* __restrict__ h_f32, float* __restrict__ y) {
    const int ng = *p.n_groups;
    if (ng <= 0) return;
    const int entry = (int) blockIdx.y;
    if (entry >= p.start[ng]) return;
    const int grp = find_group(p.start, ng, entry);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(p.ptr[grp]);
    if (!blob) return;

    const float* h_row = h_f32 + (size_t) entry * (size_t) ff;
    const int lane = (int) (threadIdx.x & 7u);
    const int r = (int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 3);
    const bool valid = r < hidden;

    const size_t gu_row = (size_t) (hidden >> 6) * 36u;
    const size_t d_row = (size_t) (ff >> 6) * 36u;
    const size_t down_off = 2 * (size_t) ff * gu_row;
    const size_t tail_off = down_off + (size_t) hidden * d_row;
    const float sd = reinterpret_cast<const float*>(blob + tail_off)[2];

    const float acc = valid ? dot_blk_acc(blob + down_off + (size_t) r * d_row, h_row, ff, lane) : 0.0f;
    const float out = __fmul_rn(hsum8_lane(acc), sd);
    if (valid && lane == 0) y[(size_t) p.dst[entry] * (size_t) hidden + (size_t) r] = out;
}

}  // namespace

void expert_tile_repro(const Experts& e, const TilePlan& p, const float* x, int rows, float* h_f32, float* y,
                       void* stream) {
    if (p.pairs <= 0 || rows <= 0) return;
    const bool is_split = e.type == kTypeNvfp4Split;
    const bool is_blk = e.type == kTypeNvfp4;
    const bool dims_ok = is_split ? (e.hidden > 0 && e.ff > 0 && (e.hidden % 16) == 0 && (e.ff % 16) == 0)
                                  : (is_blk && e.hidden > 0 && e.ff > 0 && (e.hidden % 64) == 0 && (e.ff % 64) == 0);
    if (!dims_ok || !x || !h_f32 || !y || !p.ptr || !p.start || !p.n_groups || !p.dst || !p.tok) {
        basalt::log::error("basalt", "expert_tile_repro: invalid args (type %d, hidden %d, ff %d, pairs %d)",
                           e.type, e.hidden, e.ff, p.pairs);
        std::abort();
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const dim3 gu_grid((unsigned) ((e.ff + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) p.pairs);
    const dim3 dn_grid((unsigned) ((e.hidden + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) p.pairs);
    if (is_split) {
        split_gu_repro_kernel<<<gu_grid, kBlockThreads, 0, s>>>(p, e.hidden, e.ff, x, h_f32);
        check_repro("expert_tile_repro split_gu");
        split_down_repro_kernel<<<dn_grid, kBlockThreads, 0, s>>>(p, e.hidden, e.ff, h_f32, y);
        check_repro("expert_tile_repro split_down");
    } else {
        blk_gu_repro_kernel<<<gu_grid, kBlockThreads, 0, s>>>(p, e.hidden, e.ff, x, h_f32);
        check_repro("expert_tile_repro blk_gu");
        blk_down_repro_kernel<<<dn_grid, kBlockThreads, 0, s>>>(p, e.hidden, e.ff, h_f32, y);
        check_repro("expert_tile_repro blk_down");
    }
}

void decode_experts_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h16,
                         float* h_repro, float* y, bool residency_exact, void* stream) {
    if (p.pairs <= 0) return;
    if (residency_exact && h_repro != nullptr && (e.type == kTypeNvfp4Split || e.type == kTypeNvfp4)) {
        expert_tile_repro(e, p, x, rows, h_repro, y, stream);
        return;
    }
    gate_up_tile(e, p, x, rows, xh, h16, stream);
    down_tile(e, p, h16, y, stream);
}

}  // namespace basalt::kernels::moe
