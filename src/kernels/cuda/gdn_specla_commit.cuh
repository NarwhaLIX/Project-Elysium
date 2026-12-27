// src/kernels/cuda/gdn_specla_commit.cuh - TreeWY + SpecLA single-pass rank-a deferred commit device helpers.
//
// Replaces compact_tree_rec + sequential gdn_commit with a SINGLE read + SINGLE write of S_state[S][h_v][S]
// directly along any arbitrary accepted tree path acc_path[0..a-1] (0 kv_mem reductions, 100% CUDA-graph capturable
// via device pointers d_n_acc / d_acc_path / d_parent / d_anc_mask):
//
//   S_new[h, k, v] = exp(G_end) * S_base[h, k, v]
//                  + sum_{j=0}^{a-1} (exp(G_end - G_{p_j}) * k_hat_{p_j}[h, k]) * v_tilde_{p_j}[h, v]
//
// Uses standard IEEE expf() exclusively (zero __expf fast-math approximations per P1-01).
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::specla_dev {

constexpr int kStateS = 128;
constexpr int kRowGroups = 4;
constexpr int kRowsPerGroup = kStateS / kRowGroups;   // 32
constexpr int kMaxAcc = 32;                           // matches Basalt's 32-node DraftTree

/// Path-indexed conv1d history update: writes the last 3 entries of
/// [hist[0..2] | qkv[p_0], qkv[p_1], ..., qkv[p_{a-1}]] in-place for channel `c`.
/// Exact 0-ULP equivalence to walking 3 steps back along acc_path into raw_qkv_buf / old conv_state.
__device__ __forceinline__ void gdn_specla_conv_commit_ch(float* __restrict__ hist, const float* __restrict__ qkv,
                                                          int C, int a, const int32_t* __restrict__ acc_path, int c) {
    if (c >= C || a <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = a + j;   // index into [hist(3) | qkv(p_0..p_{a-1})]
        if (src < 3) {
            seq[j] = hist[c * 3 + src];
        } else {
            const int node = acc_path != nullptr ? acc_path[src - 3] : (src - 3);
            seq[j] = qkv[(size_t) node * C + c];
        }
    }
    hist[c * 3 + 0] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

/// Shared memory layout for one rank-a SpecLA state block (128 threads = 4 warps x 32 lanes).
/// 32 * 128 * 4 (16 KiB) + 32 * 32 * 4 (4 KiB) + 32 * 8 (256 B) = 20.25 KiB <= 48 KiB SMEM.
template <int MAX_A>
struct SpeclaSmem {
    float sk[MAX_A][kStateS];   // w_j * k_hat_{p_j}[r], r in [0, 128)
    float sv[MAX_A][32];        // v_tilde_{p_j}[col], 32 contiguous columns for this cblk
    float w[MAX_A];             // expf(G_end - G_{p_j}), computed once per item by thread 0
    float alpha_base;           // expf(G_end)
    int32_t path[MAX_A];        // accepted node indices p_0..p_{a-1} (loaded once per kernel)
};

/// Prefetched register inputs for one SpecLA state item so global reads overlap the prior item's math.
template <int MAX_A>
struct SpeclaPre {
    float s[kRowsPerGroup];
    float k[MAX_A];
    float v[MAX_A];
};

template <int MAX_A>
__device__ __forceinline__ void specla_pre_load(const GdnSpeclaCommitArgs& args, int per_layer, int a, int i,
                                                const int32_t* path, SpeclaPre<MAX_A>& p) {
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const int lane = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * 32 + lane;
    const int col = cblk * 32 + lane;
    const int qk = kStateS * args.h_k;
    const int qh = head % args.h_k;
    const size_t vd = (size_t) kStateS * args.h_v;
    const float* h_l = args.h + (size_t) l * args.h_stride;
    const float* vt_l = args.v_tilde + (size_t) l * args.v_stride;
#pragma unroll
    for (int t = 0; t < MAX_A; ++t) {
        if (t >= a) break;
        const int pj = path[t];
        p.k[t] = h_l[(size_t) pj * args.C + qk + qh * kStateS + tid];
        if (rg == 0) p.v[t] = vt_l[(size_t) pj * vd + (size_t) head * kStateS + col];
    }
    const float* base = args.state + (size_t) l * args.state_stride + ((size_t) (rg * kRowsPerGroup) * args.h_v + head) * kStateS + col;
    const size_t row_stride = (size_t) args.h_v * kStateS;
#pragma unroll
    for (int r = 0; r < kRowsPerGroup; ++r) p.s[r] = base[r * row_stride];
}

/// Single-pass rank-a SpecLA state update on prefetched registers (zero redundant expf, 3 uniform barriers).
template <int MAX_A>
__device__ __forceinline__ void specla_pre_run(const GdnSpeclaCommitArgs& args, int per_layer, int a, int i,
                                               SpeclaPre<MAX_A>& p, SpeclaSmem<MAX_A>& sm) {
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const int lane = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * 32 + lane;
    const int col = cblk * 32 + lane;
    const float* g_l = args.gate != nullptr ? (args.gate + (size_t) l * args.gb_stride) : nullptr;
    const float* cg_l = args.cum_g != nullptr ? (args.cum_g + (size_t) l * args.gb_stride) : nullptr;

    __syncthreads();
    const bool step_exact = (g_l != nullptr);
    if (step_exact) {
        if (tid < a) sm.w[tid] = expf(g_l[(size_t) sm.path[tid] * args.h_v + head]);
    } else if (tid == 0) {
        const float g_end = cg_l[(size_t) sm.path[a - 1] * args.h_v + head];
        sm.alpha_base = expf(g_end);
        for (int t = 0; t < a; ++t) {
            const float diff = g_end - cg_l[(size_t) sm.path[t] * args.h_v + head];
            sm.w[t] = (t == a - 1) ? 1.0f : (isnan(diff) ? 0.0f : expf(diff));
        }
    }
    __syncthreads();

#pragma unroll
    for (int t = 0; t < MAX_A; ++t) {
        if (t >= a) break;
        sm.sk[t][tid] = step_exact ? p.k[t] : (sm.w[t] * p.k[t]);
        if (rg == 0) sm.sv[t][lane] = p.v[t];
    }
    __syncthreads();

    float* base = args.state + (size_t) l * args.state_stride + ((size_t) (rg * kRowsPerGroup) * args.h_v + head) * kStateS + col;
    const size_t row_stride = (size_t) args.h_v * kStateS;
    const int r0 = rg * kRowsPerGroup;
    if (step_exact) {
#pragma unroll
        for (int r = 0; r < kRowsPerGroup; ++r) {
            float acc = p.s[r];
#pragma unroll
            for (int t = 0; t < MAX_A; ++t) {
                if (t >= a) break;
                acc = fmaf(sm.w[t], acc, sm.sk[t][r0 + r] * sm.sv[t][lane]);
            }
            base[r * row_stride] = acc;
        }
    } else {
        const float alpha_base = sm.alpha_base;
#pragma unroll
        for (int r = 0; r < kRowsPerGroup; ++r) {
            float acc = alpha_base * p.s[r];
#pragma unroll
            for (int t = 0; t < MAX_A; ++t) {
                if (t >= a) break;
                acc = fmaf(sm.sk[t][r0 + r], sm.sv[t][lane], acc);
            }
            base[r * row_stride] = acc;
        }
    }
}

/// Grid-stride persistent worker body with software-pipelined state prefetch across all n_layers.
template <int MAX_A>
__device__ __forceinline__ void specla_commit_layers_body(const GdnSpeclaCommitArgs& args, int a, int conv_blocks) {
    __shared__ SpeclaSmem<MAX_A> sm;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < a) sm.path[tid] = args.d_acc_path != nullptr ? args.d_acc_path[tid] : tid;
    __syncthreads();

    const int per_state = args.h_v * (kStateS / 32);
    const int per_layer = per_state + conv_blocks;
    const int total = per_layer * args.n_layers;
    const int step = gridDim.x;
    const bool do_state = args.conv_only == 0;

    SpeclaPre<MAX_A> cur, nxt;
    bool cur_state = do_state && (int) blockIdx.x < total && (int) blockIdx.x % per_layer < per_state;
    if (cur_state) specla_pre_load<MAX_A>(args, per_layer, a, (int) blockIdx.x, sm.path, cur);
    for (int i = (int) blockIdx.x; i < total; i += step) {
        const int in = i + step;
        const bool next_state = do_state && in < total && in % per_layer < per_state;
        if (!do_state && i % per_layer < per_state) continue;
        if (next_state) specla_pre_load<MAX_A>(args, per_layer, a, in, sm.path, nxt);
        if (cur_state) {
            specla_pre_run<MAX_A>(args, per_layer, a, i, cur, sm);
        } else {
            const int l = i / per_layer, j = i - l * per_layer;
            const int c = (j - per_state) * 32 * kRowGroups + tid;
            float* hist = args.state + (size_t) l * args.state_stride + (size_t) kStateS * args.h_v * kStateS;
            const float* qkv = args.qkv + (size_t) l * args.h_stride;
            gdn_specla_conv_commit_ch(hist, qkv, args.C, a, sm.path, c);
        }
        cur_state = next_state;
        if (next_state) cur = nxt;
    }
}

}  // namespace basalt::kernels::specla_dev
