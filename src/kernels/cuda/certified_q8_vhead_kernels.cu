// src/kernels/cuda/certified_q8_vhead_kernels.cu - GPU kernels for CertifiedQ8LmHead (target: kernels).
// Dedicated TU (nvcc --time <= 120s). Uses standard IEEE FP32/FP64 math exclusively (zero __expf / --use_fast_math).
#include "basalt/kernels/certified_q8_vhead.hpp"

#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kBlockQ8 = 64;
constexpr int kHotTileH = 1024;   // 8 * 1024 * 4 = 32 KiB SMEM for M_chunk <= 8 (H2C-2)
constexpr int kHotMaxM = 8;
constexpr int kWarpsPerBlock = 4;
constexpr float kUf32 = 5.9604644775390625e-8f;   // 2^-24

void vhead_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__device__ __forceinline__ float bf16_to_f32(uint16_t raw) { return __bfloat162float(__ushort_as_bfloat16(raw)); }
__device__ __forceinline__ float maybe_round_bf16(float x, bool round_bf16) {
    return round_bf16 ? __bfloat162float(__float2bfloat16_rn(x)) : x;
}
__device__ __forceinline__ bool mask64_allows(const uint64_t* mask64, int v) {
    if (!mask64) return true;
    const uint64_t w = mask64[v >> 6];
    return w != 0ULL && ((w >> (v & 63)) & 1ULL) != 0ULL;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

/// Offline Block-64 symmetric INT8 quantization + exact Cauchy-Schwarz residual L2 + FP16-ceil (P0-06 overflow flag).
__global__ void k_quantize_tail_block64(const uint16_t* __restrict__ w_bf16, int V_tail, int H, int n_blocks,
                                        int8_t* __restrict__ w_q8, uint16_t* __restrict__ w_scale_fp16,
                                        float* __restrict__ err_l2_f32, uint16_t* __restrict__ err_l2_fp16,
                                        int* __restrict__ overflow_flag) {
    const size_t wid = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int) (threadIdx.x & 31);
    if (wid >= (size_t) V_tail * (size_t) n_blocks) return;

    const int r = (int) (wid / (size_t) n_blocks), b = (int) (wid % (size_t) n_blocks);
    const int c0 = b * kBlockQ8 + lane * 2;
    const uint16_t* wrow = w_bf16 + (size_t) r * H;
    const float w0 = c0 < H ? bf16_to_f32(wrow[c0]) : 0.0f;
    const float w1 = (c0 + 1) < H ? bf16_to_f32(wrow[c0 + 1]) : 0.0f;
    const bool blk_bad = __ballot_sync(0xFFFFFFFFu, !isfinite(w0) || !isfinite(w1)) != 0u;
    float amax = fmaxf(fabsf(w0), fabsf(w1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));

    const float s_raw = (!blk_bad && amax > 0.0f) ? fminf(amax / 127.0f, 65504.0f) : 0.0f;
    const __half s_h = __float2half_rn(s_raw);
    const float s = __half2float(s_h), inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
    auto quant = [&](float w) -> int8_t {
        if (s <= 0.0f || !isfinite(w)) return 0;
        const float q = rintf(w * inv_s);
        return (int8_t) (q > 127.0f ? 127.0f : (q < -127.0f ? -127.0f : q));
    };
    const int8_t q0 = c0 < H ? quant(w0) : 0, q1 = (c0 + 1) < H ? quant(w1) : 0;
    int8_t* qrow = w_q8 + (size_t) r * H;
    if (c0 < H) qrow[c0] = q0;
    if (c0 + 1 < H) qrow[c0 + 1] = q1;

    const float d0 = c0 < H ? (w0 - (float) q0 * s) : 0.0f, d1 = (c0 + 1) < H ? (w1 - (float) q1 * s) : 0.0f;
    const float res_sq = warp_sum(d0 * d0 + d1 * d1), w_sq = warp_sum(w0 * w0 + w1 * w1);
    if (lane == 0) {
        w_scale_fp16[wid] = __half_as_ushort(s_h);
        const double fp_slack = (double) (H + 8) * (double) kUf32;
        const double err_d = (blk_bad || !isfinite(res_sq) || !isfinite(w_sq))
                                 ? (double) INFINITY
                                 : (sqrt((double) res_sq) * (1.0 + fmax(1e-5, fp_slack)) + fp_slack * sqrt((double) w_sq));
        const float err_f = isfinite((float) err_d) ? nextafterf((float) err_d, INFINITY) : INFINITY;
        err_l2_f32[wid] = err_f;
        if (!isfinite(err_f) || err_f > 65504.0f) {
            if (overflow_flag) atomicOr(overflow_flag, 1);
            err_l2_fp16[wid] = __half_as_ushort(__float2half_rn(65504.0f));
        } else {
            err_l2_fp16[wid] = __half_as_ushort(__float2half_ru(err_f));
        }
    }
}

/// H2C-2 exact FP32 V_hot BF16 GEMM (H_tile=1024, 32 KiB SMEM for M <= 8, coalesced uint4 loads, mask64 early-out).
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
k_hybrid_hot_bf16_gemm_f32(const float* __restrict__ x_f32, const uint16_t* __restrict__ w_hot_bf16, int M, int V_hot,
                           int H, float* __restrict__ out_f32, int out_stride, bool round_x_bf16,
                           const uint64_t* __restrict__ mask64) {
    __shared__ float sx[kHotMaxM][kHotTileH];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int v = (int) blockIdx.x * kWarpsPerBlock + warp;
    const bool valid_v = v < V_hot, allowed = valid_v && mask64_allows(mask64, v);
    if (__syncthreads_or(allowed) == 0) {
        if (valid_v && lane == 0) for (int m = 0; m < M; ++m) out_f32[(size_t) m * out_stride + v] = -INFINITY;
        return;
    }

    float acc[kHotMaxM] = {};
    const uint16_t* wrow = valid_v ? (w_hot_bf16 + (size_t) v * H) : nullptr;
    const bool aligned8 = ((H & 7) == 0) && (((uintptr_t) wrow & 15u) == 0u);
    for (int h0 = 0; h0 < H; h0 += kHotTileH) {
        const int hlen = (H - h0) < kHotTileH ? (H - h0) : kHotTileH;
        for (int m = 0; m < M; ++m) {
            const float* xm = x_f32 + (size_t) m * H + h0;
            for (int i = tid; i < hlen; i += kWarpsPerBlock * 32) sx[m][i] = maybe_round_bf16(xm[i], round_x_bf16);
        }
        __syncthreads();
        if (allowed) {
            if (aligned8) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wrow + h0);
                for (int iv = lane; iv < (hlen >> 3); iv += 32) {
                    const uint4 pack = w4[iv];
                    const uint16_t* h8 = reinterpret_cast<const uint16_t*>(&pack);
                    float wv[8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) wv[k] = bf16_to_f32(h8[k]);
                    const int base = iv << 3;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = &sx[m][base];
                        float s = acc[m];
#pragma unroll
                        for (int k = 0; k < 8; ++k) s = fmaf(wv[k], xm[k], s);
                        acc[m] = s;
                    }
                }
            } else {
                for (int i = lane; i < hlen; i += 32) {
                    const float wv = bf16_to_f32(wrow[h0 + i]);
                    for (int m = 0; m < M; ++m) acc[m] = fmaf(wv, sx[m][i], acc[m]);
                }
            }
        }
        __syncthreads();
    }
    if (valid_v) {
        for (int m = 0; m < M; ++m) {
            const float s = allowed ? warp_sum(acc[m]) : -INFINITY;
            if (lane == 0) out_f32[(size_t) m * out_stride + v] = s;
        }
    }
}

/// V_tail Block-64 symmetric INT8 GEMM + per-row Cauchy-Schwarz/Higham error certificate (mask64 early-out).
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
k_hybrid_tail_q8_gemm_f32(const float* __restrict__ x_f32, const int8_t* __restrict__ w_q8,
                          const uint16_t* __restrict__ w_scale_fp16, const void* __restrict__ err_l2, bool err_l2_fp32,
                          int M, int V_hot, int V_tail, int H, int n_blocks, float* __restrict__ out_f32, int out_stride,
                          float* __restrict__ eps_out_f32, bool round_x_bf16, const uint64_t* __restrict__ mask64) {
    __shared__ float sx[kHotMaxM][kHotTileH];
    __shared__ float x_blk_l2[kHotMaxM][kHotTileH / kBlockQ8];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x * kWarpsPerBlock + warp, v = V_hot + r;
    const bool valid_r = r < V_tail, allowed = valid_r && mask64_allows(mask64, v);
    if (__syncthreads_or(allowed) == 0) {
        if (valid_r && lane == 0) {
            for (int m = 0; m < M; ++m) {
                out_f32[(size_t) m * out_stride + v] = -INFINITY;
                if (eps_out_f32) eps_out_f32[(size_t) m * V_tail + r] = 0.0f;
            }
        }
        return;
    }

    float acc[kHotMaxM] = {}, err_sum[kHotMaxM] = {};
    const int8_t* qrow = valid_r ? (w_q8 + (size_t) r * H) : nullptr;
    const uint16_t* srow = valid_r ? (w_scale_fp16 + (size_t) r * n_blocks) : nullptr;
    const float* erow_f32 = (valid_r && err_l2_fp32) ? (static_cast<const float*>(err_l2) + (size_t) r * n_blocks) : nullptr;
    const uint16_t* erow_f16 = (valid_r && !err_l2_fp32) ? (static_cast<const uint16_t*>(err_l2) + (size_t) r * n_blocks) : nullptr;

    for (int h0 = 0; h0 < H; h0 += kHotTileH) {
        const int hlen = (H - h0) < kHotTileH ? (H - h0) : kHotTileH;
        const int b0 = h0 / kBlockQ8, tb = (hlen + kBlockQ8 - 1) / kBlockQ8;
        for (int m = 0; m < M; ++m) {
            const float* xm = x_f32 + (size_t) m * H + h0;
            for (int i = tid; i < hlen; i += kWarpsPerBlock * 32) sx[m][i] = maybe_round_bf16(xm[i], round_x_bf16);
        }
        __syncthreads();
        for (int m = 0; m < M; ++m) {
            for (int bi = warp; bi < tb; bi += kWarpsPerBlock) {
                const int c0 = bi * kBlockQ8 + lane * 2;
                const float x0 = c0 < hlen ? sx[m][c0] : 0.0f, x1 = (c0 + 1) < hlen ? sx[m][c0 + 1] : 0.0f;
                const bool xbad = __ballot_sync(0xFFFFFFFFu, !isfinite(x0) || !isfinite(x1)) != 0u;
                const float sq = warp_sum(x0 * x0 + x1 * x1);
                if (lane == 0) x_blk_l2[m][bi] = (xbad || !isfinite(sq)) ? INFINITY : sqrtf(sq);
            }
        }
        __syncthreads();
        if (allowed) {
            for (int bi = 0; bi < tb; ++bi) {
                const int b = b0 + bi, c_local = bi * kBlockQ8 + lane * 2, c_glob = h0 + c_local;
                const float q0 = c_glob < H ? (float) qrow[c_glob] : 0.0f;
                const float q1 = (c_glob + 1) < H ? (float) qrow[c_glob + 1] : 0.0f;
                const float sc = __half2float(__ushort_as_half(srow[b]));
                const float e_blk = err_l2_fp32 ? erow_f32[b] : __half2float(__ushort_as_half(erow_f16[b]));
                for (int m = 0; m < M; ++m) {
                    const float x0 = c_local < hlen ? sx[m][c_local] : 0.0f;
                    const float x1 = (c_local + 1) < hlen ? sx[m][c_local + 1] : 0.0f;
                    acc[m] = fmaf(sc, fmaf(q0, x0, q1 * x1), acc[m]);
                    if (lane == 0) {
                        const float xl = x_blk_l2[m][bi];
                        if (!isfinite(e_blk) || !isfinite(xl)) err_sum[m] = INFINITY;
                        else if (e_blk > 0.0f && xl > 0.0f) err_sum[m] = fmaf(e_blk, xl, err_sum[m]);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (valid_r) {
        const float higham_mul = 1.0f + (float) (n_blocks + 2) * kUf32;
        for (int m = 0; m < M; ++m) {
            const float s = allowed ? warp_sum(acc[m]) : -INFINITY;
            if (lane == 0) {
                out_f32[(size_t) m * out_stride + v] = s;
                if (eps_out_f32)
                    eps_out_f32[(size_t) m * V_tail + r] = allowed ? (err_sum[m] * higham_mul + fabsf(s) * kUf32 + 1e-5f) : 0.0f;
            }
        }
    }
}

/// Exact BF16 sparse row rescore for chunked survivors (<= 2048 rows per call per P1-10).
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
k_rescore_rows_bf16_f32(const float* __restrict__ x_f32, const uint16_t* __restrict__ w_bf16,
                        const int32_t* __restrict__ row_ids, int M, int n_rows, int H, float* __restrict__ out_f32,
                        bool round_x_bf16) {
    const int warp = (int) blockIdx.x * kWarpsPerBlock + ((int) threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (warp >= n_rows) return;
    const uint16_t* wrow = w_bf16 + (size_t) row_ids[warp] * H;
    float acc[kHotMaxM] = {};
    for (int i = lane; i < H; i += 32) {
        const float wv = bf16_to_f32(wrow[i]);
        for (int m = 0; m < M; ++m) acc[m] = fmaf(wv, maybe_round_bf16(x_f32[(size_t) m * H + i], round_x_bf16), acc[m]);
    }
    for (int m = 0; m < M; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0) out_f32[(size_t) m * n_rows + warp] = s;
    }
}

/// Fast GPU 1D draft-token logit scorer (< 1 ms GPU).
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
k_score_draft_logits_1d(const float* __restrict__ x_f32, const uint16_t* __restrict__ w_bf16,
                        const int32_t* __restrict__ tok_ids, int n_tok, int H, float* __restrict__ out_f32,
                        bool round_x_bf16, float logits_scaling) {
    const int idx = (int) blockIdx.x * kWarpsPerBlock + ((int) threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (idx >= n_tok) return;
    const uint16_t* wrow = w_bf16 + (size_t) tok_ids[idx] * H;
    float acc = 0.0f;
    for (int i = lane; i < H; i += 32) acc = fmaf(bf16_to_f32(wrow[i]), maybe_round_bf16(x_f32[i], round_x_bf16), acc);
    const float s = warp_sum(acc);
    if (lane == 0) {
        float y = round_x_bf16 ? __bfloat162float(__float2bfloat16_rn(s)) : s;
        if (logits_scaling != 1.0f && logits_scaling > 0.0f) y /= logits_scaling;
        out_f32[idx] = y;
    }
}

}  // namespace

void certified_q8_quantize_tail(const uint16_t* w_bf16_tail, int V_tail, int H, int8_t* w_q8, uint16_t* w_scale_fp16,
                                float* err_l2_f32, uint16_t* err_l2_fp16, int* overflow_flag_dev, void* stream) {
    if (V_tail <= 0 || H <= 0) return;
    const int nb = (H + kBlockQ8 - 1) / kBlockQ8;
    const unsigned grid = (unsigned) (((size_t) V_tail * (size_t) nb + kWarpsPerBlock - 1) / kWarpsPerBlock);
    k_quantize_tail_block64<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
        w_bf16_tail, V_tail, H, nb, w_q8, w_scale_fp16, err_l2_f32, err_l2_fp16, overflow_flag_dev);
    vhead_check("certified_q8_quantize_tail");
}

void certified_q8_hot_bf16_gemm_f32(const float* x_f32, const uint16_t* w_hot_bf16, int M, int V_hot, int H,
                                    float* out_f32, int out_stride, bool round_x_bf16, const uint64_t* mask64, void* stream) {
    if (M <= 0 || V_hot <= 0 || H <= 0) return;
    const int ld = out_stride > 0 ? out_stride : V_hot;
    const unsigned grid = (unsigned) ((V_hot + kWarpsPerBlock - 1) / kWarpsPerBlock);
    for (int m0 = 0; m0 < M; m0 += kHotMaxM) {
        const int mc = (M - m0) < kHotMaxM ? (M - m0) : kHotMaxM;
        k_hybrid_hot_bf16_gemm_f32<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
            x_f32 + (size_t) m0 * H, w_hot_bf16, mc, V_hot, H, out_f32 + (size_t) m0 * ld, ld, round_x_bf16, mask64);
    }
    vhead_check("certified_q8_hot_bf16_gemm_f32");
}

void certified_q8_tail_q8_gemm_f32(const float* x_f32, const int8_t* w_q8, const uint16_t* w_scale_fp16,
                                   const void* err_l2, bool err_l2_fp32, int M, int V_hot, int V_tail, int H,
                                   float* out_f32, float* eps_out_f32, bool round_x_bf16, const uint64_t* mask64, void* stream) {
    if (M <= 0 || V_tail <= 0 || H <= 0) return;
    const int nb = (H + kBlockQ8 - 1) / kBlockQ8, V = V_hot + V_tail;
    const unsigned grid = (unsigned) ((V_tail + kWarpsPerBlock - 1) / kWarpsPerBlock);
    for (int m0 = 0; m0 < M; m0 += kHotMaxM) {
        const int mc = (M - m0) < kHotMaxM ? (M - m0) : kHotMaxM;
        k_hybrid_tail_q8_gemm_f32<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
            x_f32 + (size_t) m0 * H, w_q8, w_scale_fp16, err_l2, err_l2_fp32, mc, V_hot, V_tail, H, nb,
            out_f32 + (size_t) m0 * V, V, eps_out_f32 ? (eps_out_f32 + (size_t) m0 * V_tail) : nullptr, round_x_bf16, mask64);
    }
    vhead_check("certified_q8_tail_q8_gemm_f32");
}

void certified_q8_rescore_rows_bf16_f32(const float* x_f32, const uint16_t* w_bf16, const int32_t* row_ids, int M,
                                        int n_rows, int H, float* out_f32, bool round_x_bf16, void* stream) {
    if (M <= 0 || n_rows <= 0 || H <= 0) return;
    const unsigned grid = (unsigned) ((n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    for (int m0 = 0; m0 < M; m0 += kHotMaxM) {
        const int mc = (M - m0) < kHotMaxM ? (M - m0) : kHotMaxM;
        k_rescore_rows_bf16_f32<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
            x_f32 + (size_t) m0 * H, w_bf16, row_ids, mc, n_rows, H, out_f32 + (size_t) m0 * n_rows, round_x_bf16);
    }
    vhead_check("certified_q8_rescore_rows_bf16_f32");
}

void certified_q8_score_draft_logits_1d(const float* x_f32, const uint16_t* w_bf16, const int32_t* tok_ids, int n_tok,
                                        int H, float* out_f32, bool round_x_bf16, float logits_scaling, void* stream) {
    if (n_tok <= 0 || H <= 0) return;
    const unsigned grid = (unsigned) ((n_tok + kWarpsPerBlock - 1) / kWarpsPerBlock);
    k_score_draft_logits_1d<<<grid, kWarpsPerBlock * 32, 0, (cudaStream_t) stream>>>(
        x_f32, w_bf16, tok_ids, n_tok, H, out_f32, round_x_bf16, logits_scaling);
    vhead_check("certified_q8_score_draft_logits_1d");
}

}  // namespace basalt::kernels
