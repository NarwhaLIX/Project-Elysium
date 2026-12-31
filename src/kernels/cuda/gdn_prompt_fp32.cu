// src/kernels/cuda/gdn_prompt_fp32.cu - pure-FP32 GDN prefill default (L^-1 WY-16, exact IEEE expf, zero TF32/BF16 MMA).
// Supports (k_heads, v_heads) in {(8,16), (16,32), (16,48), (16,64)} with state size 128 and 4-tap causal conv.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace basalt::kernels {
namespace detail { const GdnRowAmaxHook* gdn_row_amax_hook_get(); }

namespace {

constexpr int S = 128, CK = 16, kMaxSliceChunks = 32, NTH = 256, kNormWarps = 16;
template <int HK, int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }

struct alignas(256) QkChunkFp32 { float q[CK * S], k[CK * S]; };
struct alignas(128) ControlFp32 { float solve[CK * CK], mqk[CK * CK], prefix[CK], suffix[CK]; };
static_assert(sizeof(QkChunkFp32) == 16384 && sizeof(ControlFp32) == 2176, "fp32 packet sizes");

__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float sigm_fp32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float conv_silu_fp32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = fmaf(x, w[3], fmaf(v2, w[2], fmaf(v1, w[1], v0 * w[0])));
    return s / (1.0f + expf(-s));
}

template <int G> struct alignas(16) PrepareSmemFp32 {
    float q[CK][S + 4];          // 8,448 B (stride 132 = 16B-aligned float4 + 0 bank conflicts)
    float k[CK][S + 4];          // 8,448 B
    float gram_kk[CK][CK + 1];   // 1,088 B
    float gram_qk[CK][CK + 1];   // 1,088 B
    float lower[G][CK][CK + 1];  // <= 4,352 B (G <= 4)
    float prefix_g[G][CK];       // <= 256 B
    float beta_s[G][CK];         // <= 256 B
    float sumsq[NTH / 32][CK];   //   512 B
};
static_assert(sizeof(PrepareSmemFp32<4>) <= 26 * 1024, "PrepareSmemFp32 fits 4 CTAs/SM static SMEM");

template <class In, int HK, int HV>
__global__ void __launch_bounds__(NTH, 4)
gdn_fp32_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv, const float* __restrict__ conv_w,
                        const float* __restrict__ gate, const float* __restrict__ beta, float eps, int t0, int slice_T,
                        QkChunkFp32* __restrict__ qk_out, ControlFp32* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HK, HV>(), G = HV / HK;
    static_assert(CK * G <= 64, "gdn_fp32_prepare_kernel assumes at most 64 decay lanes");
    __shared__ PrepareSmemFp32<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK, chunks = (slice_T + CK - 1) / CK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
    QkChunkFp32* qk_dst = qk_out + (int64_t) qh * chunks + chunk;

    // Phase 1: 4-tap causal conv + SiLU + L2 norm for Q and K (2 barriers)
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto in_at = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = in_at(start - 3), x1 = in_at(start - 2), x2 = in_at(start - 1);

    float v[CK];
    if (start >= 3 && length == CK) {
        const In* qp = qkv + (int64_t) start * C + ch;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float x = ld1(qp + (int64_t) r * C);
            v[r] = conv_silu_fp32(x0, x1, x2, x, w);
            x0 = x1; x1 = x2; x2 = x;
            float sq = v[r] * v[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) sm.sumsq[warp][r] = sq;
        }
    } else {
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
            v[r] = r < length ? conv_silu_fp32(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
            float sq = v[r] * v[r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) sm.sumsq[warp][r] = sq;
        }
    }
    __syncthreads();
    const int w0 = tid < S ? 0 : 4;
    const int lane16 = lane & 15;
    const float inv = rsqrtf(sm.sumsq[w0][lane16] + sm.sumsq[w0 + 1][lane16] +
                             sm.sumsq[w0 + 2][lane16] + sm.sumsq[w0 + 3][lane16] + eps);
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float inv_r = __shfl_sync(0xffffffffu, inv, r);
        const float val = r < length ? v[r] * inv_r : 0.0f;
        if (tid < S) {
            sm.q[r][col] = val;
            qk_dst->q[r * S + col] = val;
        } else {
            sm.k[r][col] = val;
            qk_dst->k[r * S + col] = val;
        }
    }
    __syncthreads();

    // Phase 2: Gram K K^T and Q K^T purely from SMEM via float4 LDS.128 (unconditional stores for initcheck)
    {
        const int r = tid >> 4, c = tid & 15;
        float kk = 0.0f, qk = 0.0f;
        if (r >= c && r < length) {
            const float4* kr = reinterpret_cast<const float4*>(sm.k[r]);
            const float4* kc = reinterpret_cast<const float4*>(sm.k[c]);
            const float4* qr = reinterpret_cast<const float4*>(sm.q[r]);
#pragma unroll 4
            for (int d = 0; d < S / 4; ++d) {
                const float4 a = kr[d], b = kc[d], qv = qr[d];
                kk = fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, kk))));
                qk = fmaf(qv.w, b.w, fmaf(qv.z, b.z, fmaf(qv.y, b.y, fmaf(qv.x, b.x, qk))));
            }
        }
        sm.gram_kk[r][c] = kk;
        sm.gram_qk[r][c] = qk;
    }

    // Phase 3a: Parallel G-head warp-segmented inclusive prefix scan (shared Barrier 3 with Phase 2)
    if (tid < G * CK) {
        const int j = tid / CK, i = tid % CK, head = qh + j * HK;
        const int live = min(32, G * CK - 32 * warp);
        const unsigned mask = (live == 32) ? 0xffffffffu : ((1u << live) - 1u);
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta_s[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix_g[j][i] = g;
        const float g_last = __shfl_sync(mask, g, CK - 1, CK);
        ControlFp32* ctl_j = ctl_out + (int64_t) head * chunks + chunk;
        ctl_j->prefix[i] = i < length ? expf(g) : 0.0f;
        ctl_j->suffix[i] = i < length ? expf(g_last - g) : 0.0f;
    }
    __syncthreads();

    // Phase 3b: Parallel G-head decay and strictly lower-triangular matrix build
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e >> 8, r = (e >> 4) & 15, c = e & 15;
        ControlFp32* ctl_j = ctl_out + (int64_t) (qh + j * HK) * chunks + chunk;
        const bool active = r >= c && r < length;
        const float dec = active ? expf(sm.prefix_g[j][r] - sm.prefix_g[j][c]) : 0.0f;
        sm.lower[j][r][c] = (r > c && r < length) ? sm.beta_s[j][r] * dec * sm.gram_kk[r][c] : 0.0f;
        ctl_j->mqk[r * CK + c] = active ? dec * sm.gram_qk[r][c] : 0.0f;
    }
    __syncthreads();

    // Phase 3c: Parallel G * CK triangular solve (compile-time constant inner bounds -> LOCAL:0)
    if (tid < G * CK) {
        const int j = tid / CK, c = tid % CK;
        ControlFp32* ctl_j = ctl_out + (int64_t) (qh + j * HK) * chunks + chunk;
        const float b_c = sm.beta_s[j][c];
        float col_v[CK] = {};
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float val = (r == c && r < length) ? 1.0f : 0.0f;
            if (r > c && r < length) {
#pragma unroll
                for (int k = 0; k < r; ++k) {
                    if (k >= c) val = fmaf(-sm.lower[j][r][k], col_v[k], val);
                }
            }
            col_v[r] = val;
            ctl_j->solve[r * CK + c] = (r >= c && r < length) ? val * b_c : 0.0f;
        }
    }
}

template <int NW> struct alignas(16) ChunkSmemFp32 {
    float k_s[CK][S];             // 8,192 B (offset 0; float4 LDS.128 = 0 bank conflicts)
    float solve[CK][CK + 1];      // 1,088 B (offset 8,192; +1 pad eliminates bank conflicts, 1088 % 16 == 0)
    float mqk[CK][CK + 1];        // 1,088 B (offset 9,280; +1 pad eliminates bank conflicts, 1088 % 16 == 0)
    float prefix[CK];             //    64 B (offset 10,368)
    float suffix[CK];             //    64 B (offset 10,432)
    float res_s[NW][CK][8];       // NW*512 B (16B-aligned per-warp row: holds v_conv, then res, then suffix*delta)
    float hist_s[NW][CK][8];      // NW*512 B (per-warp)
    float delta_s[NW][CK][8];     // NW*512 B (per-warp)
};
static_assert(sizeof(ChunkSmemFp32<4>) <= 18 * 1024, "ChunkSmemFp32 fits 5+ CTAs/SM on sm_120");

template <class In, int HK, int HV, int DV, int MIN_CTA>
__global__ void __launch_bounds__(DV * 4, MIN_CTA)
gdn_fp32_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist_in, const In* __restrict__ qkv,
                      const float* __restrict__ conv_w, const QkChunkFp32* __restrict__ qk_in,
                      const ControlFp32* __restrict__ ctl_in, float* __restrict__ y_fp32, __nv_bfloat16* __restrict__ y_bf16,
                      int t0, int slice_T) {
    constexpr int C = conv_channels<HK, HV>(), NW = DV / 8, NT = NW * 32;
    __shared__ ChunkSmemFp32<NW> sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int half = lane >> 4, k16 = lane & 15;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
    const size_t rs = (size_t) HV * S;
    const float q_scale = rsqrtf((float) S);

    // Half-warp-local 4x8 state tile: half-warp owns 4 contiguous value cols, k16 owns 8 keys (k16*4 + {0..3, 64..67})
    float s[4][8];
    const size_t st_voff = (size_t) head * S + (size_t) (vstart + warp * 8 + half * 4);
#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        const float4 sv0 = *reinterpret_cast<const float4*>(state + (size_t) (k16 * 4 + ki) * rs + st_voff);
        const float4 sv1 = *reinterpret_cast<const float4*>(state + (size_t) (64 + k16 * 4 + ki) * rs + st_voff);
        s[0][ki] = sv0.x; s[1][ki] = sv0.y; s[2][ki] = sv0.z; s[3][ki] = sv0.w;
        s[0][4 + ki] = sv1.x; s[1][4 + ki] = sv1.y; s[2][4 + ki] = sv1.z; s[3][4 + ki] = sv1.w;
    }

    // All NT = DV * 4 threads compute value conv in parallel (4 consecutive rows per thread) directly into sm.res_s
    const int vc_t = tid & (DV - 1), r_quad = (tid / DV) * 4;
    const int ch_t = 2 * HK * S + head * S + vstart + vc_t;
    const float4 wv4 = *reinterpret_cast<const float4*>(conv_w + ch_t * 4);
    const float wt[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
    const auto v_in = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch_t) : hist_in[ch_t * 3 + t + 3]; };

    const bool hi8 = (k16 & 8) != 0;
    const bool hi4 = (k16 & 4) != 0;
    const bool hi2 = (k16 & 2) != 0;
    const bool hi1 = (k16 & 1) != 0;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
        const QkChunkFp32* qk = qk_in + (int64_t) (head % HK) * chunks + chunk;
        const ControlFp32* ctl = ctl_in + (int64_t) head * chunks + chunk;

        // Step 1: Cooperative SMEM load (k_s, solve, mqk, prefix/suffix) + parallel value conv (Barrier 1 of 2)
        const auto* qk_k4 = reinterpret_cast<const float4*>(qk->k);
        auto* sm_k4 = reinterpret_cast<float4*>(sm.k_s);
#pragma unroll
        for (int i = tid; i < CK * (S / 4); i += NT) sm_k4[i] = qk_k4[i];
#pragma unroll
        for (int e = tid; e < CK * CK; e += NT) {
            sm.solve[e >> 4][e & 15] = ctl->solve[e];
            sm.mqk[e >> 4][e & 15] = ctl->mqk[e];
        }
        if (tid < CK) {
            sm.prefix[tid] = ctl->prefix[tid];
            sm.suffix[tid] = ctl->suffix[tid];
        }
        {
            const int vw = vc_t >> 3, vl = vc_t & 7;
            if (start >= 3 && length == CK) {
                const In* qp = qkv + (int64_t) (start + r_quad - 3) * C + ch_t;
                const float x0 = ld1(qp), x1 = ld1(qp + C), x2 = ld1(qp + 2 * C);
                const float x3 = ld1(qp + 3 * C), x4 = ld1(qp + 4 * C), x5 = ld1(qp + 5 * C), x6 = ld1(qp + 6 * C);
                sm.res_s[vw][r_quad + 0][vl] = conv_silu_fp32(x0, x1, x2, x3, wt);
                sm.res_s[vw][r_quad + 1][vl] = conv_silu_fp32(x1, x2, x3, x4, wt);
                sm.res_s[vw][r_quad + 2][vl] = conv_silu_fp32(x2, x3, x4, x5, wt);
                sm.res_s[vw][r_quad + 3][vl] = conv_silu_fp32(x3, x4, x5, x6, wt);
            } else if (r_quad < length) {
                float x0 = v_in(start + r_quad - 3), x1 = v_in(start + r_quad - 2), x2 = v_in(start + r_quad - 1);
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) {
                    const int r = r_quad + rr;
                    const float x3 = r < length ? v_in(start + r) : 0.0f;
                    sm.res_s[vw][r][vl] = r < length ? conv_silu_fp32(x0, x1, x2, x3, wt) : 0.0f;
                    x0 = x1; x1 = x2; x2 = x3;
                }
            } else {
#pragma unroll
                for (int rr = 0; rr < 4; ++rr) sm.res_s[vw][r_quad + rr][vl] = 0.0f;
            }
        }
        __syncthreads();

        // Step 2: 4-row batched 16-lane butterfly reduce-scatter for pred = K*S (SMEM) then hist = Q*S (L1 __ldg)
        auto reduce16 = [&](const float (&acc)[4][4]) -> float {
            float a8[2][4];
#pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    a8[rr][v] = (hi8 ? acc[rr + 2][v] : acc[rr][v]) +
                                __shfl_xor_sync(0xffffffffu, hi8 ? acc[rr][v] : acc[rr + 2][v], 8, 16);
                }
            }
            float a4[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                a4[v] = (hi4 ? a8[1][v] : a8[0][v]) + __shfl_xor_sync(0xffffffffu, hi4 ? a8[0][v] : a8[1][v], 4, 16);
            }
            float a2[2];
            a2[0] = (hi2 ? a4[2] : a4[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? a4[0] : a4[2], 2, 16);
            a2[1] = (hi2 ? a4[3] : a4[1]) + __shfl_xor_sync(0xffffffffu, hi2 ? a4[1] : a4[3], 2, 16);
            return (hi1 ? a2[1] : a2[0]) + __shfl_xor_sync(0xffffffffu, hi1 ? a2[0] : a2[1], 1, 16);
        };
        auto run_quad_k = [&](int r0) {
            float acc[4][4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float4 x0 = *reinterpret_cast<const float4*>(&sm.k_s[r0 + rr][k16 * 4]);
                const float4 x1 = *reinterpret_cast<const float4*>(&sm.k_s[r0 + rr][64 + k16 * 4]);
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float pv = fmaf(x0.w, s[v][3], fmaf(x0.z, s[v][2], fmaf(x0.y, s[v][1], x0.x * s[v][0])));
                    acc[rr][v] = fmaf(x1.w, s[v][7], fmaf(x1.z, s[v][6], fmaf(x1.y, s[v][5], fmaf(x1.x, s[v][4], pv))));
                }
            }
            const float val = reduce16(acc);
            const int rr = (k16 >> 2) & 3, vc = half * 4 + (k16 & 3);
            if (r0 + rr < length) sm.res_s[warp][r0 + rr][vc] = fmaf(-sm.prefix[r0 + rr], val, sm.res_s[warp][r0 + rr][vc]);
        };
        auto run_quad_q = [&](int r0) {
            float acc[4][4];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                const float4 x0 = __ldg(reinterpret_cast<const float4*>(&qk->q[(r0 + rr) * S + k16 * 4]));
                const float4 x1 = __ldg(reinterpret_cast<const float4*>(&qk->q[(r0 + rr) * S + 64 + k16 * 4]));
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const float pv = fmaf(x0.w, s[v][3], fmaf(x0.z, s[v][2], fmaf(x0.y, s[v][1], x0.x * s[v][0])));
                    acc[rr][v] = fmaf(x1.w, s[v][7], fmaf(x1.z, s[v][6], fmaf(x1.y, s[v][5], fmaf(x1.x, s[v][4], pv))));
                }
            }
            const float val = reduce16(acc);
            const int rr = (k16 >> 2) & 3, vc = half * 4 + (k16 & 3);
            if (r0 + rr < length) sm.hist_s[warp][r0 + rr][vc] = val;
        };
        if (length == CK) {
            for (int r0 = 0; r0 < CK; r0 += 4) run_quad_k(r0);
            for (int r0 = 0; r0 < CK; r0 += 4) run_quad_q(r0);
        } else {
            for (int r0 = 0; r0 < length; r0 += 4) run_quad_k(r0);
            for (int r0 = 0; r0 < length; r0 += 4) run_quad_q(r0);
        }
        __syncwarp();

        // Step 3a: Warp-local delta = solve * res (all 32 lanes active: 16 rows x 2 halves of 4 cols)
        float d[4] = {};
        if (k16 < length) {
            for (int c = 0; c <= k16; ++c) {
                const float sv = sm.solve[k16][c];
                const float4 rv = *reinterpret_cast<const float4*>(&sm.res_s[warp][c][half * 4]);
                d[0] = fmaf(sv, rv.x, d[0]); d[1] = fmaf(sv, rv.y, d[1]);
                d[2] = fmaf(sv, rv.z, d[2]); d[3] = fmaf(sv, rv.w, d[3]);
            }
            *reinterpret_cast<float4*>(&sm.delta_s[warp][k16][half * 4]) = make_float4(d[0], d[1], d[2], d[3]);
        }
        __syncwarp();

        // Step 3b: Warp-local out = (prefix * hist + mqk * delta) * q_scale, and res_s <- suffix * delta
        if (k16 < length) {
            const float pr = sm.prefix[k16], sf = sm.suffix[k16];
            const float4 hv = *reinterpret_cast<const float4*>(&sm.hist_s[warp][k16][half * 4]);
            float o[4] = {pr * hv.x, pr * hv.y, pr * hv.z, pr * hv.w};
            for (int c = 0; c <= k16; ++c) {
                const float mv = sm.mqk[k16][c];
                const float4 dv = *reinterpret_cast<const float4*>(&sm.delta_s[warp][c][half * 4]);
                o[0] = fmaf(mv, dv.x, o[0]); o[1] = fmaf(mv, dv.y, o[1]);
                o[2] = fmaf(mv, dv.z, o[2]); o[3] = fmaf(mv, dv.w, o[3]);
            }
            o[0] *= q_scale; o[1] *= q_scale; o[2] *= q_scale; o[3] *= q_scale;
            const int64_t idx = ((int64_t) (chunk * CK + k16) * HV + head) * S + vstart + warp * 8 + half * 4;
            if (y_fp32) *reinterpret_cast<float4*>(y_fp32 + idx) = make_float4(o[0], o[1], o[2], o[3]);
            if (y_bf16) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
                uint2 pk;
                memcpy(&pk.x, &b0, 4);
                memcpy(&pk.y, &b1, 4);
                *reinterpret_cast<uint2*>(y_bf16 + idx) = pk;
            }
            *reinterpret_cast<float4*>(&sm.res_s[warp][k16][half * 4]) = make_float4(d[0] * sf, d[1] * sf, d[2] * sf, d[3] * sf);
        }
        __syncwarp();

        // Step 4: Warp-local state update S = decay * S + K^T * (suffix * delta)
        const float decay = sm.prefix[length - 1];
#pragma unroll
        for (int v = 0; v < 4; ++v) {
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) s[v][ki] *= decay;
        }
        auto step4_row = [&](int r) {
            const float4 k0 = *reinterpret_cast<const float4*>(&sm.k_s[r][k16 * 4]);
            const float4 k1 = *reinterpret_cast<const float4*>(&sm.k_s[r][64 + k16 * 4]);
            const float4 dv = *reinterpret_cast<const float4*>(&sm.res_s[warp][r][half * 4]);
            s[0][0] = fmaf(k0.x, dv.x, s[0][0]); s[0][1] = fmaf(k0.y, dv.x, s[0][1]);
            s[0][2] = fmaf(k0.z, dv.x, s[0][2]); s[0][3] = fmaf(k0.w, dv.x, s[0][3]);
            s[0][4] = fmaf(k1.x, dv.x, s[0][4]); s[0][5] = fmaf(k1.y, dv.x, s[0][5]);
            s[0][6] = fmaf(k1.z, dv.x, s[0][6]); s[0][7] = fmaf(k1.w, dv.x, s[0][7]);
            s[1][0] = fmaf(k0.x, dv.y, s[1][0]); s[1][1] = fmaf(k0.y, dv.y, s[1][1]);
            s[1][2] = fmaf(k0.z, dv.y, s[1][2]); s[1][3] = fmaf(k0.w, dv.y, s[1][3]);
            s[1][4] = fmaf(k1.x, dv.y, s[1][4]); s[1][5] = fmaf(k1.y, dv.y, s[1][5]);
            s[1][6] = fmaf(k1.z, dv.y, s[1][6]); s[1][7] = fmaf(k1.w, dv.y, s[1][7]);
            s[2][0] = fmaf(k0.x, dv.z, s[2][0]); s[2][1] = fmaf(k0.y, dv.z, s[2][1]);
            s[2][2] = fmaf(k0.z, dv.z, s[2][2]); s[2][3] = fmaf(k0.w, dv.z, s[2][3]);
            s[2][4] = fmaf(k1.x, dv.z, s[2][4]); s[2][5] = fmaf(k1.y, dv.z, s[2][5]);
            s[2][6] = fmaf(k1.z, dv.z, s[2][6]); s[2][7] = fmaf(k1.w, dv.z, s[2][7]);
            s[3][0] = fmaf(k0.x, dv.w, s[3][0]); s[3][1] = fmaf(k0.y, dv.w, s[3][1]);
            s[3][2] = fmaf(k0.z, dv.w, s[3][2]); s[3][3] = fmaf(k0.w, dv.w, s[3][3]);
            s[3][4] = fmaf(k1.x, dv.w, s[3][4]); s[3][5] = fmaf(k1.y, dv.w, s[3][5]);
            s[3][6] = fmaf(k1.z, dv.w, s[3][6]); s[3][7] = fmaf(k1.w, dv.w, s[3][7]);
        };
        if (length == CK) {
#pragma unroll 2
            for (int r = 0; r < CK; ++r) step4_row(r);
        } else {
            for (int r = 0; r < length; ++r) step4_row(r);
        }
        // Step 5: End-of-chunk barrier (Barrier 2 of 2)
        __syncthreads();
    }

#pragma unroll
    for (int ki = 0; ki < 4; ++ki) {
        *reinterpret_cast<float4*>(state + (size_t) (k16 * 4 + ki) * rs + st_voff) =
            make_float4(s[0][ki], s[1][ki], s[2][ki], s[3][ki]);
        *reinterpret_cast<float4*>(state + (size_t) (64 + k16 * 4 + ki) * rs + st_voff) =
            make_float4(s[0][4 + ki], s[1][4 + ki], s[2][4 + ki], s[3][4 + ki]);
    }
}

enum class NormOut { E4M3, I8, Bf16, Half };

template <class In, class YIn, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32)
gdn_fp32_out_norm_kernel(const In* __restrict__ z, const float* __restrict__ gamma, float eps, const YIn* __restrict__ y,
                         uint8_t* __restrict__ codes, float* __restrict__ scales, __nv_bfloat16* __restrict__ yn16,
                         float* __restrict__ rowmax, uint16_t* __restrict__ y16, float* __restrict__ yn, GdnGate act,
                         float* __restrict__ amax_out = nullptr, const float* __restrict__ amax_in = nullptr) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    __shared__ float red[kNormWarps];
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[kNormHeads][4], m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        float oc[4];
        float sp = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = ld1(y + base + lane + 32 * k);
            sp = fmaf(oc[k], oc[k], sp);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
        const float inv = rsqrtf(sp / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm_fp32(zv) : sigm_fp32(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) {
                    float f = val;
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        f = __bfloat162float(__float2bfloat16_rn(val));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    y16[base + col] = __half_as_ushort(__float2half_rn(f));
                }
                if (yn) yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val;
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                yn16[base + col] = bv;
                m = fmaxf(m, fabsf(__bfloat162float(bv)));
            }
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i) amax = fmaxf(amax, red[i]);
        if (amax_out) {
            if (threadIdx.x == 0) amax_out[t] = amax;
            return;
        }
        if (amax_in) amax = fmaxf(amax_in[t], amax_in[gridDim.x + t]);
        if constexpr (Out == NormOut::Bf16) {
            if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
            return;
        }
        if (threadIdx.x == 0) scales[t] = Out == NormOut::I8 ? prefill::i8::row_scale(amax) : amax / 448.0f;
        const float q = Out == NormOut::I8 ? prefill::i8::row_inv(amax) : (amax > 0.0f ? 448.0f / amax : 0.0f);
#pragma unroll
        for (int i = 0; i < kNormHeads; ++i) {
            const int head = warp + i * kNormWarps;
            if (head >= HV) break;
            const size_t row_off = (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int col = lane + 32 * k;
                if constexpr (Out == NormOut::I8) reinterpret_cast<int8_t*>(codes)[row_off + col] = prefill::i8::code(v[i][k], q);
                else codes[row_off + col] = (uint8_t) __nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
            }
        }
    }
}

template <class In, int HK, int HV>
__global__ void gdn_fp32_conv_hist_kernel(float* __restrict__ hist, const In* __restrict__ qkv, int64_t T) {
    constexpr int C = conv_channels<HK, HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? ld1(qkv + t * C + c) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

void check_fp32(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

template <class In, int HK, int HV>
void recurrence_fp32_impl(float* state, float* history, const In* qkv, const float* conv_w, const float* gate,
                          const float* beta, const In* z, const float* gamma, float eps, void* work, __nv_bfloat16* y,
                          uint16_t* y16, int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                          uint16_t* yn16, float* rowmax, int8_t* yq, float* yq_scale) {
    if (T <= 0) return;
    constexpr int C = conv_channels<HK, HV>();
    constexpr unsigned NT = kNormWarps * 32;
    const auto s = (cudaStream_t) stream;
    int dev = 0, n_sm = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void) cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    // Use DV=32 (128T, 5 CTAs/SM) when DV=16 (64T, 7 CTAs/SM) spills into a partial tail wave while DV=32 fits one wave.
    const bool use_dv32 = (n_sm > 0) && (HV * 8 > 7 * n_sm) && (HV * 4 <= 5 * n_sm);
    const GdnRowAmaxHook* hook = detail::gdn_row_amax_hook_get();
    const bool tp_norm = yq && hook != nullptr;
    const bool reuse_y = std::is_same_v<In, __nv_bfloat16> && !tp_norm && (yq || y8 || yn16 || y16);
    const bool need_y_fp32 = !tp_norm && (yq || y8 || yn16 || y16 || yn);
    const int64_t slice_step = (int64_t) kMaxSliceChunks * CK;

    for (int64_t t0 = 0; t0 < T; t0 += slice_step) {
        const int slice_T = (int) (T - t0 < slice_step ? T - t0 : slice_step), chunks = (slice_T + CK - 1) / CK;
        const int64_t tok_off = t0 * HV * S;
        auto* qk = static_cast<QkChunkFp32*>(work);
        auto* ctl = reinterpret_cast<ControlFp32*>(qk + (int64_t) HK * chunks);
        auto* y_fp32 = reinterpret_cast<float*>(ctl + (int64_t) HV * chunks);
        __nv_bfloat16* y_bf16 = (y && !reuse_y) ? (y + tok_off) : nullptr;

        gdn_fp32_prepare_kernel<In, HK, HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
            history, qkv, conv_w, gate, beta, eps, (int) t0, slice_T, qk, ctl);
        if (use_dv32) {
            gdn_fp32_chunk_kernel<In, HK, HV, 32, 6><<<(unsigned) (HV * (S / 32)), 128, 0, s>>>(
                state, history, qkv, conv_w, qk, ctl, need_y_fp32 ? y_fp32 : nullptr, y_bf16, (int) t0, slice_T);
        } else {
            gdn_fp32_chunk_kernel<In, HK, HV, 16, 12><<<(unsigned) (HV * (S / 16)), 64, 0, s>>>(
                state, history, qkv, conv_w, qk, ctl, need_y_fp32 ? y_fp32 : nullptr, y_bf16, (int) t0, slice_T);
        }
        if (!tp_norm) {
            if (yq)
                gdn_fp32_out_norm_kernel<In, float, NormOut::I8, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                    z + tok_off, gamma, eps, y_fp32, reinterpret_cast<uint8_t*>(yq + tok_off), yq_scale + t0,
                    nullptr, nullptr, nullptr, nullptr, act);
            else if (y8)
                gdn_fp32_out_norm_kernel<In, float, NormOut::E4M3, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                    z + tok_off, gamma, eps, y_fp32, y8 + tok_off, y8_scale + t0, nullptr, nullptr, nullptr, nullptr, act);
            else if (yn16)
                gdn_fp32_out_norm_kernel<In, float, NormOut::Bf16, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                    z + tok_off, gamma, eps, y_fp32, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(yn16 + tok_off),
                    rowmax ? rowmax + t0 : nullptr, nullptr, nullptr, act);
            else if (y16 || yn)
                gdn_fp32_out_norm_kernel<In, float, NormOut::Half, HV><<<(unsigned) slice_T, NT, 0, s>>>(
                    z + tok_off, gamma, eps, y_fp32, nullptr, nullptr, nullptr, nullptr,
                    y16 ? y16 + tok_off : nullptr, yn ? yn + tok_off : nullptr, act);
        }
    }
    gdn_fp32_conv_hist_kernel<In, HK, HV><<<C / 128, 128, 0, s>>>(history, qkv, T);
    if (tp_norm) {
        const GdnRowAmaxHook& h = *hook;
        cudaMemsetAsync(h.buf, 0, (size_t) 2 * T * sizeof(float), s);
        gdn_fp32_out_norm_kernel<In, __nv_bfloat16, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
            z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
            h.buf + (size_t) h.rank * T, nullptr);
        h.exchange(h.user, h.buf, 2 * T, s);
        gdn_fp32_out_norm_kernel<In, __nv_bfloat16, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
            z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act,
            nullptr, h.buf);
    }
    check_fp32("gdn_recurrence_fp32");
}

template <class In, typename... Args>
void dispatch_fp32(int v_heads, const char* what, Args&&... args) {
    if (v_heads == 16) recurrence_fp32_impl<In, 8, 16>(args...);
    else if (v_heads == 32) recurrence_fp32_impl<In, 16, 32>(args...);
    else if (v_heads == 48) recurrence_fp32_impl<In, 16, 48>(args...);
    else if (v_heads == 64) recurrence_fp32_impl<In, 16, 64>(args...);
    else { basalt::log::error("basalt", "%s: unsupported v_heads %d", what, v_heads); std::abort(); }
}

}  // namespace

namespace detail {

uint64_t gdn_fp32_work_bytes(int64_t T, int v_heads) {
    if (T <= 0) return 0;
    const int64_t raw_chunks = (T + CK - 1) / CK;
    const int64_t chunks = raw_chunks > kMaxSliceChunks ? kMaxSliceChunks : raw_chunks;
    const int64_t slice_T = T < chunks * CK ? T : chunks * CK;
    const uint64_t kh = (v_heads == 16) ? 8u : 16u;
    return (uint64_t) chunks * (kh * sizeof(QkChunkFp32) + (uint64_t) v_heads * sizeof(ControlFp32)) +
           (uint64_t) slice_T * (uint64_t) v_heads * S * sizeof(float);
}

void gdn_recurrence_fp32(float* state, float* history, const float* qkv, const float* conv_w, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, void* work, void* y, uint16_t* y16,
                         int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale, int v_heads,
                         int8_t* yq, float* yq_scale) {
    dispatch_fp32<float>(v_heads, "gdn_recurrence_fp32", state, history, qkv, conv_w, gate, beta, z, gamma, eps, work,
                         static_cast<__nv_bfloat16*>(y), y16, T, stream, act, yn, y8, y8_scale, nullptr, nullptr, yq, yq_scale);
}

void gdn_recurrence_bf16_fp32(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                              const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y,
                              int64_t T, void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16,
                              float* rowmax, int v_heads, int8_t* yq, float* yq_scale, uint16_t* yh) {
    dispatch_fp32<__nv_bfloat16>(v_heads, "gdn_recurrence_bf16_fp32", state, history,
                                 reinterpret_cast<const __nv_bfloat16*>(qkv), conv_w, gate, beta,
                                 reinterpret_cast<const __nv_bfloat16*>(z), gamma, eps, work,
                                 static_cast<__nv_bfloat16*>(y), yh, T, stream, act, nullptr, y8, y8_scale, yn16, rowmax,
                                 yq, yq_scale);
}

}  // namespace detail
}  // namespace basalt::kernels
