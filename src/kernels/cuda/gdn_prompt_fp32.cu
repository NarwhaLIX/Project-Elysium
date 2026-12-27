// src/kernels/cuda/gdn_prompt_fp32.cu - pure-FP32 GDN prefill default (L^-1 WY-64, exact IEEE expf, zero TF32/BF16 MMA).
// Supports (k_heads, v_heads) in {(8,16), (16,32), (16,48), (16,64)} with state size 128 and 4-tap causal conv.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {
namespace detail { const GdnRowAmaxHook* gdn_row_amax_hook_get(); }

namespace {

constexpr int S = 128, CK = 64, kMaxSliceChunks = 2, NTH = 256, DV = 16, kNormWarps = 16;
template <int HK, int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }

struct alignas(256) QkChunkFp32 { float q[CK * S], k[CK * S]; };
struct alignas(256) ControlFp32 { float solve[CK * CK], mqk[CK * CK], prefix[CK], suffix[CK]; };
static_assert(sizeof(QkChunkFp32) == 65536 && sizeof(ControlFp32) == 33280, "fp32 packet sizes");

__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float sigm_fp32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float conv_silu_fp32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = fmaf(x, w[3], fmaf(v2, w[2], fmaf(v1, w[1], v0 * w[0])));
    return s / (1.0f + expf(-s));
}

struct PrepareSmemFp32 {
    union {
        float k[CK][S];
        struct { float lower[CK][CK], solve[CK][CK]; } tri;
    } u;
    float gram_kk[CK][CK], gram_qk[CK][CK], sumsq[NTH / 32][16], prefix_g[CK], beta_s[CK];
};
static_assert(sizeof(PrepareSmemFp32) <= 72 * 1024, "PrepareSmemFp32 fits dynamic SMEM");

template <class In, int HK, int HV>
__global__ void __launch_bounds__(NTH, 1)
gdn_fp32_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv, const float* __restrict__ conv_w,
                        const float* __restrict__ gate, const float* __restrict__ beta, float eps, int t0, int slice_T,
                        QkChunkFp32* __restrict__ qk_out, ControlFp32* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HK, HV>(), G = HV / HK;
    extern __shared__ __align__(16) unsigned char raw_smem[];
    auto& sm = *reinterpret_cast<PrepareSmemFp32*>(raw_smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK, chunks = (slice_T + CK - 1) / CK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
    QkChunkFp32* qk_dst = qk_out + (int64_t) qh * chunks + chunk;

    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto in_at = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = in_at(start - 3), x1 = in_at(start - 2), x2 = in_at(start - 1);

    for (int r0 = 0; r0 < CK; r0 += 16) {
        float v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = r0 + i;
            const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
            v[i] = r < length ? conv_silu_fp32(x0, x1, x2, x, w) : 0.0f;
            x0 = x1; x1 = x2; x2 = x;
            float sq = v[i] * v[i];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            if (lane == 0) sm.sumsq[warp][i] = sq;
        }
        __syncthreads();
        const int w0 = tid < S ? 0 : 4;
        const float inv_i = lane < 16 ? rsqrtf(sm.sumsq[w0][lane] + sm.sumsq[w0 + 1][lane] +
                                               sm.sumsq[w0 + 2][lane] + sm.sumsq[w0 + 3][lane] + eps) : 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int r = r0 + i;
            const float val = r < length ? v[i] * __shfl_sync(0xffffffffu, inv_i, i) : 0.0f;
            if (tid < S) qk_dst->q[r * S + col] = val;
            else { sm.u.k[r][col] = val; qk_dst->k[r * S + col] = val; }
        }
        __syncthreads();
    }

    for (int e = tid; e < CK * CK; e += NTH) {
        const int r = e / CK, c = e % CK;
        float kk = 0.0f, qk = 0.0f;
        if (r >= c && r < length) {
            const float *kr = sm.u.k[r], *kc = sm.u.k[c], *qr = qk_dst->q + r * S;
#pragma unroll 4
            for (int d = 0; d < S; ++d) { kk = fmaf(kr[d], kc[d], kk); qk = fmaf(qr[d], kc[d], qk); }
        }
        sm.gram_kk[r][c] = kk; sm.gram_qk[r][c] = qk;
    }
    __syncthreads();

    for (int j = 0; j < G; ++j) {
        const int head = qh + j * HK;
        ControlFp32* ctl = ctl_out + (int64_t) head * chunks + chunk;
        if (tid == 0) {
            float acc_g = 0.0f;
            for (int r = 0; r < CK; ++r) {
                const int64_t off = (int64_t) (start + r) * HV + head;
                acc_g += (r < length ? gate[off] : 0.0f);
                sm.prefix_g[r] = acc_g;
                sm.beta_s[r] = r < length ? beta[off] : 0.0f;
            }
        }
        __syncthreads();
        const float g_last = sm.prefix_g[length > 0 ? length - 1 : 0];
        if (tid < CK) {
            ctl->prefix[tid] = tid < length ? expf(sm.prefix_g[tid]) : 0.0f;
            ctl->suffix[tid] = tid < length ? expf(g_last - sm.prefix_g[tid]) : 0.0f;
        }
        for (int e = tid; e < CK * CK; e += NTH) {
            const int r = e / CK, c = e % CK;
            const bool active = r >= c && r < length;
            const float dec = active ? expf(sm.prefix_g[r] - sm.prefix_g[c]) : 0.0f;
            sm.u.tri.lower[r][c] = (r > c && r < length) ? sm.beta_s[r] * dec * sm.gram_kk[r][c] : 0.0f;
            ctl->mqk[r * CK + c] = active ? dec * sm.gram_qk[r][c] : 0.0f;
        }
        __syncthreads();
        if (tid < CK) {
            const int c = tid;
            for (int r = 0; r < CK; ++r) {
                float val = (r == c && r < length) ? 1.0f : 0.0f;
                if (r > c && r < length)
                    for (int k = c; k < r; ++k) val = fmaf(-sm.u.tri.lower[r][k], sm.u.tri.solve[k][c], val);
                sm.u.tri.solve[r][c] = val;
            }
        }
        __syncthreads();
        for (int e = tid; e < CK * CK; e += NTH) {
            const int r = e / CK, c = e % CK;
            ctl->solve[r * CK + c] = (r >= c && r < length) ? sm.u.tri.solve[r][c] * sm.beta_s[c] : 0.0f;
        }
        __syncthreads();
    }
}

struct ChunkSmemFp32 {
    float pred[CK][DV], hist[CK][DV], res[CK][DV], delta[CK][DV], v_conv[CK][DV];
    float red[8][8][DV], k_tile[8][S], q_tile[8][S];
};
static_assert(sizeof(ChunkSmemFp32) <= 36 * 1024, "ChunkSmemFp32 fits static SMEM");

template <class In, int HK, int HV>
__global__ void __launch_bounds__(128, 2)
gdn_fp32_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist_in, const In* __restrict__ qkv,
                      const float* __restrict__ conv_w, const QkChunkFp32* __restrict__ qk_in,
                      const ControlFp32* __restrict__ ctl_in, float* __restrict__ y_fp32, __nv_bfloat16* __restrict__ y_bf16,
                      int t0, int slice_T) {
    constexpr int C = conv_channels<HK, HV>();
    __shared__ ChunkSmemFp32 sm;
    const int tid = threadIdx.x, vc = tid & 15, kr = tid >> 4;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
    const size_t rs = (size_t) HV * S;
    const int ch = 2 * HK * S + head * S + vstart + vc;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w}, q_scale = rsqrtf((float) S);

    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = state[(size_t) (kr * 16 + i) * rs + (size_t) head * S + vstart + vc];
    const auto v_in = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist_in[ch * 3 + t + 3]; };
    const auto reduce_k = [&](const float (&vals)[8], float (&dst)[CK][DV], int r0, int rcnt) {
        for (int rr = 0; rr < rcnt; ++rr) sm.red[rr][kr][vc] = vals[rr];
        __syncthreads();
        if (kr < rcnt) {
            float sum = 0.0f;
#pragma unroll
            for (int g = 0; g < 8; ++g) sum += sm.red[kr][g][vc];
            dst[r0 + kr][vc] = sum;
        }
        __syncthreads();
    };

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);
        const QkChunkFp32* qk = qk_in + (int64_t) (head % HK) * chunks + chunk;
        const ControlFp32* ctl = ctl_in + (int64_t) head * chunks + chunk;

        for (int r = kr; r < CK; r += 8)
            sm.v_conv[r][vc] = r < length ? conv_silu_fp32(v_in(start + r - 3), v_in(start + r - 2),
                                                           v_in(start + r - 1), v_in(start + r), w) : 0.0f;

        for (int r0 = 0; r0 < length; r0 += 8) {
            const int rcnt = min(8, length - r0);
            for (int i = tid; i < rcnt * S; i += 128) {
                const int rr = i / S, d = i % S;
                sm.k_tile[rr][d] = qk->k[(r0 + rr) * S + d];
                sm.q_tile[rr][d] = qk->q[(r0 + rr) * S + d];
            }
            __syncthreads();
            float p_acc[8] = {}, h_acc[8] = {};
            for (int rr = 0; rr < rcnt; ++rr) {
                const float *krow = &sm.k_tile[rr][kr * 16], *qrow = &sm.q_tile[rr][kr * 16];
                float pa = 0.0f, ha = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) { pa = fmaf(krow[i], s[i], pa); ha = fmaf(qrow[i], s[i], ha); }
                p_acc[rr] = pa; h_acc[rr] = ha;
            }
            reduce_k(p_acc, sm.pred, r0, rcnt);
            reduce_k(h_acc, sm.hist, r0, rcnt);
        }

        for (int r = kr; r < CK; r += 8)
            sm.res[r][vc] = r < length ? fmaf(-ctl->prefix[r], sm.pred[r][vc], sm.v_conv[r][vc]) : 0.0f;
        __syncthreads();
        for (int r = kr; r < length; r += 8) {
            const float* srow = ctl->solve + r * CK;
            float d = 0.0f;
            for (int c = 0; c <= r; ++c) d = fmaf(srow[c], sm.res[c][vc], d);
            sm.delta[r][vc] = d;
        }
        __syncthreads();
        for (int r = kr; r < length; r += 8) {
            const float* mrow = ctl->mqk + r * CK;
            float o = ctl->prefix[r] * sm.hist[r][vc];
            for (int c = 0; c <= r; ++c) o = fmaf(mrow[c], sm.delta[c][vc], o);
            const float out_val = o * q_scale;
            const int64_t idx = ((int64_t) (chunk * CK + r) * HV + head) * S + vstart + vc;
            if (y_fp32) y_fp32[idx] = out_val;
            if (y_bf16) y_bf16[idx] = __float2bfloat16_rn(out_val);
        }
        __syncthreads();
        for (int r = kr; r < length; r += 8) sm.delta[r][vc] *= ctl->suffix[r];
        __syncthreads();
        const float decay = ctl->prefix[length > 0 ? length - 1 : 0];
#pragma unroll
        for (int i = 0; i < 16; ++i) s[i] *= decay;
        for (int r0 = 0; r0 < length; r0 += 8) {
            const int rcnt = min(8, length - r0);
            for (int i = tid; i < rcnt * S; i += 128) sm.k_tile[i / S][i % S] = qk->k[(r0 + i / S) * S + (i % S)];
            __syncthreads();
            for (int rr = 0; rr < rcnt; ++rr) {
                const float dv = sm.delta[r0 + rr][vc], *krow = &sm.k_tile[rr][kr * 16];
#pragma unroll
                for (int i = 0; i < 16; ++i) s[i] = fmaf(krow[i], dv, s[i]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) state[(size_t) (kr * 16 + i) * rs + (size_t) head * S + vstart + vc] = s[i];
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
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = ld1(y + base + lane + 32 * k);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float inv = rsqrtf((w[0] + w[1] + w[2] + w[3]) / (float) S + eps);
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
        if (amax_out) { if (threadIdx.x == 0) amax_out[t] = amax; return; }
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
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) { basalt::log::error("basalt", "gdn_recurrence_fp32: device %d out of range", dev); std::abort(); }
    static std::atomic<bool> prep_attr[64];
    if (!prep_attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(gdn_fp32_prepare_kernel<In, HK, HV>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(PrepareSmemFp32)) != cudaSuccess) {
            basalt::log::error("basalt", "gdn_recurrence_fp32: prepare shared-memory opt-in failed");
            std::abort();
        }
        prep_attr[dev].store(true, std::memory_order_release);
    }
    const GdnRowAmaxHook* hook = detail::gdn_row_amax_hook_get();
    const bool tp_norm = yq && hook != nullptr;
    const bool reuse_y = std::is_same_v<In, __nv_bfloat16> && !tp_norm && (yq || y8 || yn16 || y16);
    const int64_t slice_step = (int64_t) kMaxSliceChunks * CK;

    for (int64_t t0 = 0; t0 < T; t0 += slice_step) {
        const int slice_T = (int) (T - t0 < slice_step ? T - t0 : slice_step), chunks = (slice_T + CK - 1) / CK;
        const int64_t tok_off = t0 * HV * S;
        auto* qk = static_cast<QkChunkFp32*>(work);
        auto* ctl = reinterpret_cast<ControlFp32*>(qk + (int64_t) HK * chunks);
        auto* y_fp32 = reinterpret_cast<float*>(ctl + (int64_t) HV * chunks);
        __nv_bfloat16* y_bf16 = y ? (reuse_y ? y : y + tok_off) : nullptr;

        gdn_fp32_prepare_kernel<In, HK, HV><<<(unsigned) (HK * chunks), NTH, sizeof(PrepareSmemFp32), s>>>(
            history, qkv, conv_w, gate, beta, eps, (int) t0, slice_T, qk, ctl);
        gdn_fp32_chunk_kernel<In, HK, HV><<<(unsigned) (HV * (S / DV)), 128, 0, s>>>(
            state, history, qkv, conv_w, qk, ctl, y_fp32, y_bf16, (int) t0, slice_T);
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
    const int64_t chunks = (T + CK - 1) / CK > kMaxSliceChunks ? kMaxSliceChunks : (T + CK - 1) / CK;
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
