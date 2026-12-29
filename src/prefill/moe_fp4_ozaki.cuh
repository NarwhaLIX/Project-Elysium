// src/prefill/moe_fp4_ozaki.cuh - Dead-Lane T_SUB=5 Ozaki-FP4 (S=3) split-plane Blackwell GEMM & MoE SwiGLU kernels.
// Exact IEEE expf in SwiGLU (zero __expf / fast-math), XOR-swizzled <= 73,728 B SMEM, signed-E4M3FN bit-7 XOR,
// adjacent (2j, 2j+1) nibble order, flat multi-expert blk_off[] launch, dynamic ROWS_N=128/256, 0-ULP row-independent.
#pragma once

#include "moe_fp4_ozaki_quant.cuh"

#include <cmath>

namespace basalt::prefill::fp4::oz {

struct OzakiKernelArgs {
    const uint8_t *w_codes = nullptr, *w_scales = nullptr, *base = nullptr;
    const float* w_ws2_dev = nullptr;  // optional device scalar tensor scale (overrides w_ws2 when non-null)
    float w_ws2 = 1.0f;
    size_t stride = 0, w_off = 0, tail_off = 0;
    const unsigned long long* blobs = nullptr;
    const int32_t *bounds = nullptr, *blk_off = nullptr, *ids = nullptr, *dst_ids = nullptr;
    int n_experts = 0, hidden = 0, ff = 0;
    const uint8_t *a_codes = nullptr, *a_scales = nullptr;
    const float* a_gs = nullptr;
    float* dst_f32 = nullptr;
    uint16_t* dst_bf16 = nullptr;
    int64_t M = 0, N = 0, K = 0, ld_dst = 0;
    float gate_softcap = 0.0f, up_softcap = 0.0f, swiglu_limit = 0.0f;
    int gelu = 0;
    int add_bf16 = 0;                  // !SWIGLU && dst_bf16 != nullptr: fuse residual += acc in FP32
    int64_t y_offset = 0;
};

__device__ __forceinline__ float oz_gate_act(const OzakiKernelArgs& a, float g, float u) {
    if (a.gelu) return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    if (a.swiglu_limit > 0.0f) {
        const float gl = fminf(g, a.swiglu_limit), ul = fmaxf(fminf(u, a.swiglu_limit), -a.swiglu_limit);
        return (gl / (1.0f + expf(-gl))) * ul;
    }
    if (a.gate_softcap > 0.0f || a.up_softcap > 0.0f) {
        const float gc = a.gate_softcap > 0.0f ? a.gate_softcap * tanhf(g / a.gate_softcap) : g;
        const float uc = a.up_softcap > 0.0f ? a.up_softcap * tanhf(u / a.up_softcap) : u;
        return (gc / (1.0f + expf(-g))) * uc;
    }
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) { return (uint16_t) (f32x2_to_bf16x2_rn(v, 0.0f) & 0xFFFFu); }

template <bool SWIGLU, bool FLAT>
__device__ __forceinline__ void resolve_weights(const OzakiKernelArgs& a, int j,
                                                const uint8_t*& w0_c, const uint8_t*& w0_s, float& ws2_0,
                                                const uint8_t*& w1_c, const uint8_t*& w1_s, float& ws2_1) {
    if constexpr (!FLAT) { w0_c = a.w_codes; w0_s = a.w_scales; ws2_0 = a.w_ws2; w1_c = w1_s = nullptr; ws2_1 = 0.0f; }
    else {
        const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
        const size_t pc = (size_t) a.hidden * (size_t) a.ff / 2, ps = (size_t) a.hidden * (size_t) a.ff / 16;
        const float* tail = reinterpret_cast<const float*>(blob + 3 * pc + 3 * ps);
        if constexpr (SWIGLU) {
            w0_c = blob + pc; w0_s = blob + 3 * pc + ps; ws2_0 = tail[0];
            w1_c = blob + 2 * pc; w1_s = blob + 3 * pc + 2 * ps; ws2_1 = tail[1];
        } else {
            w0_c = blob; w0_s = blob + 3 * pc; ws2_0 = tail[2]; w1_c = w1_s = nullptr; ws2_1 = 0.0f;
        }
    }
}

__device__ __forceinline__ void find_expert_block(const int32_t* blk_off, int n, int y, int& j, int& tp) {
    int lo = 0, hi = n;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (blk_off[mid] <= y) lo = mid; else hi = mid; }
    j = lo; tp = y - blk_off[lo];
}

__device__ __forceinline__ void load_b_frag(const uint8_t* bs_code, const uint8_t* bs_scale, int sr, int s, int tig,
                                            uint32_t& b0, uint32_t& b1, uint32_t& sb) {
    const int c0 = (2 * s) ^ ((sr >> 1) & 3), c1 = (2 * s + 1) ^ ((sr >> 1) & 3);
    b0 = *reinterpret_cast<const uint32_t*>(bs_code + sr * 64 + (c0 << 4) + 4 * tig);
    b1 = *reinterpret_cast<const uint32_t*>(bs_code + sr * 64 + (c1 << 4) + 4 * tig);
    const uint32_t raw_sb = *reinterpret_cast<const uint32_t*>(bs_scale + sr * 8 + 4 * s);
    if (__any_sync(0xFFFFFFFFu, raw_sb & 0x80808080u)) {
        const uint32_t sh = (tig & 2) << 2;
        b0 ^= static_cast<uint32_t>(static_cast<int32_t>(raw_sb << (24u - sh)) >> 31) & 0x88888888u;
        b1 ^= static_cast<uint32_t>(static_cast<int32_t>(raw_sb << (8u - sh)) >> 31) & 0x88888888u;
    }
    const uint32_t v = raw_sb & 0x7F7F7F7Fu;
    sb = v & ~vcmpeq4_u32(v, 0x7F7F7F7Fu);
}

template <bool SWIGLU, int ROWS_N>
__device__ __forceinline__ void load_b_stage(uint8_t* bs_code, uint8_t* bs_scale, const uint8_t* w0_c, const uint8_t* w0_s,
                                             const uint8_t* w1_c, const uint8_t* w1_s, int nb_blk, int N_out, int kt,
                                             bool half_k, size_t w_c_stride, size_t w_s_stride) {
    constexpr int HALF_N = ROWS_N / 2, PASSES = ROWS_N / 64;
    const int tid = threadIdx.x, c = tid & 3, base_r = tid >> 2;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int sr = p * 64 + base_r;
        const bool is_up = SWIGLU && (sr >= HALF_N);
        const int gr = SWIGLU ? min(nb_blk * HALF_N + (sr % HALF_N), N_out - 1) : min(nb_blk * ROWS_N + sr, N_out - 1);
        uint8_t* dst = bs_code + sr * 64 + ((c ^ ((sr >> 1) & 3)) << 4);
        if (!half_k || c < 2) cp_async16(dst, (is_up ? w1_c : w0_c) + (size_t) gr * w_c_stride + (size_t) kt * 64 + (c << 4));
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < ROWS_N) {
        const int sr = tid;
        const bool is_up = SWIGLU && (sr >= HALF_N);
        const int gr = SWIGLU ? min(nb_blk * HALF_N + (sr % HALF_N), N_out - 1) : min(nb_blk * ROWS_N + sr, N_out - 1);
        const uint8_t* src = (is_up ? w1_s : w0_s) + (size_t) gr * w_s_stride + (size_t) kt * 8;
        if (!half_k) {
            if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) cp_async8(bs_scale + sr * 8, src);
            else { cp_async4(bs_scale + sr * 8, src); cp_async4(bs_scale + sr * 8 + 4, src + 4); }
        } else { *reinterpret_cast<uint32_t*>(bs_scale + sr * 8) = *reinterpret_cast<const uint32_t*>(src); *reinterpret_cast<uint32_t*>(bs_scale + sr * 8 + 4) = 0u; }
    }
}

__device__ __forceinline__ void load_a_scale_row(uint8_t* dst, const uint8_t* src, bool live, bool half_k) {
    if (!live) { *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u); return; }
    if (!half_k) {
        if ((reinterpret_cast<uintptr_t>(src) & 7u) == 0u) cp_async8(dst, src);
        else { cp_async4(dst, src); cp_async4(dst + 4, src + 4); }
    } else { *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src); *reinterpret_cast<uint32_t*>(dst + 4) = 0u; }
}

// Shared deferred SMEM epilogue: sums 3 EFT slices in fixed sl=0,1,2 order (0-ULP row-independent).
template <bool SWIGLU, bool FLAT, int ROWS_N, int WARP_COLS, int WARP_R>
__device__ __forceinline__ void oz_epilogue_subtile(const OzakiKernelArgs& a, float* w_ep, const float (&acc)[WARP_R][4],
                                                    const float* a_gs_s, int t_off, int tok_cnt, int64_t row_base,
                                                    int nb_blk, int warp_n, int N_out, float ws2_0, float ws2_1, int lane) {
    constexpr int kEpStride = WARP_COLS + 8;
    static_assert((WARP_COLS & 1) == 0 && (!SWIGLU || ((WARP_COLS / 2) & 1) == 0), "even warp cols required");
    const int group = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int r = 0; r < WARP_R; ++r) {
        const int col0 = r * 8 + 2 * tig;
        *reinterpret_cast<float2*>(&w_ep[group * kEpStride + col0]) = make_float2(acc[r][0], acc[r][1]);
        *reinterpret_cast<float2*>(&w_ep[(group + 8) * kEpStride + col0]) = make_float2(acc[r][2], acc[r][3]);
    }
    __syncwarp();
    const bool vec_bf16 = (a.dst_bf16 != nullptr) && ((a.ld_dst & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(a.dst_bf16) & 3u) == 0u);
    auto store_bf16 = [&](int64_t orow, int gcol, bool valid, float v) {
        if (vec_bf16) {
            const float partner_v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (valid && (lane & 1) == 0) {
                const int64_t dst_idx = orow * a.ld_dst + gcol;
                if (gcol + 1 < N_out) *reinterpret_cast<uint32_t*>(a.dst_bf16 + dst_idx) = f32x2_to_bf16x2_rn(v, partner_v);
                else a.dst_bf16[dst_idx] = f32_to_bf16_bits(v);
            }
        } else if (a.dst_bf16 && valid) {
            a.dst_bf16[orow * a.ld_dst + gcol] = f32_to_bf16_bits(v);
        }
    };
    if constexpr (SWIGLU) {
        constexpr int kHalfW = WARP_COLS / 2;
        const bool plain_silu = (a.gelu == 0) && !(a.swiglu_limit > 0.0f) &&
                                !(a.gate_softcap > 0.0f) && !(a.up_softcap > 0.0f);
        for (int l0 = 0; l0 < kHalfW; l0 += 32) {
            const int l = l0 + lane;
            const int gcol = nb_blk * (ROWS_N / 2) + warp_n * kHalfW + l;
            const bool valid = (l < kHalfW) && (gcol < N_out);
            for (int t = 0; t < tok_cnt; ++t) {
                float out_v = 0.0f;
                if (valid) {
                    const int gs_base = (t_off + t) * kSlices;
                    float gv = 0.0f, uv = 0.0f;
#pragma unroll
                    for (int sl = 0; sl < kSlices; ++sl) {
                        const float gs = a_gs_s[gs_base + sl];
                        const int ar = t * kSlices + sl;
                        gv = fmaf(w_ep[ar * kEpStride + l], gs * ws2_0, gv);
                        uv = fmaf(w_ep[ar * kEpStride + kHalfW + l], gs * ws2_1, uv);
                    }
                    out_v = plain_silu ? (gv / (1.0f + expf(-gv))) * uv : oz_gate_act(a, gv, uv);
                }
                const int64_t orow = row_base + t;
                store_bf16(orow, gcol, valid, out_v);
                if (a.dst_f32 && valid) a.dst_f32[orow * a.ld_dst + gcol] = out_v;
            }
        }
    } else {
        for (int l0 = 0; l0 < WARP_COLS; l0 += 32) {
            const int l = l0 + lane;
            const int gcol = nb_blk * ROWS_N + warp_n * WARP_COLS + l;
            const bool valid = (l < WARP_COLS) && (gcol < N_out);
            for (int t = 0; t < tok_cnt; ++t) {
                const int64_t r = row_base + t;
                const int64_t orow = (FLAT && a.dst_ids) ? (int64_t) a.dst_ids[r] : r;
                float sum = 0.0f;
                if (valid) {
                    const int gs_base = (t_off + t) * kSlices;
#pragma unroll
                    for (int sl = 0; sl < kSlices; ++sl)
                        sum = fmaf(w_ep[(t * kSlices + sl) * kEpStride + l], a_gs_s[gs_base + sl] * ws2_0, sum);
                    if (a.add_bf16 && a.dst_bf16)
                        sum += __uint_as_float((uint32_t) a.dst_bf16[orow * a.ld_dst + gcol] << 16);
                    if (a.dst_f32) a.dst_f32[orow * a.ld_dst + gcol] = sum;
                }
                store_bf16(orow, gcol, valid, sum);
            }
        }
    }
    __syncwarp();
}

template <bool SWIGLU, bool FLAT, int ROWS_N>
struct SplitType47Loader {
    static constexpr size_t kBStage = (size_t) ROWS_N * 72u;
    static constexpr size_t kBCodeB = (size_t) ROWS_N * 64u;
    const uint8_t *w0_c = nullptr, *w0_s = nullptr, *w1_c = nullptr, *w1_s = nullptr;
    size_t c_stride = 0, s_stride = 0;

    __device__ __forceinline__ void init(const OzakiKernelArgs& a, int j, int /*N_out*/, float& ws2_0, float& ws2_1) {
        resolve_weights<SWIGLU, FLAT>(a, j, w0_c, w0_s, ws2_0, w1_c, w1_s, ws2_1);
        c_stride = (size_t) (a.K >> 1);
        s_stride = (size_t) (a.K >> 4);
    }
    __device__ __forceinline__ void load_stage(uint8_t* bs, int nb_blk, int N_out, int kt, bool half_k) const {
        load_b_stage<SWIGLU, ROWS_N>(bs, bs + kBCodeB, w0_c, w0_s, w1_c, w1_s, nb_blk, N_out, kt, half_k, c_stride, s_stride);
    }
    __device__ __forceinline__ void load_frag(const uint8_t* bs, int /*nb_blk*/, int /*N_out*/, int sr, int s, int /*kt*/,
                                              int tig, uint32_t& b0, uint32_t& b1, uint32_t& sb) const {
        load_b_frag(bs, bs + kBCodeB, sr, s, tig, b0, b1, sb);
    }
};

// Dense NVFP4_PLANES (Type-45) B-loader: adjacent-nibble codes [N][K/2] + 512B-tiled scales at N*K/2.
template <bool SWIGLU, bool FLAT, int ROWS_N>
struct PlanesType45Loader {
    static_assert(!SWIGLU && !FLAT && (ROWS_N == 128 || ROWS_N == 256), "PlanesType45Loader: dense 128/256 only");
    static constexpr size_t kBStage = (size_t) ROWS_N * 72u;
    static constexpr size_t kBCodeB = (size_t) ROWS_N * 64u;
    const uint8_t *w0_c = nullptr, *w0_s = nullptr;
    size_t c_stride = 0;
    int64_t k_tiles64 = 0;

    __device__ __forceinline__ void init(const OzakiKernelArgs& a, int /*j*/, int /*N_out*/, float& ws2_0, float& ws2_1) {
        w0_c = a.w_codes;
        w0_s = a.w_scales;
        ws2_0 = a.w_ws2_dev ? *a.w_ws2_dev : a.w_ws2;
        ws2_1 = 0.0f;
        c_stride = (size_t) (a.K >> 1);
        k_tiles64 = (int64_t) (a.K >> 6);
    }
    __device__ __forceinline__ void load_stage(uint8_t* bs, int nb_blk, int N_out, int kt, bool half_k) const {
        constexpr int PASSES = ROWS_N / 64;
        const int tid = threadIdx.x, c = tid & 3, base_r = tid >> 2;
#pragma unroll
        for (int p = 0; p < PASSES; ++p) {
            const int sr = p * 64 + base_r;
            const int gr = nb_blk * ROWS_N + sr;
            uint8_t* dst = bs + sr * 64 + ((c ^ ((sr >> 1) & 3)) << 4);
            if (gr < N_out && (!half_k || c < 2))
                cp_async16(dst, w0_c + (size_t) gr * c_stride + (size_t) kt * 64 + (c << 4));
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < ROWS_N) {
            uint8_t* bs_scale = bs + kBCodeB;
            const int sr = tid;
            const int gr = nb_blk * ROWS_N + sr;
            if (gr < N_out) {
                const int64_t lane_off = (int64_t) (((gr & 31) << 4) + (((gr & 127) >> 5) << 2));
                const uint8_t* src0 = w0_s + (((int64_t) (gr >> 7) * k_tiles64 + (int64_t) (kt << 1)) << 9) + lane_off;
                cp_async4(bs_scale + sr * 8, src0);
                if (!half_k) cp_async4(bs_scale + sr * 8 + 4, src0 + 512);
                else *reinterpret_cast<uint32_t*>(bs_scale + sr * 8 + 4) = 0u;
            } else {
                *reinterpret_cast<uint2*>(bs_scale + sr * 8) = make_uint2(0u, 0u);
            }
        }
    }
    __device__ __forceinline__ void load_frag(const uint8_t* bs, int /*nb_blk*/, int /*N_out*/, int sr, int s, int /*kt*/,
                                              int tig, uint32_t& b0, uint32_t& b1, uint32_t& sb) const {
        load_b_frag(bs, bs + kBCodeB, sr, s, tig, b0, b1, sb);
    }
};

// Small-M Dead-Lane T_SUB=5 (5 tokens x 3 slices = 15/16 MMA rows, 8 N-warps, 0 idle warps).
template <bool SWIGLU, bool FLAT, int ROWS_N, typename BLoader = SplitType47Loader<SWIGLU, FLAT, ROWS_N>>
__global__ void __launch_bounds__(256, 2) k_ozaki_s3_smallm(const OzakiKernelArgs a) {
    constexpr int kACodeB = 1024, kAStage = 1152;
    constexpr size_t kBStage = BLoader::kBStage;
    constexpr int kWarpCols = ROWS_N / 8, kWarpR = kWarpCols / 8, kEpStride = kWarpCols + 8;
    static_assert(8u * 16u * (size_t) kEpStride * sizeof(float) <= 2u * ((size_t) kAStage + kBStage),
                  "epilogue SMEM overflow");
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int64_t tok_s[kTSub];
    __shared__ float a_gs_s[kTSub * kSlices];

    const int nb_blk = blockIdx.x;
    const int64_t y = a.y_offset + (int64_t) blockIdx.y;
    int j = 0;
    int64_t tp = y;
    int64_t row0 = 0, cnt = a.M;
    if constexpr (FLAT) {
        if (y >= (int64_t) a.blk_off[a.n_experts]) return;
        int tp32 = 0;
        find_expert_block(a.blk_off, a.n_experts, (int) y, j, tp32);
        tp = tp32;
        row0 = a.bounds[j]; cnt = a.bounds[j + 1] - row0;
    }
    const int64_t first = tp * kTSub;
    if (first >= cnt) return;
    const int tok_cnt = (int) min((int64_t) kTSub, cnt - first), active_ar = tok_cnt * kSlices;
    if (threadIdx.x < kTSub) {
        const int64_t r = row0 + first + ((int) threadIdx.x < tok_cnt ? (int) threadIdx.x : 0);
        tok_s[threadIdx.x] = (FLAT && SWIGLU && a.ids) ? (int64_t) a.ids[r] : r;
    }
    __syncthreads();
    if (threadIdx.x < kTSub * kSlices) {
        const int t_idx = (int) threadIdx.x / kSlices, sl = (int) threadIdx.x % kSlices;
        a_gs_s[threadIdx.x] = a.a_gs[tok_s[t_idx] * kSlices + sl];
    }

    const int nkt = (int) ((a.K + kKTile - 1) >> 7), N_out = SWIGLU ? (int) (a.N / 2) : (int) a.N;
    const size_t c_stride = (size_t) (a.K >> 1), s_stride = (size_t) (a.K >> 4);
    float ws2_0 = 1.0f, ws2_1 = 0.0f;
    BLoader bl;
    bl.init(a, j, N_out, ws2_0, ws2_1);

    auto load_stage = [&](int stage, int kt) {
        const bool half_k = (kt == nkt - 1) && ((a.K & (kKTile - 1)) != 0);
        uint8_t *as_code = smem + stage * kAStage, *as_scale = as_code + kACodeB;
        uint8_t* bs = smem + 2 * kAStage + (size_t) stage * kBStage;
        if (threadIdx.x < 64) {
            const int r = threadIdx.x >> 2, q = threadIdx.x & 3;
            uint8_t* dst = as_code + r * 64 + ((q ^ ((r >> 1) & 3)) << 4);
            if (r < active_ar && (!half_k || q < 2)) {
                const int64_t gr = tok_s[r / kSlices] * kSlices + (r % kSlices);
                cp_async16(dst, a.a_codes + (size_t) gr * c_stride + (size_t) kt * 64 + (q << 4));
            } else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (threadIdx.x < 16) {
            const int r = threadIdx.x;
            const int64_t gr = r < active_ar ? tok_s[r / kSlices] * kSlices + (r % kSlices) : 0;
            load_a_scale_row(as_scale + r * 8, a.a_scales + (size_t) gr * s_stride + (size_t) kt * 8, r < active_ar, half_k);
        }
        bl.load_stage(bs, nb_blk, N_out, kt, half_k);
    };

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = (lane >> 4) * 16, sfa_row = ((lane & 1) << 3) | group;
    float acc[kWarpR][4] = {};
    load_stage(0, 0); cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) { load_stage((kt + 1) & 1, kt + 1); cp_commit(); cp_wait<1>(); }
        else cp_wait<0>();
        __syncthreads();
        const int stage = kt & 1;
        const uint8_t *as_code = smem + stage * kAStage, *as_scale = as_code + kACodeB;
        const uint8_t* bs = smem + 2 * kAStage + (size_t) stage * kBStage;
        const bool half_k = (kt == nkt - 1) && ((a.K & (kKTile - 1)) != 0);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s == 1 && half_k) break;
            uint32_t af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3], smem_addr(as_code + a_row * 64 + swz64(a_row, s * 32 + a_col)));
            const uint32_t asc = *reinterpret_cast<const uint32_t*>(as_scale + sfa_row * 8 + 4 * s);
#pragma unroll
            for (int r = 0; r < kWarpR; ++r) {
                const int sr = (SWIGLU ? (r < kWarpR / 2 ? warp * (kWarpCols / 2) + r * 8
                                                         : ROWS_N / 2 + warp * (kWarpCols / 2) + (r - kWarpR / 2) * 8)
                                       : warp * kWarpCols + r * 8) + group;
                uint32_t b0, b1, sb;
                bl.load_frag(bs, nb_blk, N_out, sr, s, kt, tig, b0, b1, sb);
                mma_fp4_m16n8k64(acc[r], af, b0, b1, asc, sb);
            }
        }
        if (has_next) __syncthreads();
    }
    __syncthreads();
    oz_epilogue_subtile<SWIGLU, FLAT, ROWS_N, kWarpCols, kWarpR>(
        a, reinterpret_cast<float*>(smem) + warp * (16 * kEpStride), acc, a_gs_s, 0, tok_cnt, row0 + first,
        nb_blk, warp, N_out, ws2_0, ws2_1, lane);
}

// Large-M Prefill Dead-Lane T_SUB=5 (2 M-groups x 4 subtiles = 40 tokens/CTA x ROWS_N cols, <= 59,392 B SMEM).
constexpr int kLargeMt = 4, kLargeBlkTokens = 2 * kLargeMt * kTSub;

template <bool SWIGLU, bool FLAT, int ROWS_N, typename BLoader = SplitType47Loader<SWIGLU, FLAT, ROWS_N>>
__global__ void
#if defined(__CUDACC__) && defined(__maxnreg__)
__maxnreg__(ROWS_N == 128 ? 128 : 216)
#else
__launch_bounds__(256, ROWS_N == 128 ? 2 : 1)
#endif
k_ozaki_s3_prefill(const OzakiKernelArgs a) {
    constexpr int kACodeB = 1024, kAStage = 1152, kASlot = 8 * kAStage;
    constexpr size_t kBStage = BLoader::kBStage;
    constexpr int kWarpCols = ROWS_N / 4, kWarpR = kWarpCols / 8, kEpStride = kWarpCols + 8;
    static_assert(8u * 16u * (size_t) kEpStride * sizeof(float) <= 2u * ((size_t) kASlot + kBStage),
                  "epilogue SMEM overflow");
    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int64_t tok_s[kLargeBlkTokens];
    __shared__ float a_gs_s[kLargeBlkTokens * kSlices];

    const int nb_blk = blockIdx.x;
    const int64_t y = a.y_offset + (int64_t) blockIdx.y;
    int j = 0;
    int64_t tp = y;
    int64_t row0 = 0, cnt = a.M;
    if constexpr (FLAT) {
        if (y >= (int64_t) a.blk_off[a.n_experts]) return;
        int tp32 = 0;
        find_expert_block(a.blk_off, a.n_experts, (int) y, j, tp32);
        tp = tp32;
        row0 = a.bounds[j]; cnt = a.bounds[j + 1] - row0;
    }
    const int64_t first = tp * kLargeBlkTokens;
    if (first >= cnt) return;
    const int64_t base_row = row0 + first;
    const int blk_toks = (int) min((int64_t) kLargeBlkTokens, cnt - first);
    if (threadIdx.x < kLargeBlkTokens) {
        const int64_t r = base_row + ((int) threadIdx.x < blk_toks ? (int) threadIdx.x : 0);
        tok_s[threadIdx.x] = (FLAT && SWIGLU && a.ids) ? (int64_t) a.ids[r] : r;
    }
    __syncthreads();
    if (threadIdx.x < kLargeBlkTokens * kSlices) {
        const int t_idx = (int) threadIdx.x / kSlices, sl = (int) threadIdx.x % kSlices;
        a_gs_s[threadIdx.x] = a.a_gs[tok_s[t_idx] * kSlices + sl];
    }

    const int nkt = (int) ((a.K + kKTile - 1) >> 7), N_out = SWIGLU ? (int) (a.N / 2) : (int) a.N;
    const bool has_half_k = ((int) a.K & (kKTile - 1)) != 0;
    const uint32_t c_stride = (uint32_t) (a.K >> 1), s_stride = (uint32_t) (a.K >> 4);
    float ws2_0 = 1.0f, ws2_1 = 0.0f;
    BLoader bl;
    bl.init(a, j, N_out, ws2_0, ws2_1);

    auto load_stage = [&](int stage, int kt) {
        const bool half_k = (kt == nkt - 1) && has_half_k;
        uint8_t *as_base = smem + stage * kASlot, *bs = smem + 2 * kASlot + (size_t) stage * kBStage;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + threadIdx.x, st = idx >> 6, rr = (idx >> 2) & 15, q = idx & 3;
            const int t_blk = st * kTSub + (rr / kSlices);
            uint8_t* dst = as_base + st * kAStage + rr * 64 + ((q ^ ((rr >> 1) & 3)) << 4);
            if (rr < kTSub * kSlices && t_blk < blk_toks && (!half_k || q < 2)) {
                const int64_t gr = tok_s[t_blk] * kSlices + (rr % kSlices);
                cp_async16(dst, a.a_codes + (size_t) gr * (size_t) c_stride + (size_t) kt * 64 + (q << 4));
            } else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (threadIdx.x < 128) {
            const int st = threadIdx.x >> 4, rr = threadIdx.x & 15, t_blk = st * kTSub + (rr / kSlices);
            const bool live = rr < kTSub * kSlices && t_blk < blk_toks;
            const int64_t gr = live ? tok_s[t_blk] * kSlices + (rr % kSlices) : 0;
            load_a_scale_row(as_base + st * kAStage + kACodeB + rr * 8, a.a_scales + (size_t) gr * (size_t) s_stride + (size_t) kt * 8, live, half_k);
        }
        bl.load_stage(bs, nb_blk, N_out, kt, half_k);
    };

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warp_m = warp >> 2, warp_n = warp & 3;
    const int group = lane >> 2, tig = lane & 3, a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16, sfa_row = ((lane & 1) << 3) | group;
    const int warp_t0 = warp_m * kLargeMt * kTSub;
    const int live_mt = warp_t0 < blk_toks ? min(kLargeMt, (blk_toks - warp_t0 + kTSub - 1) / kTSub) : 0;
    float acc[kLargeMt][kWarpR][4] = {};
    load_stage(0, 0); cp_commit();
    for (int kt = 0; kt < nkt; ++kt) {
        const bool has_next = kt + 1 < nkt;
        if (has_next) { load_stage((kt + 1) & 1, kt + 1); cp_commit(); cp_wait<1>(); }
        else cp_wait<0>();
        __syncthreads();
        const int stage = kt & 1;
        const uint8_t *as_base = smem + stage * kASlot, *bs = smem + 2 * kASlot + (size_t) stage * kBStage;
        const bool half_k = (kt == nkt - 1) && has_half_k;
        if (live_mt > 0) {
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                if (s == 1 && half_k) break;
                if constexpr (ROWS_N == 256) {
                    uint32_t af[kLargeMt][4] = {};
                    uint32_t asc[kLargeMt] = {};
#pragma unroll
                    for (int mt = 0; mt < kLargeMt; ++mt) {
                        if (mt < live_mt) {
                            const uint8_t* as_code = as_base + (warp_m * kLargeMt + mt) * kAStage;
                            const uint8_t* as_scale = as_code + kACodeB;
                            ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                                        smem_addr(as_code + a_row * 64 + swz64(a_row, s * 32 + a_col)));
                            asc[mt] = *reinterpret_cast<const uint32_t*>(as_scale + sfa_row * 8 + 4 * s);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kWarpR; ++r) {
                        const int sr = (SWIGLU ? (r < kWarpR / 2 ? warp_n * (kWarpCols / 2) + r * 8
                                                                 : ROWS_N / 2 + warp_n * (kWarpCols / 2) + (r - kWarpR / 2) * 8)
                                               : warp_n * kWarpCols + r * 8) + group;
                        uint32_t b0, b1, sb;
                        bl.load_frag(bs, nb_blk, N_out, sr, s, kt, tig, b0, b1, sb);
#pragma unroll
                        for (int mt = 0; mt < kLargeMt; ++mt) {
                            if (mt < live_mt) mma_fp4_m16n8k64(acc[mt][r], af[mt], b0, b1, asc[mt], sb);
                        }
                    }
                } else {
                    uint32_t b0[kWarpR], b1[kWarpR], sb[kWarpR];
#pragma unroll
                    for (int r = 0; r < kWarpR; ++r) {
                        const int sr = (SWIGLU ? (r < kWarpR / 2 ? warp_n * (kWarpCols / 2) + r * 8
                                                                 : ROWS_N / 2 + warp_n * (kWarpCols / 2) + (r - kWarpR / 2) * 8)
                                               : warp_n * kWarpCols + r * 8) + group;
                        bl.load_frag(bs, nb_blk, N_out, sr, s, kt, tig, b0[r], b1[r], sb[r]);
                    }
#pragma unroll
                    for (int mt = 0; mt < kLargeMt; ++mt) {
                        if (mt < live_mt) {
                            const uint8_t* as_code = as_base + (warp_m * kLargeMt + mt) * kAStage;
                            const uint8_t* as_scale = as_code + kACodeB;
                            uint32_t af[4];
                            ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        smem_addr(as_code + a_row * 64 + swz64(a_row, s * 32 + a_col)));
                            const uint32_t asc = *reinterpret_cast<const uint32_t*>(as_scale + sfa_row * 8 + 4 * s);
#pragma unroll
                            for (int r = 0; r < kWarpR; ++r) mma_fp4_m16n8k64(acc[mt][r], af, b0[r], b1[r], asc, sb[r]);
                        }
                    }
                }
            }
        }
        if (has_next) __syncthreads();
    }
    __syncthreads();
    float* w_ep = reinterpret_cast<float*>(smem) + warp * (16 * kEpStride);
    for (int mt = 0; mt < kLargeMt; ++mt) {
        const int t0 = (warp_m * kLargeMt + mt) * kTSub;
        if (t0 >= blk_toks) break;
        oz_epilogue_subtile<SWIGLU, FLAT, ROWS_N, kWarpCols, kWarpR>(
            a, w_ep, acc[mt], a_gs_s, t0, min(kTSub, blk_toks - t0), base_row + t0,
            nb_blk, warp_n, N_out, ws2_0, ws2_1, lane);
    }
}

}  // namespace basalt::prefill::fp4::oz
