// src/prefill/moe_fp4_ozaki_type40.cu - Dedicated TU for aligned Type-40 (GGML_TYPE_NVFP4) Ozaki-FP4 (S=3) MoE.
// Enforces (K & 127) == 0 and 8B alignment, SPLIT_HALF (j, j+8) quantizer, unsigned UE4M3 scales, tail[2] down scale,
// exact IEEE expf via moe_fp4_ozaki.cuh BLoader policy (zero __expf, zero fast-math, <= 59,392 B SMEM).
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "moe_fp4_ozaki.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <limits>

namespace basalt::prefill::fp4 {
namespace {

void ck_oz40(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

template <bool SWIGLU, bool FLAT, int ROWS_N>
struct Type40AlignedLoader {
    static constexpr int kBRowBytes = 72, kBRowStride = 80;
    static constexpr size_t kBStage = (size_t) ROWS_N * (size_t) kBRowStride;
    static_assert(ROWS_N == 128 || ROWS_N == 256, "ROWS_N must be 128 or 256");

    const uint8_t* w_src = nullptr;
    size_t row_bytes = 0;

    __device__ __forceinline__ int64_t weight_row(int nb_blk, int N_out, int sr) const {
        constexpr int kHalfN = ROWS_N / 2;
        if constexpr (SWIGLU) {
            const bool is_up = sr >= kHalfN;
            const int lr = min(nb_blk * kHalfN + (is_up ? (sr - kHalfN) : sr), N_out - 1);
            return is_up ? ((int64_t) N_out + lr) : (int64_t) lr;
        }
        return (int64_t) min(nb_blk * ROWS_N + sr, N_out - 1);
    }

    __device__ __forceinline__ void init(const oz::OzakiKernelArgs& a, int j, int /*N_out*/, float& ws2_0, float& ws2_1) {
        const uint8_t* blob = a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride;
        w_src = blob + a.w_off;
        row_bytes = (size_t) (a.K >> 6) * 36u;
        const float* tail = reinterpret_cast<const float*>(blob + a.tail_off);
        ws2_0 = SWIGLU ? tail[0] : tail[2];
        ws2_1 = SWIGLU ? tail[1] : 0.0f;
    }

    __device__ __forceinline__ void load_stage(uint8_t* bs, int nb_blk, int N_out, int kt, bool /*half_k*/) const {
        constexpr int kPasses = ROWS_N / 128;
        const int base_r = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int sr = p * 128 + base_r;
            const uint8_t* src = w_src + (size_t) weight_row(nb_blk, N_out, sr) * row_bytes + (size_t) kt * kBRowBytes;
            const int odd = (int) (((uintptr_t) src >> 3) & 1u);
            uint8_t* dst = bs + sr * kBRowStride;
            const int first = part * 16 + odd * 8;
            oz::cp_async16(dst + first + odd * 8, src + first);
            oz::cp_async16(dst + first + odd * 8 + 32, src + first + 32);
            if (part) { const int edge = odd ? 0 : 64; oz::cp_async8(dst + edge + odd * 8, src + edge); }
        }
    }

    __device__ __forceinline__ void load_frag(const uint8_t* bs, int nb_blk, int N_out, int sr, int s, int kt,
                                              int tig, uint32_t& b0, uint32_t& b1, uint32_t& sb) const {
        const uintptr_t src_addr =
            (uintptr_t) (w_src + (size_t) weight_row(nb_blk, N_out, sr) * row_bytes + (size_t) kt * kBRowBytes);
        const uint8_t* p = bs + sr * kBRowStride + (((int) ((src_addr >> 3) & 1u)) << 3) + s * 36;
        b0 = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
        b1 = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
        const uint32_t v = *reinterpret_cast<const uint32_t*>(p) & 0x7F7F7F7Fu;
        sb = v & ~oz::vcmpeq4_u32(v, 0x7F7F7F7Fu);
    }
};

__global__ void k_ozaki_write_blobs(const OzakiBlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}

template <auto Kern>
void ensure_dyn_smem40(size_t smem) {
    if (smem <= 48 * 1024) return;
    static std::atomic<bool> set[64];
    int dev = 0;
    ck_oz40(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck_oz40(cudaErrorInvalidDevice, "device range");
    if (!set[dev].load(std::memory_order_acquire)) {
        ck_oz40(cudaFuncSetAttribute((const void*) Kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem");
        set[dev].store(true, std::memory_order_release);
    }
}

template <bool PREFILL, bool SWIGLU, int ROWS_N>
void launch_ozaki_type40(oz::OzakiKernelArgs a, int64_t y_blocks, cudaStream_t s) {
    using Loader = Type40AlignedLoader<SWIGLU, true, ROWS_N>;
    constexpr size_t kSmem = PREFILL ? (2u * (8u * 1152u + Loader::kBStage)) : (2u * (1152u + Loader::kBStage));
    static_assert(kSmem <= 73728u, "Type-40 aligned Ozaki-S3 SMEM must stay <= 73,728 B");
    constexpr const char* kWhat = PREFILL ? "ozaki type40 prefill" : "ozaki type40 smallm";
    if (y_blocks <= 0) return;
    if (a.N <= 0 || a.N > (int64_t) std::numeric_limits<int32_t>::max() - ROWS_N ||
        a.K <= 0 || a.K > (int64_t) std::numeric_limits<int32_t>::max() ||
        y_blocks > (int64_t) std::numeric_limits<int32_t>::max())
        ck_oz40(cudaErrorInvalidConfiguration, kWhat);
    if constexpr (SWIGLU) { if (a.N < 2 || (a.N & 1) != 0) ck_oz40(cudaErrorInvalidConfiguration, kWhat); }
    const int64_t n_tiles = (a.N + ROWS_N - 1) / ROWS_N;
    if (n_tiles <= 0) return;
    if constexpr (PREFILL) ensure_dyn_smem40<oz::k_ozaki_s3_prefill<SWIGLU, true, ROWS_N, Loader>>(kSmem);
    else ensure_dyn_smem40<oz::k_ozaki_s3_smallm<SWIGLU, true, ROWS_N, Loader>>(kSmem);
    for (int64_t y0 = 0; y0 < y_blocks;) {
        const int64_t chunk_y = std::min<int64_t>(65535, y_blocks - y0);
        a.y_offset = y0;
        if constexpr (PREFILL)
            oz::k_ozaki_s3_prefill<SWIGLU, true, ROWS_N, Loader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        else
            oz::k_ozaki_s3_smallm<SWIGLU, true, ROWS_N, Loader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        ck_oz40(cudaGetLastError(), kWhat);
        y0 += chunk_y;
    }
}

template <typename XT>
void launch_quant_type40(const XT* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* a4,
                         void* stream, uint8_t* uf, const int32_t* row_begin, const int32_t* row_end,
                         int64_t a4_rows, const char* what) {
    if (rows <= 0) return;
    if ((cols & 63) != 0 || (row_begin == nullptr) != (row_end == nullptr)) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: invalid %s args (cols=%lld)", what, (long long) cols);
        core::end_engine(1);
    }
    const int64_t plane_rows = a4_rows > 0 ? a4_rows : rows;
    if (plane_rows <= 0 || rows > plane_rows) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: %s rows %lld exceeds plane %lld", what, (long long) rows, (long long) plane_rows);
        core::end_engine(1);
    }
    auto* base = static_cast<uint8_t*>(a4);
    uint8_t* scales = base + oz::a4_codes_bytes(plane_rows, cols);
    auto* gs = reinterpret_cast<float*>(base + oz::a4_gs_offset(plane_rows, cols));
    oz::k_quant_s3_dyadic<XT, true><<<(unsigned) ((rows + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        x, ids, base, scales, gs, uf, rows, cols, ld, row_begin, row_end);
    ck_oz40(cudaGetLastError(), what);
}

}  // namespace

void ozaki_write_blobs(const OzakiBlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kMaxBatch) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: write_blobs n=%d exceeds %d", t.n, kMaxBatch);
        core::end_engine(1);
    }
    k_ozaki_write_blobs<<<1, kMaxBatch, 0, (cudaStream_t) stream>>>(t, dst);
    ck_oz40(cudaGetLastError(), "ozaki write blobs");
}

void ozaki_quantize_type40_bf16(const uint16_t* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* a4,
                                void* stream, uint8_t* uf, const int32_t* row_begin, const int32_t* row_end,
                                int64_t a4_rows) {
    launch_quant_type40<uint16_t>(x, ids, rows, cols, ld, a4, stream, uf, row_begin, row_end, a4_rows, "quantize bf16");
}

void ozaki_quantize_type40_f32(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* a4,
                               void* stream, uint8_t* uf, const int32_t* row_begin, const int32_t* row_end,
                               int64_t a4_rows) {
    launch_quant_type40<float>(x, ids, rows, cols, ld, a4, stream, uf, row_begin, row_end, a4_rows, "quantize f32");
}

void ozaki_moe_type40_unaligned(const OzakiMoeArgs& m, void* stream);

void ozaki_moe_type40(const OzakiMoeArgs& m, void* stream) {
    if (m.n_experts <= 0 || m.blocks <= 0 || m.w_rows <= 0) return;
    if (m.w_cols <= 0 || (m.w_cols & 63) != 0 || m.a4 == nullptr || m.a4_rows <= 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: requires (K&63)==0 and valid a4 (K=%lld)", (long long) m.w_cols);
        core::end_engine(1);
    }
    const size_t row_bytes = (size_t) (m.w_cols >> 6) * 36u;
    const uintptr_t align_mask = (uintptr_t) row_bytes | (uintptr_t) m.w_off |
                                 (m.blobs ? (uintptr_t) 0u : ((uintptr_t) m.base | (uintptr_t) m.stride));
    if ((align_mask & 3u) != 0u || (m.tail_off & 3u) != 0u) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40: requires 4B weight layout and 4B tail_off");
        core::end_engine(1);
    }
    if (((m.w_cols & 127) != 0) || ((align_mask & 7u) != 0u)) {
        ozaki_moe_type40_unaligned(m, stream);
        return;
    }
    const auto* a4_base = static_cast<const uint8_t*>(m.a4);
    oz::OzakiKernelArgs a{};
    a.base = m.base; a.stride = m.stride; a.w_off = m.w_off; a.tail_off = m.tail_off;
    a.blobs = m.blobs; a.bounds = m.bounds; a.blk_off = m.blk_off; a.ids = m.ids; a.dst_ids = m.dst_ids;
    a.n_experts = m.n_experts; a.hidden = m.hidden; a.ff = m.ff;
    a.a_codes = a4_base;
    a.a_scales = a4_base + oz::a4_codes_bytes(m.a4_rows, m.w_cols);
    a.a_gs = reinterpret_cast<const float*>(a4_base + oz::a4_gs_offset(m.a4_rows, m.w_cols));
    a.dst_f32 = m.dst_f32; a.dst_bf16 = m.dst_bf16; a.N = m.w_rows; a.K = m.w_cols; a.ld_dst = m.ld_dst;
    a.gate_softcap = m.gate_softcap; a.up_softcap = m.up_softcap; a.swiglu_limit = m.swiglu_limit;
    a.gelu = m.gelu ? 1 : 0;
    const auto s = (cudaStream_t) stream;
    // Use wide ROWS_N=256 tile only when the 256-col grid still saturates the GPU (>= 170 CTAs);
    // otherwise keep ROWS_N=128 for 2x grid parallelism and 2 CTAs/SM occupancy.
    const int64_t n256 = a.N / 256;
    const bool use_256 = (n256 > 0) && !m.small_m && (m.blocks >= (170 + n256 - 1) / n256);
    if (m.small_m) {
        if (m.swiglu) launch_ozaki_type40<false, true, 128>(a, m.blocks, s);
        else launch_ozaki_type40<false, false, 128>(a, m.blocks, s);
    } else {
        if (m.swiglu) {
            if (use_256) launch_ozaki_type40<true, true, 256>(a, m.blocks, s);
            else launch_ozaki_type40<true, true, 128>(a, m.blocks, s);
        } else {
            if (use_256) launch_ozaki_type40<true, false, 256>(a, m.blocks, s);
            else launch_ozaki_type40<true, false, 128>(a, m.blocks, s);
        }
    }
}

}  // namespace basalt::prefill::fp4
