// src/prefill/moe_fp4_ozaki_type40_unaligned.cu - Dedicated TU for unaligned Type-40 Ozaki-FP4 (S=3) MoE.
// Handles (K & 63) == 0 (incl. half-K tiles) and 4B-aligned weight layouts via ROWS_N=128, kBRowStride=112
// (<= 48 KiB dynamic SMEM, 2 CTAs/SM in 99 KiB on sm_120, 4B-predicated sub-matrix boundary fallback, zero fast-math).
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

void ck_oz40u(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40 unaligned: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

template <bool SWIGLU, bool FLAT, int ROWS_N>
struct Type40UnalignedLoader {
    static_assert(FLAT && ROWS_N == 128, "Type40UnalignedLoader requires FLAT and ROWS_N == 128");
    static constexpr int kBRowBytes = 72, kBRowStride = 112;
    static constexpr size_t kBStage = (size_t) ROWS_N * (size_t) kBRowStride;

    const uint8_t *w_src = nullptr, *w_end = nullptr;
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
        w_src = blob + a.w_off; row_bytes = (size_t) (a.K >> 6) * 36u; w_end = w_src + (size_t) a.N * row_bytes;
        const float* tail = reinterpret_cast<const float*>(blob + a.tail_off);
        ws2_0 = SWIGLU ? tail[0] : tail[2]; ws2_1 = SWIGLU ? tail[1] : 0.0f;
    }

    __device__ __forceinline__ void load_stage(uint8_t* bs, int nb_blk, int N_out, int kt, bool half_k) const {
        const int sr = (int) threadIdx.x >> 1, part = (int) threadIdx.x & 1;
        const uint8_t* const src = w_src + (size_t) weight_row(nb_blk, N_out, sr) * row_bytes + (size_t) kt * kBRowBytes;
        const size_t valid_b = half_k ? 36u : 72u;
        const uintptr_t wb = reinterpret_cast<uintptr_t>(w_src), we = reinterpret_cast<uintptr_t>(w_end);
        const uintptr_t sa = reinterpret_cast<uintptr_t>(src), align_off = sa & 15u, ba = sa - align_off;
        const uintptr_t end_off = align_off + valid_b;
        uint8_t* const dst_row = bs + (size_t) sr * kBRowStride;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const uintptr_t coff = (uintptr_t) ((part * 3 + i) << 4);
            if (coff >= end_off) continue;
            const uintptr_t pa = ba + coff;
            uint8_t* const dst16 = dst_row + coff;
            if (!half_k && pa >= wb && pa < we && (we - pa) >= 16u) {
                oz::cp_async16(dst16, reinterpret_cast<const uint8_t*>(pa));
            } else {
#pragma unroll
                for (uintptr_t o = 0; o < 16u; o += 4u) {
                    const uintptr_t qa = pa + o;
                    uint8_t* const d4 = dst16 + o;
                    if (qa >= sa && (qa - sa) < valid_b && qa >= wb && qa < we && (we - qa) >= 4u)
                        oz::cp_async4(d4, reinterpret_cast<const uint8_t*>(qa));
                    else *reinterpret_cast<uint32_t*>(d4) = 0u;
                }
            }
        }
    }

    __device__ __forceinline__ void load_frag(const uint8_t* bs, int nb_blk, int N_out, int sr, int s, int kt,
                                              int tig, uint32_t& b0, uint32_t& b1, uint32_t& sb) const {
        const uintptr_t src_addr = reinterpret_cast<uintptr_t>(
            w_src + (size_t) weight_row(nb_blk, N_out, sr) * row_bytes + (size_t) kt * kBRowBytes);
        const uint8_t* const p = bs + (size_t) sr * kBRowStride + (src_addr & 15u) + (size_t) s * 36u;
        b0 = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig); b1 = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
        const uint32_t v = *reinterpret_cast<const uint32_t*>(p) & 0x7F7F7F7Fu;
        sb = v & ~oz::vcmpeq4_u32(v, 0x7F7F7F7Fu);
    }
};

template <auto Kern>
void ensure_dyn_smem_unaligned(size_t smem) {
    if (smem <= 40 * 1024) return;
    static std::atomic<bool> set[64];
    int dev = 0; ck_oz40u(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck_oz40u(cudaErrorInvalidDevice, "device range");
    if (!set[dev].load(std::memory_order_acquire)) {
        ck_oz40u(cudaFuncSetAttribute((const void*) Kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem");
        set[dev].store(true, std::memory_order_release);
    }
}

template <bool PREFILL, bool SWIGLU>
void launch_ozaki_type40_unaligned(oz::OzakiKernelArgs a, int64_t y_blocks, cudaStream_t s) {
    using Loader = Type40UnalignedLoader<SWIGLU, true, 128>;
    constexpr size_t kSmem = PREFILL ? (2u * (8u * 1152u + Loader::kBStage)) : (2u * (1152u + Loader::kBStage));
    static_assert(kSmem <= 49152u, "Type-40 unaligned Ozaki-S3 dynamic SMEM must stay <= 48 KiB");
    constexpr const char* kWhat = PREFILL ? "ozaki type40 unaligned prefill" : "ozaki type40 unaligned smallm";
    if (y_blocks <= 0) return;
    if (a.N <= 0 || a.N > (int64_t) std::numeric_limits<int32_t>::max() - 128 || a.K <= 0 ||
        a.K > (int64_t) std::numeric_limits<int32_t>::max() || y_blocks > (int64_t) std::numeric_limits<int32_t>::max() ||
        (SWIGLU && (a.N < 2 || (a.N & 1) != 0)))
        ck_oz40u(cudaErrorInvalidConfiguration, kWhat);
    const int64_t n_tiles = (a.N + 127) / 128;
    if constexpr (PREFILL) ensure_dyn_smem_unaligned<oz::k_ozaki_s3_prefill<SWIGLU, true, 128, Loader>>(kSmem);
    else ensure_dyn_smem_unaligned<oz::k_ozaki_s3_smallm<SWIGLU, true, 128, Loader>>(kSmem);
    for (int64_t y0 = 0; y0 < y_blocks;) {
        const int64_t chunk_y = std::min<int64_t>(65535, y_blocks - y0);
        a.y_offset = y0;
        if constexpr (PREFILL)
            oz::k_ozaki_s3_prefill<SWIGLU, true, 128, Loader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        else
            oz::k_ozaki_s3_smallm<SWIGLU, true, 128, Loader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        ck_oz40u(cudaGetLastError(), kWhat);
        y0 += chunk_y;
    }
}

}  // namespace

void ozaki_moe_type40_unaligned(const OzakiMoeArgs& m, void* stream) {
    if (m.n_experts <= 0 || m.blocks <= 0 || m.w_rows <= 0) return;
    if (m.w_cols <= 0 || (m.w_cols & 63) != 0 || m.a4 == nullptr || m.a4_rows <= 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40 unaligned: requires (K&63)==0 and valid a4 (K=%lld)", (long long) m.w_cols);
        core::end_engine(1);
    }
    const size_t row_bytes = (size_t) (m.w_cols >> 6) * 36u;
    const uintptr_t align_mask = (uintptr_t) row_bytes | (uintptr_t) m.w_off |
                                 (m.blobs ? (uintptr_t) 0u : ((uintptr_t) m.base | (uintptr_t) m.stride));
    if ((align_mask & 3u) != 0u || (m.tail_off & 3u) != 0u) {
        basalt::log::error("basalt", "prefill ozaki-fp4 type40 unaligned: requires 4B weight layout and 4B tail_off");
        core::end_engine(1);
    }
    const auto* a4_base = static_cast<const uint8_t*>(m.a4);
    oz::OzakiKernelArgs a{};
    a.base = m.base; a.stride = m.stride; a.w_off = m.w_off; a.tail_off = m.tail_off;
    a.blobs = m.blobs; a.bounds = m.bounds; a.blk_off = m.blk_off; a.ids = m.ids; a.dst_ids = m.dst_ids;
    a.n_experts = m.n_experts; a.hidden = m.hidden; a.ff = m.ff;
    a.a_codes = a4_base; a.a_scales = a4_base + oz::a4_codes_bytes(m.a4_rows, m.w_cols);
    a.a_gs = reinterpret_cast<const float*>(a4_base + oz::a4_gs_offset(m.a4_rows, m.w_cols));
    a.dst_f32 = m.dst_f32; a.dst_bf16 = m.dst_bf16; a.N = m.w_rows; a.K = m.w_cols; a.ld_dst = m.ld_dst;
    a.gate_softcap = m.gate_softcap; a.up_softcap = m.up_softcap; a.swiglu_limit = m.swiglu_limit; a.gelu = m.gelu ? 1 : 0;
    const auto s = (cudaStream_t) stream;
    if (m.small_m) m.swiglu ? launch_ozaki_type40_unaligned<false, true>(a, m.blocks, s) : launch_ozaki_type40_unaligned<false, false>(a, m.blocks, s);
    else m.swiglu ? launch_ozaki_type40_unaligned<true, true>(a, m.blocks, s) : launch_ozaki_type40_unaligned<true, false>(a, m.blocks, s);
}

}  // namespace basalt::prefill::fp4
