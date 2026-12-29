// src/prefill/moe_fp4_ozaki.cu - Own TU for Ozaki-FP4 (S=3) Dyadic EFT + Dead-Lane T_SUB=5 split-plane GEMM & MoE.
// Runtime-K (zero hardcoded width literals), zero __expf, zero fast-math, nvcc --time <= 120s.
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

void ck_oz(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill ozaki-fp4: %s: %s", what, cudaGetErrorString(e));
        core::end_engine(1);
    }
}

template <auto Kern>
void ensure_dyn_smem(size_t smem) {
    if (smem <= 48 * 1024) return;
    static std::atomic<bool> set[64];
    int dev = 0;
    ck_oz(cudaGetDevice(&dev), "device");
    if (dev < 0 || dev >= 64) ck_oz(cudaErrorInvalidDevice, "device range");
    if (!set[dev].load(std::memory_order_acquire)) {
        ck_oz(cudaFuncSetAttribute((const void*) Kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "smem");
        set[dev].store(true, std::memory_order_release);
    }
}

template <bool PREFILL, bool SWIGLU, bool FLAT, int ROWS_N,
          typename BLoader = oz::SplitType47Loader<SWIGLU, FLAT, ROWS_N>>
void launch_ozaki(oz::OzakiKernelArgs a, int64_t y_blocks, cudaStream_t s) {
    constexpr size_t kSmem = PREFILL ? (2u * (8u * 1152u + BLoader::kBStage))
                                     : (2u * (1152u + BLoader::kBStage));
    static_assert(kSmem <= 73728u, "Ozaki-S3 SMEM must stay <= 73,728 B");
    constexpr const char* kWhat = PREFILL ? "ozaki prefill" : "ozaki smallm";
    if (y_blocks <= 0) return;
    if (a.N <= 0 || a.N > (int64_t) std::numeric_limits<int32_t>::max() - ROWS_N ||
        a.K <= 0 || a.K > (int64_t) std::numeric_limits<int32_t>::max()) {
        ck_oz(cudaErrorInvalidConfiguration, kWhat);
    }
    if constexpr (SWIGLU) {
        if (a.N < 2 || (a.N & 1) != 0) ck_oz(cudaErrorInvalidConfiguration, kWhat);
    }
    if constexpr (FLAT) {
        if (y_blocks > (int64_t) std::numeric_limits<int32_t>::max()) ck_oz(cudaErrorInvalidConfiguration, kWhat);
    }
    const int64_t n_tiles = (a.N + ROWS_N - 1) / ROWS_N;
    if (n_tiles <= 0) return;
    if constexpr (PREFILL) ensure_dyn_smem<oz::k_ozaki_s3_prefill<SWIGLU, FLAT, ROWS_N, BLoader>>(kSmem);
    else ensure_dyn_smem<oz::k_ozaki_s3_smallm<SWIGLU, FLAT, ROWS_N, BLoader>>(kSmem);
    constexpr int64_t kMaxGridY = 65535;
    for (int64_t y0 = 0; y0 < y_blocks;) {
        const int64_t chunk_y = std::min<int64_t>(kMaxGridY, y_blocks - y0);
        a.y_offset = y0;
        if constexpr (PREFILL) {
            oz::k_ozaki_s3_prefill<SWIGLU, FLAT, ROWS_N, BLoader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        } else {
            oz::k_ozaki_s3_smallm<SWIGLU, FLAT, ROWS_N, BLoader><<<dim3((unsigned) n_tiles, (unsigned) chunk_y, 1), 256, kSmem, s>>>(a);
        }
        ck_oz(cudaGetLastError(), kWhat);
        y0 += chunk_y;
    }
}

void split_a4_ptrs(const void* a4, int64_t a4_rows, int64_t cols, const uint8_t*& codes, const uint8_t*& scales,
                   const float*& gs) {
    const auto* base = static_cast<const uint8_t*>(a4);
    codes = base;
    scales = base + oz::a4_codes_bytes(a4_rows, cols);
    gs = reinterpret_cast<const float*>(base + oz::a4_gs_offset(a4_rows, cols));
}

}  // namespace

size_t ozaki_a4_bytes(int64_t rows, int64_t cols) { return oz::a4_total_bytes(rows, cols); }

int64_t ozaki_max_blocks(int64_t total_rows, int n_experts, bool small_m) {
    const int64_t blk = small_m ? oz::kTSub : oz::kLargeBlkTokens;
    return (total_rows + blk - 1) / blk + n_experts;
}

void ozaki_plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, bool small_m, void* stream) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill ozaki-fp4: %d experts to plan", n);
        core::end_engine(1);
    }
    const int blk = small_m ? oz::kTSub : oz::kLargeBlkTokens;
    oz::k_ozaki_plan_blocks<<<1, (n + 31) / 32 * 32, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, blk);
    ck_oz(cudaGetLastError(), "ozaki plan blocks");
}

void ozaki_quantize_bf16(const uint16_t* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* a4,
                         void* stream, uint8_t* underflow_flags) {
    if (rows <= 0) return;
    if ((cols & 63) != 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4: cols %lld not a multiple of 64", (long long) cols);
        core::end_engine(1);
    }
    auto* base = static_cast<uint8_t*>(a4);
    uint8_t* scales = base + oz::a4_codes_bytes(rows, cols);
    auto* gs = reinterpret_cast<float*>(base + oz::a4_gs_offset(rows, cols));
    oz::k_quant_s3_dyadic<uint16_t><<<(unsigned) ((rows + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        x, ids, base, scales, gs, underflow_flags, rows, cols, ld);
    ck_oz(cudaGetLastError(), "ozaki quantize bf16");
}

void ozaki_quantize_f32(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* a4,
                        void* stream, uint8_t* underflow_flags) {
    if (rows <= 0) return;
    if ((cols & 63) != 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4: cols %lld not a multiple of 64", (long long) cols);
        core::end_engine(1);
    }
    auto* base = static_cast<uint8_t*>(a4);
    uint8_t* scales = base + oz::a4_codes_bytes(rows, cols);
    auto* gs = reinterpret_cast<float*>(base + oz::a4_gs_offset(rows, cols));
    oz::k_quant_s3_dyadic<float><<<(unsigned) ((rows + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        x, ids, base, scales, gs, underflow_flags, rows, cols, ld);
    ck_oz(cudaGetLastError(), "ozaki quantize f32");
}

void ozaki_dense_gemm(const uint8_t* w_codes, const uint8_t* w_scales, float w_ws2, const void* a4, int64_t M,
                      int64_t N, int64_t K, float* dst_f32, uint16_t* dst_bf16, int64_t ld_dst, void* stream) {
    if (M <= 0 || N <= 0) return;
    if ((K & 63) != 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4: K %lld not a multiple of 64", (long long) K);
        core::end_engine(1);
    }
    oz::OzakiKernelArgs a{};
    a.w_codes = w_codes;
    a.w_scales = w_scales;
    a.w_ws2 = w_ws2;
    split_a4_ptrs(a4, M, K, a.a_codes, a.a_scales, a.a_gs);
    a.dst_f32 = dst_f32;
    a.dst_bf16 = dst_bf16;
    a.M = M;
    a.N = N;
    a.K = K;
    a.ld_dst = ld_dst;
    const auto s = (cudaStream_t) stream;
    const bool small_m = M <= 3 * oz::kTSub;
    const bool narrow_n = N <= 1024;
    if (small_m) {
        const int64_t yb = (M + oz::kTSub - 1) / oz::kTSub;
        if (narrow_n) launch_ozaki<false, false, false, 128>(a, yb, s);
        else launch_ozaki<false, false, false, 256>(a, yb, s);
    } else {
        const int64_t yb = (M + oz::kLargeBlkTokens - 1) / oz::kLargeBlkTokens;
        if (narrow_n) launch_ozaki<true, false, false, 128>(a, yb, s);
        else launch_ozaki<true, false, false, 256>(a, yb, s);
    }
}

void ozaki_dense_planes_gemm(const void* w_planes, const float* w_ws2_dev, const void* a4,
                             int64_t M, int64_t N, int64_t K, float* dst_f32, uint16_t* dst_bf16,
                             int64_t ld_dst, void* stream, bool add_bf16) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (w_planes == nullptr || a4 == nullptr || (N & 127) != 0 || (K & 63) != 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4: planes invalid args (N=%lld K=%lld)",
                           (long long) N, (long long) K);
        core::end_engine(1);
    }
    oz::OzakiKernelArgs a{};
    a.w_codes = static_cast<const uint8_t*>(w_planes);
    a.w_scales = a.w_codes + ((size_t) N * (size_t) K) / 2;
    a.w_ws2_dev = w_ws2_dev;
    a.w_ws2 = 1.0f;
    split_a4_ptrs(a4, M, K, a.a_codes, a.a_scales, a.a_gs);
    a.dst_f32 = dst_f32;
    a.dst_bf16 = dst_bf16;
    a.M = M;
    a.N = N;
    a.K = K;
    a.ld_dst = ld_dst;
    a.add_bf16 = (add_bf16 && dst_bf16 != nullptr) ? 1 : 0;
    const auto s = (cudaStream_t) stream;
    if (M <= 3 * oz::kTSub) {
        const int64_t yb = (M + oz::kTSub - 1) / oz::kTSub;
        launch_ozaki<false, false, false, 128, oz::PlanesType45Loader<false, false, 128>>(a, yb, s);
    } else {
        const int64_t yb = (M + oz::kLargeBlkTokens - 1) / oz::kLargeBlkTokens;
        const int64_t n256 = N / 256;
        const bool use_256 = (n256 > 0) && (yb >= (170 + n256 - 1) / n256);
        if (use_256)
            launch_ozaki<true, false, false, 256, oz::PlanesType45Loader<false, false, 256>>(a, yb, s);
        else
            launch_ozaki<true, false, false, 128, oz::PlanesType45Loader<false, false, 128>>(a, yb, s);
    }
}

void ozaki_moe_split(const OzakiMoeArgs& m, void* stream) {
    if (m.n_experts <= 0 || m.blocks <= 0 || m.w_rows <= 0) return;
    if ((m.w_cols & 63) != 0) {
        basalt::log::error("basalt", "prefill ozaki-fp4: moe w_cols %lld not a multiple of 64", (long long) m.w_cols);
        core::end_engine(1);
    }
    oz::OzakiKernelArgs a{};
    a.base = m.base;
    a.stride = m.stride;
    a.blobs = m.blobs;
    a.bounds = m.bounds;
    a.blk_off = m.blk_off;
    a.ids = m.ids;
    a.dst_ids = m.dst_ids;
    a.n_experts = m.n_experts;
    a.hidden = m.hidden;
    a.ff = m.ff;
    split_a4_ptrs(m.a4, m.a4_rows, m.w_cols, a.a_codes, a.a_scales, a.a_gs);
    a.dst_f32 = m.dst_f32;
    a.dst_bf16 = m.dst_bf16;
    a.N = m.w_rows;
    a.K = m.w_cols;
    a.ld_dst = m.ld_dst;
    a.gate_softcap = m.gate_softcap;
    a.up_softcap = m.up_softcap;
    a.swiglu_limit = m.swiglu_limit;
    a.gelu = m.gelu ? 1 : 0;
    const auto s = (cudaStream_t) stream;
    // Use wide ROWS_N=256 tile only when the 256-col grid still saturates the GPU (>= 170 CTAs);
    // otherwise keep ROWS_N=128 for 2x grid parallelism and 2 CTAs/SM occupancy.
    const int64_t n256 = a.N / 256;
    const bool use_256 = (n256 > 0) && !m.small_m && (m.blocks >= (170 + n256 - 1) / n256);
    if (m.small_m) {
        if (m.swiglu) launch_ozaki<false, true, true, 128>(a, m.blocks, s);
        else launch_ozaki<false, false, true, 128>(a, m.blocks, s);
    } else {
        if (m.swiglu) {
            if (use_256) launch_ozaki<true, true, true, 256>(a, m.blocks, s);
            else launch_ozaki<true, true, true, 128>(a, m.blocks, s);
        } else {
            if (use_256) launch_ozaki<true, false, true, 256>(a, m.blocks, s);
            else launch_ozaki<true, false, true, 128>(a, m.blocks, s);
        }
    }
}

void ozaki_warm() {
    cudaFuncAttributes attr;
    (void) cudaFuncGetAttributes(&attr, oz::k_quant_s3_dyadic<uint16_t>);
    (void) cudaGetLastError();
}

}  // namespace basalt::prefill::fp4
