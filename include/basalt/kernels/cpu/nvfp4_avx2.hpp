// include/basalt/kernels/cpu/nvfp4_avx2.hpp - AVX2 multi-token dot products for NVFP4 expert rows against Q8_0
// activations, bitwise equal per token to ggml's single-token NVFP4 dot on an AVX2 CPU.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

class ExpertPool;

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool nvfp4_256_fits(int n_embd, int n_ff) noexcept;
/// ff[t][r] = swiglu(glu, g, u) with g = sg * gate_r . a[t], u = su * up_r . a[t], rows [r0, r1); gate rows at blob, up
/// at blob + up_off.
void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = sd * (w_r . a[t]), rows [r0, r1).
void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1);

/// The same two with the rows' dot spelled out, for the tests and benchmarks: `_base` uses `vpsignb` + `vpmaddubsw` +
/// `vpmaddwd`, `_dpbusd` uses AVX-VNNI `vpdpbusd` (callable only where cpu_avxvnni_ok()), `_vnni` uses AVX-VNNI-INT8
/// `vpdpbssd` directly on the signed bytes (callable only where cpu_avxvnni_int8_ok()). Every output bit is the same.
void nvfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_gu_rows_dpbusd(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                              const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                            const void* const* act, int nt, float* const* ff, int r0, int r1);
void nvfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                              float* const* out, int r0, int r1);
void nvfp4_256_down_rows_dpbusd(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                                float* const* out, int r0, int r1);
void nvfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                              float* const* out, int r0, int r1);

/// Per-token FP32 outlier bitmask (bit t set when amax > 64, amax > 12*rms, or non-finite).
uint32_t nvfp4_outlier_mask_f32(const float* const* x, int nt, int n) noexcept;
/// Split-slab NVFP4 (type 47) & GGML NVFP4 (type 40) lossless FP32 AVX2 kernels (opt-in lossy Q8 + outlier bypass).
void nvfp4_split_f32_256_gu_rows(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1, bool lossy_q8 = false);
void nvfp4_split_f32_256_down_rows(const uint8_t* blob, int n_embd, int n_ff, const float* const* h, int nt, float* const* out, int r0, int r1, bool lossy_q8 = false);
void nvfp4_split_f32_256_gu_swiglu(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* x, int nt, float* const* h, bool lossy_q8 = false);
void nvfp4_split_f32_256_down(const uint8_t* blob, int n_embd, int n_ff, const float* const* h, int nt, float* const* out, bool lossy_q8 = false);
void nvfp4_split_f32_256_expert(const uint8_t* blob, int n_embd, int n_ff, const SwiGlu& glu, const float* const* x, int nt, float* const* out, bool lossy_q8 = false);
void nvfp4_blk_f32_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu, const float* const* act, int nt, float* const* ff, int r0, int r1, bool lossy_q8 = false);
void nvfp4_blk_f32_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const float* const* h, int nt, float* const* out, int r0, int r1, bool lossy_q8 = false);

/// Portable AVX2 CPU MTP kernels over ExpertPool (dtype_code: 0=BF16, 1=F16, 2=F32; layout_code: 0=[I,H]+[H,I], 1=[H,2I]+[I,H]).
void mtp_swiglu_experts_f32_avx2(ExpertPool* pool, const void* const* gate_ptrs, const void* const* up_ptrs,
                                 const void* const* down_ptrs, const float* route_weights, const float* x_f32,
                                 float* out_f32, int K, int H, int I, int dtype_code, int layout_code);
void mtp_matvec_f32_avx2(ExpertPool* pool, const void* w_ptr, int dtype_code, const float* x_f32, float* out_f32,
                         int M_rows, int K_cols);

}  // namespace basalt::kernels::cpu
