// include/basalt/kernels/dequant_bf16.hpp - native GGUF blocks -> BF16 on the device, for the
// tensor-core GEMMs of batched prompt processing.
//
// One thread per 32-element group, transcribed from the reference `dequantize_row_*` functions of the pinned
// llama.cpp (`ggml/src/ggml-quants.c`, MIT): Q4_0 (2), Q5_0 (6), Q8_0 (8), Q3_K (11), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_NL (20), IQ4_XS (23) and Q2_0 (42).  A row-major (n_rows, n_cols) tensor of blocks becomes a row-major BF16
// matrix; `n_cols` must be a multiple of the type's block size.
#pragma once

#include <cstdint>

namespace basalt::kernels {

bool dequant_bf16_supported(int ggml_type) noexcept;

/// `rows` rows of `cols` values starting at block row `row0` (so a caller can dequantize a slice of a tensor).
void dequant_bf16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                  void* stream);

/// The same into FP16 bits (the prompt path's quantized-weight GEMMs: Q2_0 values are exact in FP16).
void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream);

/// The same into FP32 (tests and small tensors).
void dequant_f32(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, float* out, void* stream);

/// Transient lossless FP8 E4M3FN -> BF16 slice dequant (0-ULP vs FP64; scalar `*scale` or per-row `row_scales[row0+r]`).
void dequant_f8_to_bf16(const uint8_t* codes, const float* scale, const float* row_scales,
                        int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream);

/// Transient lossless NVFP4_SPLIT / NVFP4_PLANES -> BF16 slice dequant (adjacent nibbles + signed E4M3FN + `*scale`).
void dequant_nvfp4_split_to_bf16(const uint8_t* codes, const uint8_t* scales, const float* scale,
                                 int64_t row0, int64_t rows, int64_t cols, uint16_t* out, void* stream,
                                 bool tiled_scales = false);

}  // namespace basalt::kernels
