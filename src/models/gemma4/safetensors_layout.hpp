// src/models/gemma4/safetensors_layout.hpp - pure-host Option-C HF .safetensors layout & transforms for gemma4.
#pragma once

#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

/// Registers the gemma4 / gemma4_unified Option-C direct HF safetensors layout provider.
void register_safetensors_provider();

/// Maps a logical GGUF tensor name (e.g. "blk.0.attn_q.weight", "output_norm.weight") to its HF tensor name.
std::string hf_tensor_name(const core::SafetensorsDir& dir, const std::string& gguf_name);

/// Reads an HF BF16 or F32 tensor into `out[0..expected_floats)` with BF16 -> F32 widening and finite check.
bool read_st_f32_tensor(const core::SafetensorsDir& dir, const std::string& hf_name,
                        uint64_t expected_floats, float* out, std::string& err);

/// Computes exact FP64 router weight `proj[E][H] * scale[H] / sqrt(H)` rounded once to FP32.
bool read_st_router_f32(const core::SafetensorsDir& dir, int layer_idx, int n_expert, int n_embd,
                        float* out, std::string& err);

/// Reads a scalar (or 1-element) F32/BF16 tensor from `dir`, validating finite and positive.
bool read_st_pos_scalar(const core::SafetensorsDir& dir, const std::string& hf_name, float& out, std::string& err);

/// Reads an HF FP8 E4M3 matrix `[src_rows, src_cols]` into zero-padded `[dst_rows, dst_cols]`, rejecting FP8 NaN.
bool read_st_fp8_padded(const core::SafetensorsDir& dir, const std::string& hf_weight,
                        int64_t src_rows, int64_t src_cols, int64_t dst_rows, int64_t dst_cols,
                        uint8_t* out, std::string& err);

/// Validates and tiles an HF NVFP4 matrix's UE4M3 scales into 128x4 NVFP4_PLANES order and resolves its global scale.
bool tile_st_nvfp4_scales(const core::SafetensorsDir& dir, const std::string& hf_base,
                          int64_t rows, int64_t K, uint8_t* out_tiled, float& out_s2, std::string& err);

/// Deterministic FP64 per-row `amax / 448` BF16 -> FP8 E4M3FN RNE head quantization (Locked Decision #3).
bool quantize_tied_bf16_to_fp8_head(const uint16_t* bf16_rows, int64_t rows, int64_t cols,
                                    uint8_t* codes_out, float* scales_out, std::string& err, int n_threads = 8);

/// Builds per-layer per-expert RepackExpertSpec descriptors (NVFP4 Type-40 3D/2D or MXFP8 Type-46 3D/2D).
bool build_st_expert_specs(const core::SafetensorsDir& dir, int n_layers, int n_expert, int h, int ff,
                           std::vector<std::vector<core::RepackExpertSpec>>& specs, std::string& err);

}  // namespace basalt::models::gemma4
