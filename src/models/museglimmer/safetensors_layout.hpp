// src/models/museglimmer/safetensors_layout.hpp - pure-host HF .safetensors layout provider and NVFP4/norm helpers.
#pragma once

#include "basalt/core/safetensors_reader.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

/// Registers the pure-host safetensors layout provider for muse_glimmer / muse_glimmer_text checkpoints (idempotent).
void register_safetensors_provider();

/// Maps a canonical Muse Glimmer norm name (e.g. `output_norm.weight`, `blk.0.attn_norm.weight`) to its HF tensor name.
std::string hf_norm_name(const core::SafetensorsDir& dir, const std::string& gguf_name);

/// Reads raw BF16 bytes of a Muse Glimmer norm from `dir`, validating dtype and exact `[n_embd]` shape.
bool read_st_norm_bf16(const core::SafetensorsDir& dir, const std::string& gguf_name, int64_t n_embd,
                       std::vector<uint16_t>& out, std::string& err);

/// Reads a Muse Glimmer norm from `dir` and applies exact FP32 widening (`centered ? 1.0f + w : w`).
bool read_st_norm_f32(const core::SafetensorsDir& dir, const std::string& gguf_name, int64_t n_embd,
                      bool centered, std::vector<float>& out, std::string& err);

/// Tiles row-major UE4M3 scales `[rows, K/16]` into NVFP4_PLANES 128x4 tiles, rejecting sign-bit (`>=0x80`) or NaN (`0x7F`).
bool tile_nvfp4_scales(const uint8_t* raw_scales, int64_t rows, int64_t K, uint8_t* tiled_out, std::string& err);

/// Validates and reads `.weight_scale` & `.weight_scale_2` for stacked `hf_bases` (`part_rows`), zero-pads scales to
/// `padded_rows`, validates UE4M3 bytes, asserts equal finite positive `weight_scale_2`, and writes tiled scales to `out_tiled`.
bool build_nvfp4_tiled_scales(const core::SafetensorsDir& dir, const std::vector<std::string>& hf_bases,
                              const std::vector<int64_t>& part_rows, int64_t K, int64_t padded_rows,
                              uint8_t* out_tiled, float& out_s2, std::string& err);

/// Pure-host NVFP4_PLANES assembly `[codes | tiled_scales]` for tests and reference cross-checks (zero CUDA).
bool build_nvfp4_planes_host(const core::SafetensorsDir& dir, const std::vector<std::string>& hf_bases,
                             const std::vector<int64_t>& part_rows, int64_t K, int64_t padded_rows,
                             std::vector<uint8_t>& out_planes, float& out_s2, std::string& err);

/// Validates layer MLP `weight_scale_2` equality (gate==up), `input_scale` equality (gate==up), and `down_proj.input_scale`.
bool validate_layer_mlp_scales(const core::SafetensorsDir& dir, const std::string& layer_hf_prefix,
                               float& gate_up_input_scale, float& down_input_scale, std::string& err);

}  // namespace basalt::models::museglimmer
