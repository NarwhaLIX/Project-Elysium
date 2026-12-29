// src/models/deepseek41/safetensors_layout.hpp - pure-host HF .safetensors layout provider & transforms for deepseek41.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// Pure-host description of one layer's Engram shard planes (converted to PleReader/RamTable segments at load).
struct StEngramShardSeg {
    uint64_t row_start = 0;
    uint64_t row_count = 0;
    int codes_shard = -1;
    uint64_t codes_off = 0;
    int scales_shard = -1;
    uint64_t scales_off = 0;
};

/// Registers the deepseek41 SafetensorsLayoutProvider (idempotent).
void register_safetensors_provider();

/// Shard path holding `embed.weight` (empty if metadata-only or missing).
std::string st_embed_shard_path(const core::SafetensorsDir& dir);

/// Reads the held binary `engram.token_map` section produced by `build_pack_meta()`.
bool read_st_engram_token_map(const core::ModelFile& file, std::vector<int32_t>& out, std::string& err);

/// Maps a canonical GGUF dense tensor name (`output.weight`, `blk.<l>.*`) to its HF safetensors name.
std::string st_hf_tensor_name(const std::string& gguf_name);

/// Exact 32x32 block-FP8 (F8_E4M3 + F8_E8M0) -> Type-46 MXFP8 (132 B / 128 vals). Hard-rejects NaN & 0xFF.
bool fp8_block_to_mxfp8(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t cols,
                        uint8_t* out, std::string& err);

/// Exact 32x32 block-FP8 (F8_E4M3 + F8_E8M0) -> BF16. Hard-rejects NaN, 0xFF, non-finite, & non-exact BF16.
bool fp8_block_to_bf16(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t cols,
                       uint16_t* out, std::string& err);

/// PleReader::RowAssembleFn callback assembling one Type-43 Engram row (264 B) from 256 codes + 8 scales.
bool engram_row_assemble(const void* ctx, const uint8_t* codes, const uint8_t* scales,
                         uint8_t* out, std::string& err);

/// Reads & converts one canonical GGUF dense tensor into `out` (`expected_bytes`), applying exact zero-quant
/// block-FP8->MXFP8/BF16, BF16->F32 widening, or `engram_gate = q_weight * k_weight`.
bool read_st_dense_tensor(const core::SafetensorsDir& dir, const std::string& gguf_name, int ggml_type,
                          uint64_t expected_bytes, uint8_t* out, std::string& err);

/// Builds Mxfp4Type39 RepackExpertSpec tables for global layers `[layer_lo, layer_lo + n_layers)`.
bool build_st_expert_specs(const core::SafetensorsDir& dir, int layer_lo, int n_layers, int n_expert,
                           int h, int ff, std::vector<std::vector<core::RepackExpertSpec>>& specs, std::string& err);

/// Builds split-plane Engram shard segments across `engram_layers` and asserts total rows == `expected_rows`.
bool build_st_engram_segments(const core::SafetensorsDir& dir, const std::vector<int>& engram_layers,
                              uint64_t expected_rows, std::vector<StEngramShardSeg>& out_segs, std::string& err);

}  // namespace basalt::models::deepseek41
