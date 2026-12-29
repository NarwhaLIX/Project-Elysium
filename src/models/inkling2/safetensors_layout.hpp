// src/models/inkling2/safetensors_layout.hpp - pure-host HF .safetensors layout & transforms for inkling2.
#pragma once

#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

/// Registers the inkling2 direct HF safetensors layout provider. Safe to call multiple times.
void register_safetensors_provider();

/// Maps a logical GGUF tensor name (e.g. "blk.0.attn_q.weight") to its HF tensor name in `dir`.
/// Returns empty string for synthesized stack tensors ("blk.<l>.loop_msg_query.weight") or unknown names.
std::string hf_tensor_name(const core::SafetensorsDir& dir, int layer_count, const std::vector<bool>& swa,
                           const std::string& gguf_name);

/// Reads and transforms any logical F32 small/norm/conv/flip/stack tensor from `dir` into `out[0..expected_floats)`.
/// Widens HF BF16 -> F32 and rejects non-finite values.
bool read_st_f32_tensor(const core::SafetensorsDir& dir, const std::vector<bool>& swa, int loop_start,
                        int loop_end, int n_embd, int conv_k, const std::string& gguf_name,
                        uint64_t expected_floats, float* out, std::string& err);

/// Builds per-layer per-expert RepackExpertSpec descriptors (NVFP4 Type-40 or MXFP8 Type-46 even/odd fused).
bool build_st_expert_specs(const core::SafetensorsDir& dir, int n_layers, int n_expert, int h, int ff,
                           std::vector<std::vector<core::RepackExpertSpec>>& specs, std::string& err);

}  // namespace basalt::models::inkling2
