// src/models/qwen35/safetensors_layout.hpp - pure-host HF .safetensors layout provider for qwen35 / qwen35moe.
#pragma once

namespace basalt::models::qwen35 {

/// Registers the pure-host safetensors layout provider for qwen3_5 and qwen3_5_moe checkpoints (idempotent).
void register_safetensors_provider();

}  // namespace basalt::models::qwen35
