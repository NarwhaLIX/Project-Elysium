// src/models/gemma4/safetensors_load.hpp - GPU upload & expert source wiring for direct HF Option-C gemma4.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "models/gemma4/model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace basalt::models::gemma4 {

using DevAllocFn = std::function<void*(uint64_t)>;

/// Builds and opens the SafetensorsExpertSource for direct HF Option-C gemma4 MoE experts.
bool open_st_gemma4_experts(const core::SafetensorsDir& dir, const Geometry& g,
                            std::unique_ptr<core::SafetensorsExpertSource>& out, std::string& err);

/// Plans direct HF BF16 token embedding load into mapped host memory or VRAM fallback.
bool queue_st_embed(const core::SafetensorsDir& dir, int64_t n_vocab, int64_t n_embd,
                    uint8_t* dev_dst, uint8_t* host_dst, int device, core::LoadPlan& reads, std::string& err);

/// Plans direct HF FP8 lm_head OR strip-streamed 8-thread tied BF16 -> FP8 head quantization (Locked Decision #3).
bool queue_st_head(const core::SafetensorsDir& dir, int64_t n_vocab, int64_t n_embd, int device,
                   const DevAllocFn& alloc_fn, core::LoadPlan& reads, core::SafetensorsLoadBatch& batch,
                   Mat& out_head, uint64_t& weight_bytes, std::string& err);

/// Plans direct HF FP8 (with pad128 support) or NVFP4_PLANES dense projection load.
bool queue_st_mat(const core::SafetensorsDir& dir, const std::string& gguf_base, int64_t src_rows, int64_t src_K,
                  int64_t dst_rows, int64_t dst_K, bool nvfp4, int device, const DevAllocFn& alloc_fn,
                  core::LoadPlan& reads, core::SafetensorsLoadBatch& batch, Mat& out_mat,
                  uint64_t& weight_bytes, std::string& err);

/// Plans direct HF F32 norm/layer_scalar (widening BF16 -> F32) or exact FP64 router weight upload.
bool queue_st_small(const core::SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                    uint64_t expected_floats, int device, const DevAllocFn& alloc_fn,
                    core::SafetensorsLoadBatch& batch, float*& out_dev, std::string& err);

}  // namespace basalt::models::gemma4
