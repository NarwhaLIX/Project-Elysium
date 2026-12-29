// src/models/inkling2/safetensors_load.hpp - GPU upload & non-ExpertTier expert repack wiring for direct HF inkling2.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "models/inkling2/model.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::inkling2 {

using DevAllocFn = std::function<uint8_t*(uint64_t)>;

/// Builds and opens the SafetensorsExpertSource for direct HF inkling2 experts.
bool open_st_inkling_experts(const core::SafetensorsDir& dir, const Geometry& g,
                             std::unique_ptr<core::SafetensorsExpertSource>& out, std::string& err);

/// Plans a direct HF BF16 tensor load (fast-lane LoadItem with optional vocab truncation & Conv::Bf16ToQ8_0).
bool queue_st_bf16(const core::SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                   uint64_t expected_elems, uint8_t* dev_dst, uint8_t* host_dst, int device,
                   core::Conv conv, core::LoadPlan& reads, std::string& err);

/// Plans a direct HF fused projection slice (Q8_0 conversion + optional BF16 copy for --trunk bf16).
bool queue_st_proj_slice(const core::SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                         uint64_t elems, uint8_t* q8_dst, uint8_t* bf16_dst, int device,
                         core::LoadPlan& reads, std::string& err);

/// Plans a direct HF F32 tensor load via SafetensorsLoadBatch (widens BF16 -> F32, handles conv/flip/stack).
bool queue_st_f32(const core::SafetensorsDir& dir, const Geometry& g, const std::string& gguf_name,
                  uint64_t expected_floats, float* dev_dst, int device,
                  core::SafetensorsLoadBatch& batch, std::string& err);

/// Queues shard-sorted parallel even/odd expert repacking into VMM/VRAM, PeerExperts, and spill_host_ on `reads`.
bool queue_st_inkling_experts(const core::SafetensorsExpertSource& src, const Geometry& g,
                              const std::vector<LayerWeights>& layers, const SpillPlan& spill,
                              core::PeerExperts* peer, const std::vector<int32_t>& peer_slot,
                              const std::vector<uint8_t*>& spill_arena,
                              const std::function<int(int)>& card_device_of_layer, int main_device,
                              core::LoadPlan& reads, std::string& err);

}  // namespace basalt::models::inkling2
