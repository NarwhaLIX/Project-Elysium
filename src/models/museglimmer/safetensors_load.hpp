// src/models/museglimmer/safetensors_load.hpp - GPU upload wiring for direct HF NVFP4 museglimmer checkpoints.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/safetensors_load.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "models/museglimmer/model.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace basalt::models::museglimmer {

using DevAllocFn = std::function<void*(uint64_t bytes)>;

/// Plans GPU allocations + fast-lane shard reads + tiled-scale / zero-pad transforms for `token_embd` and `output`.
bool plan_st_globals(const core::SafetensorsDir& dir, const Geometry& g, int device,
                     core::LoadPlan& reads, const DevAllocFn& alloc_fn,
                     Mat& embd, Mat& head, uint64_t& weight_bytes, std::string& err);

/// Plans GPU allocations + fast-lane shard reads + tiled-scale transforms + MLP input_scales for one layer.
/// All transforms attach to the caller's `layer_batch` (bound to attempt-local `layer_reads` for split-retry safety).
bool plan_st_layer(const core::SafetensorsDir& dir, const Geometry& g, int layer_idx, int device,
                   core::LoadPlan& layer_reads, core::SafetensorsLoadBatch& layer_batch,
                   const DevAllocFn& alloc_fn, LayerWeights& w, uint64_t& weight_bytes, std::string& err);

}  // namespace basalt::models::museglimmer
