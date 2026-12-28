// src/dense/moe_tier.hpp - offloaded routed-expert decode & layer-outer prefill seams for the dense stack.
#pragma once

#include "internal.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::dense {

/// Active layer-outer staging view shared between prefill_layer_outer and moe_apply_tier_chunk.
struct TierPrefillStage {
    int staged_layer = -1;
    bool full_layer_staged = false;
    uint8_t* stage_buf = nullptr;
    int stage_slots = 0;
    uint64_t blob_bytes = 0;
    uint64_t blob_aligned = 0;
    std::vector<int32_t> slot_expert;
};

/// Host-pinned and small device scratch for ExpertTier-backed routed MoE decode and prefill.
struct MoeTierScratch {
    int max_rows = 0;
    int max_pairs = 0;
    int hidden = 0;
    int n_experts = 0;
    uint64_t blob_bytes = 0;

    // Decode pinned staging (portable + mapped so CPU pool and optional peer GPUs can share rows).
    int32_t* h_idx = nullptr;
    float* h_xn = nullptr;
    float* h_cpu_y = nullptr;
    unsigned long long* h_ptr = nullptr;
    int32_t* h_start = nullptr;
    int32_t* h_dst = nullptr;
    int32_t* h_tok = nullptr;
    int32_t* h_ng = nullptr;
    std::vector<uint8_t> st_scratch;

    // Prefill staging metadata (allocated lazily on first offloaded prefill).
    unsigned long long* d_blobs = nullptr;
    unsigned long long* h_blobs = nullptr;
    int32_t* h_bounds = nullptr;
    int32_t* d_mask_bounds = nullptr;
    int32_t* h_mask_bounds = nullptr;
    uint8_t* h_stage_bounce = nullptr;
    size_t h_stage_bounce_bytes = 0;
    uint8_t* chunk_stage_dev = nullptr;
    int chunk_stage_slots = 0;
    TierPrefillStage* active_stage = nullptr;

    ~MoeTierScratch();
};

/// RAII unwind guard for offloaded decode (lookup -> run_reading_cpu).
struct TierDecodeReadsGuard {
    core::ExpertTier& tier;
    cudaStream_t stream = nullptr;
    spec::SpecQuarantineRing* quarantine = nullptr;
    bool done = false;
    TierDecodeReadsGuard(core::ExpertTier& t, cudaStream_t s, spec::SpecQuarantineRing* q = nullptr) noexcept : tier(t), stream(s), quarantine(q) {}
    ~TierDecodeReadsGuard() {
        if (done) return;
        tier.release_fetch(stream); tier.finish_cpu();
        std::string e; (void) tier.await_reads(e);
        if (quarantine) quarantine->clear();
    }
    TierDecodeReadsGuard(const TierDecodeReadsGuard&) = delete;
    TierDecodeReadsGuard& operator=(const TierDecodeReadsGuard&) = delete;
};

/// Allocates decode pinned staging buffers for an offloaded routed-expert Model.
bool init_moe_tier_scratch(Model& m, std::string& err);

/// Lazily ensures prefill blob tables and bounce buffers exist on m.tier_scratch.
bool ensure_prefill_tier_scratch(Model& m, uint64_t blob_bytes, std::string& err);

/// Dispatch seam replacing inline moe_apply in forward_ops.hpp (GPU-resident fast path + ExpertTier offload).
void moe_apply_dispatch(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                        bool chunk, cudaStream_t s, cudaEvent_t shared_ready = nullptr);

/// Offloaded prompt-chunk MoE execution (1-pass when full layer is staged, or bounded multi-pass with 0-ULP parity).
void moe_apply_tier_chunk(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                          cudaStream_t s, cudaEvent_t shared_ready = nullptr);

/// Layer-outer offloaded prompt prefill using core::ComputeBufferAlias + core::run_layer_outer_prefill.
bool prefill_layer_outer(Model& m, SessionState& st, const model::PrefillRequest& r, std::string& err,
                         const LayerOuterOpts* opts = nullptr);

}  // namespace basalt::dense
