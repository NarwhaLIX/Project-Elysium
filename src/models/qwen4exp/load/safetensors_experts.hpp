// src/models/qwen4exp/load/safetensors_experts.hpp - direct HF .safetensors expert arena and backend builder for qwen4exp.
#pragma once

#include "basalt/core/expert_source.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

/// Builds a repacked SafetensorsExpertSource for all routed experts of qwen4exp (NVFP4, NVFP4-CSF, or MXFP8).
bool build_qwen4exp_st_expert_source(const core::SafetensorsDir& dir, const core::ModelGeometry& g,
                                     std::unique_ptr<core::SafetensorsExpertSource>& out, std::string& err);

/// All-in-RAM default expert arena for direct HF .safetensors: repacks all experts once at startup in shard order
/// into a PinnedArena with permanently stable host/device pointers (snapshots full-ff offsets before TP=2 halving).
class SafetensorsExpertArena final : public core::ExpertSource {
public:
    SafetensorsExpertArena() = default;
    ~SafetensorsExpertArena() override;
    SafetensorsExpertArena(const SafetensorsExpertArena&) = delete;
    SafetensorsExpertArena& operator=(const SafetensorsExpertArena&) = delete;

    bool open(const core::SafetensorsDir& dir, const core::ModelGeometry& g, int threads, std::string& err);
    void close();

    bool mapped() const { return base_ != nullptr; }
    const uint8_t* blob(int64_t layer, int64_t expert) override;
    const uint8_t* resident_blob(int64_t layer, int64_t expert) const override;
    bool copy_blob(int64_t layer, int64_t expert, uint8_t* dst) override;
    int64_t reads() const override { return reads_; }
    bool pinned(int64_t layer, int64_t expert) const override;
    const uint8_t* device_alias(int64_t layer, int64_t expert) const override;
    const std::string& note() const { return note_; }
    double load_gib_per_second() const { return gib_per_s_; }

private:
    void* arena_ = nullptr;
    const uint8_t* base_ = nullptr;
    std::vector<const uint8_t*> dev_slice_;
    std::vector<uint64_t> layer_offsets_;
    std::vector<uint64_t> layer_blob_bytes_;
    uint64_t slice_bytes_ = 0;
    uint64_t pinned_bytes_ = 0;
    int64_t n_layers_ = 0, n_expert_ = 0, reads_ = 0;
    std::string note_;
    double gib_per_s_ = 0.0;
};

}  // namespace basalt::models::qwen4exp
