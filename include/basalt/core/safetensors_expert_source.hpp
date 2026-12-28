// include/basalt/core/safetensors_expert_source.hpp - zero-reconversion per-expert SliceSpec[2..6] source
// over raw Hugging Face multi-shard .safetensors files (NVFP4_SPLIT routed experts, 2D & 3D-fused BF16 MTP,
// and C-20a variable-E_l router masking).
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/safetensors_reader.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

enum class ExpertLayoutKind : uint8_t {
    None = 0,
    Nvfp4Split6 = 1,   ///< 6 slices: [dw | gw | uw | ds | gs | us] + 16B FP32 tail {s_gate, s_up, s_down, 0}
    Bf16Split3 = 2,    ///< 3 slices: 2D per-expert BF16 [down | gate | up] (e.g. 785-tensor MTP)
    Bf16Fused2 = 3,    ///< 2 slices: 3D-fused BF16 [down_proj[e] | gate_up_proj[e]] (e.g. 19-tensor MTP)
};

struct SliceSpec {
    int shard_idx = -1;
    uint64_t file_offset = 0;
    uint64_t dst_offset = 0;
    uint64_t bytes = 0;
};

struct ExpertEntry {
    ExpertLayoutKind kind = ExpertLayoutKind::None;
    uint8_t n_slices = 0;
    SliceSpec slices[6]{};
    float ws2[4] = {1.0f, 1.0f, 1.0f, 0.0f};   ///< {s_gate, s_up, s_down, 0}
};

struct LayerExpertsMeta {
    int layer_id = 0;
    int n_experts = 0;                ///< C-20a: actual experts E_l present in this layer (<= max_experts)
    ExpertLayoutKind kind = ExpertLayoutKind::None;
    uint64_t blob_bytes = 0;
    uint64_t tail_offset = 0;
    StDtype dtype = StDtype::BF16;
    bool transposed_3d = false;
    bool is_mtp = false;
};

/// C-20a variable-E_l helper: sets router logits[t][e] = -inf for e in [E_l, E_max) so absent experts are never routed.
void mask_variable_expert_logits(float* logits, int ld, int n_tokens, int e_max, int e_layer);

class SafetensorsExpertSource {
public:
    bool open(const SafetensorsDir& dir, std::string& err);

    int n_layers() const { return n_layers_; }
    int max_experts() const { return max_experts_; }
    int hidden() const { return hidden_; }
    int ff() const { return ff_; }
    bool has_mtp_experts() const { return has_mtp_experts_; }
    bool mapped_elsewhere() const {
        return mapped_override_ >= 0 ? mapped_override_ != 0 : has_mtp_experts_;
    }
    void set_mapped_elsewhere(bool mapped) { mapped_override_ = mapped ? 1 : 0; }
    const std::vector<std::string>& shard_paths() const {
        static const std::vector<std::string> kEmpty;
        return dir_ ? dir_->shard_paths() : kEmpty;
    }

    /// Actual expert count E_l for layer `layer` (layer == n_layers() selects MTP layer).
    int layer_expert_count(int layer) const;
    const LayerExpertsMeta* layer_meta(int layer) const;
    const ExpertEntry* expert(int layer, int e) const;

    /// Byte size of one expert slab for `layer` (aligned to 16B for NVFP4_SPLIT).
    uint64_t blob_bytes(int layer) const;

    /// Read one expert into host buffer `dst` (at least `blob_bytes(layer)` bytes), assembling [dw|gw|uw|ds|gs|us|tail]
    /// or BF16 slices directly from raw HF shards.
    bool read_expert_blob(int layer, int e, uint8_t* dst, std::string& err) const;

    /// Queue all E_l experts of `layer` directly into `plan` targeting device memory `dev_base` (`E_l * blob_bytes(layer)` bytes).
    /// Also queues an `after_reads` step to place the 16B FP32 `ws2` tails (and zeros any padding bytes).
    bool queue_layer_to_device(int layer, uint8_t* dev_base, int device, LoadPlan& plan, std::string& err) const;

    /// Queue selected (layer, e) expert SliceSpec[2..6] reads into `plan` for ExpertTier RAM/GPU homes.
    /// `resolve(layer, e, host_dst, dev_dst, dev_id)` sets non-null `host_dst` and/or `dev_dst` (null = skip / lazy).
    bool queue_tier_experts(int n_layers, int n_experts,
                            const std::function<void(int, int, uint8_t*&, uint8_t*&, int&)>& resolve,
                            LoadPlan& plan, std::string& err) const;

private:
    bool index_layer(const SafetensorsDir& dir, int layer_id, const std::string& prefix, bool is_mtp, std::string& err);

    const SafetensorsDir* dir_ = nullptr;
    int n_layers_ = 0;
    int max_experts_ = 0;
    int hidden_ = 0;
    int ff_ = 0;
    bool has_mtp_experts_ = false;
    int8_t mapped_override_ = -1;   ///< -1 = auto (has_mtp_experts_), 0 = unbuffered, 1 = mapped elsewhere
    std::vector<LayerExpertsMeta> layers_;
    std::vector<std::vector<ExpertEntry>> entries_;
};

}  // namespace basalt::core
