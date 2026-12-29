// src/models/qwen4exp/load/safetensors_weights.hpp - Option 4A-Hybrid GPU weight upload for direct HF .safetensors.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/weights.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::core {
struct ModelGeometry;
}

namespace basalt::models::qwen4exp {

/// Parallel CPU hc8 table synthesis for kFlash / kMoe (!hc_fp8) direct safetensors.
bool build_st_hc8_table(const core::SafetensorsDir& dir, std::map<std::string, core::Hc8Copy>& out, std::string& err);

/// Queues upload of all resident arena tensors in `wt` (loaded via WeightTable::load_layout_only) onto `dev`.
bool queue_st_weight_table(const core::SafetensorsDir& dir, const core::WeightTable& wt, int dev,
                           core::LoadPlan& reads, std::string& err);

/// Allocates and queues kA3b FP8 hyper-connection matrices into `wt` for layers [lb, le) (+ output_hc) on `dev`.
bool place_st_hc_fp8(const core::SafetensorsDir& dir, core::WeightTable& wt, int64_t lb, int64_t le, int dev,
                     core::LoadPlan& reads, std::string& err);

struct StDenseI8Item {
    std::string name;
    uint8_t* codes = nullptr;
    uint8_t* scales = nullptr;
    uint8_t* q8 = nullptr;   ///< optional Q8_0 decode copy when in % 256 != 0
    uint64_t in = 0;
    uint64_t out = 0;
};

/// Queues parallel CPU int8 quantization + upload for DenseI8 tensors on `dev`.
bool queue_st_dense_i8(const core::SafetensorsDir& dir, const std::vector<StDenseI8Item>& items, int dev,
                       core::LoadPlan& reads, std::string& err);

struct StDenseI8Tp2Item {
    std::string name;
    uint8_t* codes0 = nullptr;
    uint8_t* scales0 = nullptr;
    uint8_t* codes1 = nullptr;
    uint8_t* scales1 = nullptr;
    uint64_t in = 0;
    uint64_t out = 0;
    uint64_t in_sub = 0;
    uint64_t out_sub = 0;
    int kind = 0;
};

/// Queues parallel CPU int8 quantization + TP=2 sharding + upload onto rank 0 (dev 0) and rank 1 (`dev1`).
bool queue_st_dense_i8_tp2(const core::SafetensorsDir& dir, const std::vector<StDenseI8Tp2Item>& items,
                           const core::ModelGeometry& g_full, int dev1, core::LoadPlan& reads, std::string& err);

/// Queues parallel CPU int8 quantization + upload of TP=2 rank-1 LM head slice [row0, row0 + n_rows) onto `dev`.
bool queue_st_tp2_head(const core::SafetensorsDir& dir, int64_t n_embd, int row0, int n_rows, void* head_w, int dev,
                       core::LoadPlan& reads, std::string& err);

}  // namespace basalt::models::qwen4exp
