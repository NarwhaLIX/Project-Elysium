// src/models/qwen4exp/safetensors_layout.hpp - pure-host HF .safetensors layout & PLE metadata for qwen4exp.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "models/qwen4exp/safetensors_quant.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

struct Qwen4ExpSpec {
    int64_t hidden = 2048, layers = 40, heads = 16, kv_heads = 2, head_dim = 256;
    int64_t rope_dim = 64, experts = 512, used = 10, moe_ff = 512, shared_ff = 512;
    int64_t gdn_k_heads = 16, gdn_v_heads = 32, gdn_k_dim = 128, gdn_v_dim = 128, gdn_conv = 4;
    int64_t hc = 4, hc_lowrank = 320, idx_heads = 4, idx_kv_heads = 1, idx_dim = 256, idx_ratio = 4, idx_budget = 2048;
    int64_t ple_layer = -1, ple_embed = 2048, ple_ngram = 3, ple_heads_per_ngram = 8, ple_conv = 4;
    int64_t ple_vocab_base = 20000000, ple_vocab_div = 128, ple_seed = 1234, ple_parts = 512;
    int64_t eos_token_id = 248044, image_token_id = 0, context = 32768, vocab = 248320, qsa_interval = 4;
    int64_t mrope_section[4] = {0, 0, 0, 0};
    float rope_theta = 1000000.0f, eps = 1e-6f;
    bool mrope_interleaved = false, norm_topk = true, gdn_gate_silu = true;
    int shape_idx = -1;
    std::string prefix;
    std::vector<bool> is_qsa;

    int64_t hc_dim() const { return hc * hidden; }
    int64_t gdn_key_width() const { return gdn_k_heads * gdn_k_dim; }
    int64_t gdn_value_width() const { return gdn_v_heads * gdn_v_dim; }
    int64_t gdn_conv_channels() const { return 2 * gdn_key_width() + gdn_value_width(); }
    int64_t ple_heads() const { return ple_heads_per_ngram * (ple_ngram - 1); }
    int64_t ple_head_dim() const { return ple_heads() > 0 ? ple_embed / ple_heads() : 0; }
    bool use_hc_fp8() const { return hidden == 2048 && hc_lowrank == 256; }
    bool use_head_i8() const { return hidden == 2048 && vocab > 0 && (vocab % 128 == 0); }
};

enum class StPleKind : uint8_t { None = 0, Nvfp4 = 1, Fp8 = 2, Bf16 = 3, F32 = 4 };

struct StPleInfo {
    StPleKind kind = StPleKind::None;
    int head_dim = 0;
    uint64_t total_rows = 0;
    uint32_t code_row_bytes = 0;     ///< raw source code plane bytes/row (F32 = 640 B in RamTable)
    uint32_t scale_row_bytes = 0;    ///< raw source scale plane bytes/row (NVFP4 = 10 B, others 0)
    uint32_t direct_row_bytes = 0;   ///< assembled Direct-mode row bytes (<= PLE_ROW_BYTES_MAX = 320; F32 narrows to BF16)
    float global_scale = 1.0f;
    std::vector<std::string> shard_paths;       ///< compacted to only shards referenced by PLE tensors
    std::vector<ngram::SplitSegment> segments;  ///< shard indices reference `shard_paths` above

    /// Exact RamTable footprint for UMA auto `--ple-io ram` (F32 stays raw 640 B/row in RAM).
    uint64_t ram_bytes() const { return total_rows * (uint64_t) (code_row_bytes + scale_row_bytes); }
};

bool parse_qwen4exp_spec(const core::Json& config, const core::SafetensorsDir& dir,
                         Qwen4ExpSpec& out, std::string& err, bool require_shipping_shape = true);
bool detect_st_expert_kind(const core::SafetensorsDir& dir, const Qwen4ExpSpec& sp,
                           int& expert_type, bool& has_csf, std::string& err);

bool parse_st_ple(const core::SafetensorsDir& dir, const Qwen4ExpSpec& spec, StPleInfo& out, std::string& err);
uint64_t st_ple_table_bytes(const std::string& path);

std::map<std::string, core::HcFp8Copy> build_st_hc_fp8_entries(const Qwen4ExpSpec& spec);
void register_safetensors_provider();

}  // namespace basalt::models::qwen4exp
