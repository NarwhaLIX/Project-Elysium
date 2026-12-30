// src/models/qwen35/safetensors_layout.cpp - pure-host HF .safetensors layout provider for qwen35 / qwen35moe.
#include "models/qwen35/safetensors_layout.hpp"

#include "basalt/core/safetensors_provider.hpp"
#include "basalt/core/safetensors_reader.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::qwen35 {
namespace {

using namespace basalt::core;
constexpr uint32_t kGgmlF32 = 0, kGgmlBf16 = 30, kGgmlF8 = 44, kGgmlNvfp4Planes = 45, kGgmlNvfp4Split = 47;

int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
float jf(const Json& o, const char* k, float d = 0.0f) { const Json* v = o.get(k); return v && v->is_number() ? (float) v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
MetaValue mv_u32(uint32_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; }
MetaValue mv_f32(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_str(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
Json j_flt(double f) { Json j; j.type = Json::Type::Float; j.f = f; return j; }
Json j_str(std::string s) { Json j; j.type = Json::Type::String; j.s = std::move(s); return j; }

uint64_t shape_numel(const SmallShape& s) {
    uint64_t n = 1;
    for (uint64_t d : s) { if (d == 0 || d > std::numeric_limits<uint64_t>::max() / n) return 0; n *= d; }
    return n;
}
const Json& text_cfg_of(const Json& root) { const Json* tc = root.get("text_config"); return (tc && tc->is_object()) ? *tc : root; }

std::string resolve_arch(const Json& root) {
    const Json& tc = text_cfg_of(root);
    auto check_mt = [](const std::string& mt) -> std::string {
        if (mt == "qwen3_5_moe" || mt == "qwen3_5_moe_text") return "qwen35moe";
        if (mt == "qwen3_5" || mt == "qwen3_5_text") return "qwen35";
        return {};
    };
    if (std::string a = check_mt(js(tc, "model_type")); !a.empty()) return a;
    return check_mt(js(root, "model_type"));
}

struct ParsedConfig {
    std::string arch;
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_head = 0, n_kv = 0, head_dim = 0;
    int n_experts = 0, n_experts_used = 0, moe_ff = 0, shared_ff = 0, dense_ff = 0;
    int gdn_k_heads = 0, gdn_v_heads = 0, gdn_head_dim = 128, gdn_conv = 4;
    int full_attn_interval = 4, context_length = 262144, mrope_section[3] = {0, 0, 0};
    float rms_eps = 1e-6f, rope_theta = 1e7f, partial_rotary = 0.25f;
    std::vector<std::string> layer_types;
};

ParsedConfig parse_cfg(const Json& root) {
    ParsedConfig c; c.arch = resolve_arch(root);
    const Json& tc = text_cfg_of(root);
    c.n_layers = ji(tc, "num_hidden_layers"); c.n_embd = ji(tc, "hidden_size"); c.n_vocab = ji(tc, "vocab_size");
    c.n_head = ji(tc, "num_attention_heads"); c.n_kv = ji(tc, "num_key_value_heads");
    c.head_dim = ji(tc, "head_dim", c.n_head > 0 ? c.n_embd / c.n_head : 0);
    c.n_experts = ji(tc, "num_experts"); c.n_experts_used = ji(tc, "num_experts_per_tok");
    c.moe_ff = ji(tc, "moe_intermediate_size"); c.shared_ff = ji(tc, "shared_expert_intermediate_size", c.moe_ff);
    c.dense_ff = ji(tc, "intermediate_size", c.moe_ff);
    c.gdn_k_heads = ji(tc, "linear_num_key_heads"); c.gdn_v_heads = ji(tc, "linear_num_value_heads");
    c.gdn_head_dim = ji(tc, "linear_key_head_dim", 128); c.gdn_conv = ji(tc, "linear_conv_kernel_dim", 4);
    c.full_attn_interval = ji(tc, "full_attention_interval", 4); c.context_length = ji(tc, "max_position_embeddings", 262144);
    c.rms_eps = jf(tc, "rms_norm_eps", 1e-6f); c.rope_theta = jf(tc, "rope_theta", 1e7f); c.partial_rotary = jf(tc, "partial_rotary_factor", 0.25f);
    if (const Json* rp = tc.get("rope_parameters"); rp && rp->is_object()) {
        c.rope_theta = jf(*rp, "rope_theta", c.rope_theta); c.partial_rotary = jf(*rp, "partial_rotary_factor", c.partial_rotary);
        if (const Json* ms = rp->get("mrope_section"); ms && ms->is_array() && ms->items.size() >= 3)
            for (int i = 0; i < 3; ++i) c.mrope_section[i] = (int) ms->items[(size_t) i].i64();
    }
    const int rot_half = (int) std::lround((double) c.head_dim * c.partial_rotary) / 2;
    if (c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2] != rot_half) { c.mrope_section[0] = rot_half; c.mrope_section[1] = c.mrope_section[2] = 0; }
    if (const Json* lt = tc.get("layer_types"); lt && lt->is_array()) for (const Json& x : lt->items) c.layer_types.push_back(x.s);
    return c;
}

void map_norm_or_vec(const SafetensorsDir& dir, std::map<std::string, MappedTensor>& out,
                     const std::string& gguf_name, const std::string& hf_name, uint32_t ggml_type,
                     StTransform tr, std::vector<uint64_t> fallback_shape) {
    const ShardTensor* raw = dir.find_raw(hf_name); if (!raw) return;
    MappedTensor m{gguf_name, hf_name, "", "", false, ggml_type, {}, tr, false, false, false};
    if (!raw->shape.empty()) {
        if (tr == StTransform::GdnConv && raw->shape.size() == 3) m.gguf_shape = {raw->shape[2], raw->shape[0]};
        else for (size_t i = raw->shape.size(); i-- > 0;) m.gguf_shape.push_back(raw->shape[i]);
    } else m.gguf_shape = std::move(fallback_shape);
    out[gguf_name] = std::move(m);
}

void map_projection(const SafetensorsDir& dir, std::map<std::string, MappedTensor>& out,
                    const std::string& gguf_base, const std::string& hf_base, StTransform tr,
                    uint64_t fallback_rows, uint64_t fallback_cols) {
    std::string w_key = hf_base + ".weight";
    if (!dir.find_raw(w_key) && dir.find_raw(hf_base + ".weight_packed")) w_key = hf_base + ".weight_packed";
    const ShardTensor* rw = dir.find_raw(w_key); if (!rw) return;
    const std::string sc_key = hf_base + ".weight_scale", sc_inv_key = hf_base + ".weight_scale_inv";
    const std::string sc2_key = hf_base + ".weight_scale_2", gs_key = hf_base + ".weight_global_scale";
    const ShardTensor *rsc = dir.find_raw(sc_key), *rsc_inv = dir.find_raw(sc_inv_key), *rsc2 = dir.find_raw(sc2_key), *rgs = dir.find_raw(gs_key);
    MappedTensor m{gguf_base + ".weight", w_key, "", "", false, kGgmlBf16, {}, tr, false, false, false};
    uint64_t rows = rw->shape.size() == 2 ? rw->shape[0] : fallback_rows, cols = rw->shape.size() == 2 ? rw->shape[1] : fallback_cols;
    const bool is_nvfp4 = (rw->dtype == StDtype::U8) || (dir.metadata_only() && rsc && (rsc2 || rgs));
    const bool is_fp8 = (rw->dtype == StDtype::F8_E4M3) || (dir.metadata_only() && !is_nvfp4 && (rsc || rsc_inv));
    if (is_nvfp4) {
        if (rw->shape.size() == 2) cols = (rw->shape[1] <= std::numeric_limits<uint64_t>::max() / 2ull) ? (rw->shape[1] * 2ull) : 0ull;
        const bool fits_planes = rows > 0 && cols > 0 && (rows % 128ull) == 0 && (cols % 256ull) == 0;
        m.ggml_type = fits_planes ? kGgmlNvfp4Planes : kGgmlNvfp4Split;
        m.hf_scale = sc_key; m.hf_scale_2 = rsc2 ? sc2_key : gs_key;
        m.scale_2_reciprocal = (!rsc2 && rgs != nullptr); m.gguf_shape = {cols, rows};
        out[m.gguf_name] = m;
        out[gguf_base + ".scale"] = {gguf_base + ".scale", m.hf_scale_2, "", "", m.scale_2_reciprocal, kGgmlF32, {1}, StTransform::Identity, true, false, false};
        return;
    }
    if (is_fp8) {
        const ShardTensor* s = rsc ? rsc : rsc_inv;
        const uint64_t s_numel = s ? shape_numel(s->shape) : 1ull;
        const bool is_scalar = !s || (s_numel == 1ull);
        const bool is_per_row = s && rows > 0 && ((s->shape.size() == 1 && s->shape[0] == rows) || (s->shape.size() == 2 && s->shape[0] == rows && s->shape[1] == 1));
        m.hf_scale = rsc ? sc_key : (rsc_inv ? sc_inv_key : ""); m.gguf_shape = {cols, rows};
        if ((is_scalar && gguf_base != "token_embd") || (gguf_base == "output" && is_per_row)) {
            m.ggml_type = kGgmlF8; out[m.gguf_name] = m;
            if (s) out[gguf_base + ".scale"] = {gguf_base + ".scale", m.hf_scale, "", "", false, kGgmlF32, {is_scalar ? 1ull : rows}, StTransform::Identity, true, false, false};
        } else { m.ggml_type = kGgmlBf16; m.unpack_fp8_to_bf16 = true; out[m.gguf_name] = std::move(m); }
        return;
    }
    m.gguf_shape = {cols, rows}; out[m.gguf_name] = std::move(m);
}

void map_bf16_matrix(const SafetensorsDir& dir, std::map<std::string, MappedTensor>& out,
                     const std::string& gguf_name, const std::string& hf_base, StTransform tr,
                     uint64_t fallback_rows, uint64_t fallback_cols) {
    std::string w_key = hf_base + ".weight";
    if (!dir.find_raw(w_key) && dir.find_raw(hf_base + ".weight_packed")) w_key = hf_base + ".weight_packed";
    const ShardTensor* rw = dir.find_raw(w_key); if (!rw) return;
    const std::string sc_key = hf_base + ".weight_scale", sc_inv_key = hf_base + ".weight_scale_inv";
    const std::string sc2_key = hf_base + ".weight_scale_2", gs_key = hf_base + ".weight_global_scale";
    const ShardTensor *rsc = dir.find_raw(sc_key), *rsc_inv = dir.find_raw(sc_inv_key), *rsc2 = dir.find_raw(sc2_key), *rgs = dir.find_raw(gs_key);
    uint64_t rows = rw->shape.size() == 2 ? rw->shape[0] : fallback_rows, cols = rw->shape.size() == 2 ? rw->shape[1] : fallback_cols;
    const bool is_nvfp4 = (rw->dtype == StDtype::U8) || (dir.metadata_only() && rsc && (rsc2 || rgs));
    const bool is_fp8 = (rw->dtype == StDtype::F8_E4M3) || (dir.metadata_only() && !is_nvfp4 && (rsc || rsc_inv));
    if (is_nvfp4) {
        if (rw->shape.size() == 2) cols = (rw->shape[1] <= std::numeric_limits<uint64_t>::max() / 2ull) ? (rw->shape[1] * 2ull) : 0ull;
        out[gguf_name] = {gguf_name, w_key, sc_key, rsc2 ? sc2_key : gs_key, (!rsc2 && rgs != nullptr),
                          kGgmlBf16, {cols, rows}, tr, false, false, true};
        return;
    }
    if (is_fp8) {
        out[gguf_name] = {gguf_name, w_key, rsc ? sc_key : (rsc_inv ? sc_inv_key : ""), "", false,
                          kGgmlBf16, {cols, rows}, tr, false, true, false};
        return;
    }
    map_norm_or_vec(dir, out, gguf_name, w_key, kGgmlBf16, tr, {fallback_cols, fallback_rows});
}

class Qwen35LayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "qwen35"; }
    Match match_config(const Json& config_json, const SafetensorsDir&, std::string&) const override {
        return resolve_arch(config_json).empty() ? Match::No : Match::Yes;
    }

    bool populate_dir(const SafetensorsDir& dir, const Json& config_json, DirSummary& out, std::string&) const override {
        const ParsedConfig c = parse_cfg(config_json);
        out.arch = c.arch; out.n_layers = c.n_layers; out.n_embd = c.n_embd; out.n_vocab = c.n_vocab;
        out.n_experts = c.n_experts; out.n_experts_used = c.n_experts_used; out.moe_ff = c.moe_ff;
        out.gdn_k_heads = c.gdn_k_heads; out.gdn_v_heads = c.gdn_v_heads; out.gdn_head_dim = c.gdn_head_dim; out.gdn_conv = c.gdn_conv;
        out.layer_prefix = dir.find_raw("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
        out.has_mtp = dir.find_raw("mtp.fc.weight") != nullptr;
        auto& mt = out.mapped_tensors; mt.clear();
        const uint64_t H = (uint64_t) c.n_embd, AQ = (uint64_t) c.n_head * c.head_dim, KV = (uint64_t) c.n_kv * c.head_dim;
        const uint64_t VD = (uint64_t) c.gdn_v_heads * c.gdn_head_dim, C = 2ull * c.gdn_k_heads * c.gdn_head_dim + VD;
        const uint64_t FF = (uint64_t) (c.n_experts > 0 ? c.shared_ff : c.dense_ff);
        map_projection(dir, mt, "token_embd", out.layer_prefix + "embed_tokens", StTransform::Identity, (uint64_t) c.n_vocab, H);
        const std::string out_src = (dir.find_raw("lm_head.weight") || dir.find_raw("lm_head.weight_packed")) ? "lm_head" : (out.layer_prefix + "embed_tokens");
        map_projection(dir, mt, "output", out_src, StTransform::Identity, (uint64_t) c.n_vocab, H);
        map_norm_or_vec(dir, mt, "output_norm.weight", out.layer_prefix + "norm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
        auto map_block = [&](const std::string& gp, const std::string& hp, bool is_gdn) {
            map_norm_or_vec(dir, mt, gp + "attn_norm.weight", hp + "input_layernorm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
            map_norm_or_vec(dir, mt, gp + "post_attention_norm.weight", hp + "post_attention_layernorm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
            if (is_gdn) {
                map_projection(dir, mt, gp + "attn_qkv", hp + "linear_attn.in_proj_qkv", StTransform::GdnVRows, C, H);
                map_projection(dir, mt, gp + "attn_gate", hp + "linear_attn.in_proj_z", StTransform::GdnZRows, VD, H);
                map_projection(dir, mt, gp + "ssm_out", hp + "linear_attn.out_proj", StTransform::GdnVCols, H, VD);
                map_bf16_matrix(dir, mt, gp + "ssm_alpha.weight", hp + "linear_attn.in_proj_a", StTransform::GdnHeads, (uint64_t) c.gdn_v_heads, H);
                map_bf16_matrix(dir, mt, gp + "ssm_beta.weight", hp + "linear_attn.in_proj_b", StTransform::GdnHeads, (uint64_t) c.gdn_v_heads, H);
                map_norm_or_vec(dir, mt, gp + "ssm_a", hp + "linear_attn.A_log", kGgmlF32, StTransform::NegExpALog, {(uint64_t) c.gdn_v_heads});
                map_norm_or_vec(dir, mt, gp + "ssm_dt.bias", hp + "linear_attn.dt_bias", kGgmlF32, StTransform::GdnHeads, {(uint64_t) c.gdn_v_heads});
                map_norm_or_vec(dir, mt, gp + "ssm_conv1d.weight", hp + "linear_attn.conv1d.weight", kGgmlF32, StTransform::GdnConv, {(uint64_t) c.gdn_conv, C});
                map_norm_or_vec(dir, mt, gp + "ssm_norm.weight", hp + "linear_attn.norm.weight", kGgmlF32, StTransform::Identity, {(uint64_t) c.gdn_head_dim});
            } else {
                map_norm_or_vec(dir, mt, gp + "attn_q_norm.weight", hp + "self_attn.q_norm.weight", kGgmlF32, StTransform::NormOnePlus, {(uint64_t) c.head_dim});
                map_norm_or_vec(dir, mt, gp + "attn_k_norm.weight", hp + "self_attn.k_norm.weight", kGgmlF32, StTransform::NormOnePlus, {(uint64_t) c.head_dim});
                map_projection(dir, mt, gp + "attn_q", hp + "self_attn.q_proj", StTransform::Identity, 2 * AQ, H);
                map_projection(dir, mt, gp + "attn_k", hp + "self_attn.k_proj", StTransform::Identity, KV, H);
                map_projection(dir, mt, gp + "attn_v", hp + "self_attn.v_proj", StTransform::Identity, KV, H);
                map_projection(dir, mt, gp + "attn_output", hp + "self_attn.o_proj", StTransform::Identity, H, AQ);
            }
            if (c.n_experts > 0) {
                map_norm_or_vec(dir, mt, gp + "ffn_gate_inp.weight", hp + "mlp.gate.weight", kGgmlBf16, StTransform::Identity, {H, (uint64_t) c.n_experts});
                map_norm_or_vec(dir, mt, gp + "ffn_gate_inp_shexp.weight", hp + "mlp.shared_expert_gate.weight", kGgmlBf16, StTransform::Identity, {H, 1});
                map_projection(dir, mt, gp + "ffn_gate_shexp", hp + "mlp.shared_expert.gate_proj", StTransform::Identity, FF, H);
                map_projection(dir, mt, gp + "ffn_up_shexp", hp + "mlp.shared_expert.up_proj", StTransform::Identity, FF, H);
                map_projection(dir, mt, gp + "ffn_down_shexp", hp + "mlp.shared_expert.down_proj", StTransform::Identity, H, FF);
            } else {
                map_projection(dir, mt, gp + "ffn_gate", hp + "mlp.gate_proj", StTransform::Identity, FF, H);
                map_projection(dir, mt, gp + "ffn_up", hp + "mlp.up_proj", StTransform::Identity, FF, H);
                map_projection(dir, mt, gp + "ffn_down", hp + "mlp.down_proj", StTransform::Identity, H, FF);
            }
        };
        for (int l = 0; l < c.n_layers; ++l) {
            const bool is_gdn = ((size_t) l < c.layer_types.size()) ? (c.layer_types[(size_t) l] == "linear_attention")
                                                                     : (c.gdn_v_heads > 0 && ((l + 1) % c.full_attn_interval != 0));
            map_block("blk." + std::to_string(l) + ".", out.layer_prefix + "layers." + std::to_string(l) + ".", is_gdn);
        }
        if (out.has_mtp) {
            map_projection(dir, mt, "mtp.fc", "mtp.fc", StTransform::Identity, H, 2 * H);
            map_norm_or_vec(dir, mt, "mtp.norm.weight", "mtp.norm.weight", kGgmlF32, StTransform::NormOnePlus, {H});
            map_norm_or_vec(dir, mt, "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding.weight", kGgmlF32, StTransform::NormOnePlus, {H});
            map_norm_or_vec(dir, mt, "mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", kGgmlF32, StTransform::NormOnePlus, {H});
            map_block("mtp.", "mtp.layers.0.", false);
        }
        return true;
    }

    bool build_virtual_gguf(const SafetensorsDir& dir, const Json& config_json, VirtualGguf& view, std::string&) const override {
        const ParsedConfig c = parse_cfg(config_json);
        view.no_mmap = true;
        const std::string a = c.arch + "."; auto& M = view.meta;
        M["general.architecture"] = mv_str(c.arch); M[a + "block_count"] = mv_u32((uint32_t) c.n_layers);
        M[a + "embedding_length"] = mv_u32((uint32_t) c.n_embd); M[a + "context_length"] = mv_u32((uint32_t) c.context_length);
        M[a + "attention.head_count"] = mv_u32((uint32_t) c.n_head); M[a + "attention.head_count_kv"] = mv_u32((uint32_t) c.n_kv);
        M[a + "attention.key_length"] = mv_u32((uint32_t) c.head_dim); M[a + "attention.value_length"] = mv_u32((uint32_t) c.head_dim);
        M[a + "attention.layer_norm_rms_epsilon"] = mv_f32(c.rms_eps); M[a + "rope.freq_base"] = mv_f32(c.rope_theta);
        M[a + "rope.dimension_count"] = mv_u32((uint32_t) std::lround((double) c.head_dim * c.partial_rotary));
        M[a + "full_attention_interval"] = mv_u32((uint32_t) c.full_attn_interval);
        MetaValue secs; secs.type = MetaType::ARRAY; secs.elem = MetaType::U32; secs.count = 3;
        for (int i = 0; i < 3; ++i) secs.items.push_back(mv_u32((uint32_t) c.mrope_section[i]));
        M[a + "rope.dimension_sections"] = std::move(secs);
        MetaValue toks; toks.type = MetaType::ARRAY; toks.elem = MetaType::STRING; toks.count = (uint64_t) c.n_vocab;
        M["tokenizer.ggml.tokens"] = std::move(toks);
        if ((int) c.layer_types.size() == c.n_layers) {
            MetaValue rec; rec.type = MetaType::ARRAY; rec.elem = MetaType::U32; rec.count = (uint64_t) c.n_layers;
            for (const std::string& lt : c.layer_types) rec.items.push_back(mv_u32(lt == "linear_attention" ? 1u : 0u));
            M[a + "attention.recurrent_layers"] = std::move(rec);
        }
        if (c.gdn_v_heads > 0) {
            M[a + "ssm.conv_kernel"] = mv_u32((uint32_t) c.gdn_conv); M[a + "ssm.state_size"] = mv_u32((uint32_t) c.gdn_head_dim);
            M[a + "ssm.group_count"] = mv_u32((uint32_t) c.gdn_k_heads); M[a + "ssm.time_step_rank"] = mv_u32((uint32_t) c.gdn_v_heads);
            M[a + "ssm.inner_size"] = mv_u32((uint32_t) (c.gdn_v_heads * c.gdn_head_dim));
        }
        if (c.n_experts > 0) {
            M[a + "expert_count"] = mv_u32((uint32_t) c.n_experts); M[a + "expert_used_count"] = mv_u32((uint32_t) c.n_experts_used);
            M[a + "expert_feed_forward_length"] = mv_u32((uint32_t) c.moe_ff); M[a + "expert_shared_feed_forward_length"] = mv_u32((uint32_t) c.shared_ff);
        } else M[a + "feed_forward_length"] = mv_u32((uint32_t) c.dense_ff);
        for (const auto& [name, mt] : dir.mapped_tensors()) view.tensors.push_back(TensorInfo{name, mt.gguf_shape, mt.ggml_type, 0});
        return true;
    }

    bool build_pack_meta(const SafetensorsDir& dir, const Json& config_json,
                         Json& out_meta, std::vector<ModelFile::Section>&, std::string& err) const override {
        VirtualGguf view; if (!build_virtual_gguf(dir, config_json, view, err)) return false;
        out_meta = Json{}; out_meta.type = Json::Type::Object; out_meta.members["arch"] = j_str(dir.arch());
        Json kv; kv.type = Json::Type::Object;
        for (const auto& [k, v] : view.meta) {
            if (v.type == MetaType::STRING) kv.members[k] = j_str(v.s);
            else if (v.type == MetaType::F32 || v.type == MetaType::F64) kv.members[k] = j_flt(v.f);
            else if (v.type == MetaType::ARRAY) {
                Json arr; arr.type = Json::Type::Array; arr.count = v.count;
                for (const auto& it : v.items) arr.items.push_back(it.type == MetaType::STRING ? j_str(it.s) : j_int(it.u));
                kv.members[k] = std::move(arr);
            } else kv.members[k] = j_int(v.u);
        }
        out_meta.members["gguf_kv"] = std::move(kv);
        Json tensors; tensors.type = Json::Type::Object;
        for (const auto& [name, mt] : dir.mapped_tensors()) {
            Json tj; tj.type = Json::Type::Object; tj.members["type_id"] = j_int(mt.ggml_type); tj.members["offset"] = j_int(0);
            Json sh; sh.type = Json::Type::Array; for (uint64_t d : mt.gguf_shape) sh.items.push_back(j_int(d)); sh.count = sh.items.size();
            tj.members["shape"] = std::move(sh); tensors.members[name] = std::move(tj);
        }
        out_meta.members["tensors"] = std::move(tensors);
        return true;
    }

    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override {
        TokenizerLayoutOptions o; o.pre = "qwen35"; o.allow_ignore_merges = false; o.angle_pipe_specials = true; o.compat_subdir_fallback = true;
        return o;
    }

    bool read_tensor_bytes(const SafetensorsDir& dir, const std::string& canonical_name,
                           std::vector<uint8_t>& out, std::string& err) const override {
        const MappedTensor* mt = dir.find_mapped(canonical_name);
        if (!mt) { err = "safetensors: unmapped tensor '" + canonical_name + "'"; return false; }
        return dir.read_mapped_tensor(*mt, out, err);
    }
};
}  // namespace

void register_safetensors_provider() { basalt::core::register_safetensors_provider(std::make_unique<Qwen35LayoutProvider>()); }

}  // namespace basalt::models::qwen35
