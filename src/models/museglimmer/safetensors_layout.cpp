// src/models/museglimmer/safetensors_layout.cpp - pure-host HF .safetensors layout provider for museglimmer.
#include "models/museglimmer/safetensors_layout.hpp"

#include "basalt/core/safetensors_provider.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

using namespace basalt::core;
namespace nvfp4p = basalt::kernels::nvfp4p;

constexpr uint32_t kTypeF32 = 0, kTypeBf16 = 30, kTypeNvfp4Planes = 45;
constexpr const char* kMuseGlimmerSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

int64_t pad128(int64_t n) { return (n + 127) / 128 * 128; }
int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
double jd(const Json& o, const char* k, double d = 0.0) { const Json* v = o.get(k); return v && v->is_number() ? v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
bool jb(const Json& o, const char* k, bool d) { const Json* v = o.get(k); return v && v->type == Json::Type::Bool ? v->b : d; }
MetaValue mv_u32(uint32_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; }
MetaValue mv_f32(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_str(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
MetaValue mv_bool(bool b) { MetaValue m; m.type = MetaType::BOOL; m.u = b ? 1u : 0u; return m; }
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
Json j_flt(double f) { Json j; j.type = Json::Type::Float; j.f = f; return j; }
Json j_str(std::string s) { Json j; j.type = Json::Type::String; j.s = std::move(s); return j; }
Json j_bool(bool b) { Json j; j.type = Json::Type::Bool; j.b = b; return j; }

const Json& text_cfg_of(const Json& root) { const Json* tc = root.get("text_config"); return (tc && tc->is_object()) ? *tc : root; }
bool is_mg_type(const Json& root) { return js(root, "model_type") == "muse_glimmer" || js(text_cfg_of(root), "model_type") == "muse_glimmer_text"; }

struct ParsedGeo {
    int n_layers = 0, h = 0, ff = 0, n_vocab = 0, n_head = 0, n_kv = 0, hd = 0, window = 0, context = 0;
    int image_token_id = 0, video_token_id = 0;
    float eps = 0.0f, post_eps = 0.0f, q_scale = 0.0f, rope_theta = 0.0f, out_mult = 0.0f, softcap = 0.0f;
    std::vector<bool> swa;
};

bool parse_geo(const Json& root, ParsedGeo& g, std::string& err) {
    const Json& tc = text_cfg_of(root);
    if (jb(tc, "attention_bias", false) || js(tc, "hidden_activation", "silu") != "silu" || jb(tc, "tie_word_embeddings", false)) {
        err = "museglimmer: requires attention_bias=false, hidden_activation=silu, tie_word_embeddings=false"; return false;
    }
    const Json* rp = tc.get("rope_parameters");
    if (rp && rp->is_object() && js(*rp, "rope_type", "default") != "default") { err = "museglimmer: requires default rope_type"; return false; }
    g.n_layers = ji(tc, "num_hidden_layers"); g.h = ji(tc, "hidden_size"); g.ff = ji(tc, "intermediate_size");
    g.n_vocab = ji(tc, "vocab_size"); g.n_head = ji(tc, "num_attention_heads"); g.n_kv = ji(tc, "num_key_value_heads");
    g.hd = ji(tc, "head_dim"); g.window = ji(tc, "sliding_window"); g.context = ji(tc, "max_position_embeddings", 8192);
    g.eps = (float) jd(tc, "rms_norm_eps"); g.post_eps = (float) jd(tc, "post_norm_eps"); g.q_scale = (float) jd(tc, "qk_scale_factor");
    g.rope_theta = (float) (rp && rp->is_object() ? jd(*rp, "rope_theta", jd(tc, "rope_theta")) : jd(tc, "rope_theta"));
    g.out_mult = (float) jd(tc, "output_multiplier"); g.softcap = (float) jd(tc, "final_logit_softcapping");
    g.image_token_id = ji(root, "image_token_id", ji(tc, "image_token_id", 0));
    g.video_token_id = ji(root, "video_token_id", ji(tc, "video_token_id", 0));
    if (g.n_layers <= 0 || g.n_vocab <= 0 || g.h <= 0 || g.h % 256 != 0 || g.ff <= 0 || g.ff % 256 != 0 ||
        g.hd != 128 || g.n_head <= 0 || (g.n_head * g.hd) % 256 != 0 || g.n_kv <= 0 || g.n_head % g.n_kv != 0 ||
        g.window <= 0 || g.eps <= 0.0f || g.post_eps <= 0.0f || g.q_scale <= 0.0f || g.out_mult <= 0.0f || g.softcap <= 0.0f || g.rope_theta <= 0.0f) {
        err = "museglimmer: invalid or incomplete text_config geometry"; return false;
    }
    const Json *lt = tc.get("layer_types"), *lrt = tc.get("layer_rope_theta");
    if (!lt || !lt->is_array() || (int) lt->items.size() != g.n_layers || !lrt || !lrt->is_array() || (int) lrt->items.size() != g.n_layers) {
        err = "museglimmer: layer_types / layer_rope_theta must cover all layers"; return false;
    }
    g.swa.resize((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string& k = lt->items[(size_t) l].s; const float th = (float) lrt->items[(size_t) l].num();
        if (k == "sliding_attention" && th == g.rope_theta) g.swa[(size_t) l] = true;
        else if (k == "full_attention" && th == 0.0f) g.swa[(size_t) l] = false;
        else { err = "museglimmer: unsupported layer_types / layer_rope_theta at layer " + std::to_string(l); return false; }
    }
    return true;
}

std::string detect_prefix(const SafetensorsDir& dir) {
    return (dir.find_raw("model.language_model.embed_tokens.weight") || dir.find_raw("model.language_model.layers.0.self_attn.q_proj.weight"))
               ? "model.language_model." : "model.";
}

bool check_option_c(const Json& root, const SafetensorsDir& dir, std::string& err) {
    const Json* q = root.get("quantization_config");
    if (!q || !q->is_object()) q = text_cfg_of(root).get("quantization_config");
    if (!q || !q->is_object() || js(*q, "quant_method") != "modelopt" || js(*q, "quant_algo") != "MIXED_PRECISION") {
        err = "museglimmer: direct HF loading requires a ModelOpt NVFP4 checkpoint (convert raw BF16 checkpoints offline with tools/convert/convert.py)";
        return false;
    }
    const std::string p = detect_prefix(dir), l0 = p + "layers.0.";
    for (const std::string& base : {p + "embed_tokens", std::string("lm_head"),
                                    l0 + "self_attn.q_proj", l0 + "self_attn.gate_proj", l0 + "self_attn.k_proj",
                                    l0 + "self_attn.v_proj", l0 + "self_attn.o_proj",
                                    l0 + "mlp.gate_proj", l0 + "mlp.up_proj", l0 + "mlp.down_proj"}) {
        const ShardTensor *rw = dir.find_raw(base + ".weight"), *rs = dir.find_raw(base + ".weight_scale"), *rs2 = dir.find_raw(base + ".weight_scale_2");
        if (!rw || !rs || !rs2 || (!dir.metadata_only() && (rw->dtype != StDtype::U8 || rs->dtype != StDtype::F8_E4M3 || rs2->dtype != StDtype::F32))) {
            err = "museglimmer: '" + base + "' is not ModelOpt NVFP4 (convert raw BF16 checkpoints offline with tools/convert/convert.py)";
            return false;
        }
    }
    return true;
}

class MuseGlimmerLayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "museglimmer"; }
    Match match_config(const Json& cfg, const SafetensorsDir& dir, std::string& err) const override {
        if (!is_mg_type(cfg)) return Match::No;
        ParsedGeo g;
        return (parse_geo(cfg, g, err) && check_option_c(cfg, dir, err)) ? Match::Yes : Match::Reject;
    }
    bool populate_dir(const SafetensorsDir& dir, const Json& cfg, DirSummary& out, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        out.arch = "museglimmer"; out.n_layers = g.n_layers; out.n_embd = g.h; out.n_vocab = g.n_vocab; out.layer_prefix = detect_prefix(dir);
        return true;
    }
    bool build_virtual_gguf(const SafetensorsDir&, const Json& cfg, VirtualGguf& view, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        view.no_mmap = true; auto& M = view.meta; const std::string A = "museglimmer.";
        M["general.architecture"] = mv_str("museglimmer");
        M[A + "block_count"] = mv_u32((uint32_t) g.n_layers); M[A + "context_length"] = mv_u32((uint32_t) g.context);
        M[A + "embedding_length"] = mv_u32((uint32_t) g.h); M[A + "feed_forward_length"] = mv_u32((uint32_t) g.ff);
        M[A + "vocab_size"] = mv_u32((uint32_t) g.n_vocab);
        M[A + "attention.head_count"] = mv_u32((uint32_t) g.n_head); M[A + "attention.head_count_kv"] = mv_u32((uint32_t) g.n_kv);
        M[A + "attention.key_length"] = mv_u32((uint32_t) g.hd); M[A + "attention.value_length"] = mv_u32((uint32_t) g.hd);
        M[A + "attention.sliding_window"] = mv_u32((uint32_t) g.window);
        MetaValue swa; swa.type = MetaType::ARRAY; swa.elem = MetaType::BOOL; swa.count = (uint64_t) g.n_layers;
        for (bool b : g.swa) swa.items.push_back(mv_bool(b));
        M[A + "attention.sliding_window_pattern"] = std::move(swa);
        M[A + "attention.layer_norm_rms_epsilon"] = mv_f32(g.eps); M[A + "attention.post_norm_epsilon"] = mv_f32(g.post_eps);
        M[A + "attention.q_scale"] = mv_f32(g.q_scale); M[A + "rope.freq_base"] = mv_f32(g.rope_theta);
        M[A + "rope.dimension_count"] = mv_u32((uint32_t) g.hd); M[A + "output_multiplier"] = mv_f32(g.out_mult);
        M[A + "final_logit_softcapping"] = mv_f32(g.softcap); M[A + "image_token_id"] = mv_u32((uint32_t) g.image_token_id);
        M[A + "video_token_id"] = mv_u32((uint32_t) g.video_token_id);
        MetaValue toks; toks.type = MetaType::ARRAY; toks.elem = MetaType::STRING; toks.count = (uint64_t) g.n_vocab;
        M["tokenizer.ggml.tokens"] = std::move(toks);

        const uint64_t E = (uint64_t) g.h, Vr = (uint64_t) pad128(g.n_vocab), FF = (uint64_t) g.ff;
        const uint64_t qd = (uint64_t) g.n_head * (uint64_t) g.hd, kd = (uint64_t) g.n_kv * (uint64_t) g.hd;
        auto add = [&](std::string n, uint32_t tid, std::vector<uint64_t> sh) { view.tensors.push_back({std::move(n), std::move(sh), tid, 0}); };
        auto add_fp4 = [&](const std::string& n, uint64_t K, uint64_t R) { add(n + ".weight", kTypeNvfp4Planes, {K, R}); add(n + ".scale", kTypeF32, {1}); };
        add_fp4("token_embd", E, Vr); add_fp4("output", E, Vr); add("output_norm.weight", kTypeBf16, {E});
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + ".";
            add(b + "attn_norm.weight", kTypeBf16, {E});
            add_fp4(b + "attn_qgkv", E, 2 * qd + 2 * kd); add_fp4(b + "attn_output", qd, E);
            add(b + "post_attention_norm.weight", kTypeBf16, {E}); add(b + "ffn_norm.weight", kTypeBf16, {E});
            add_fp4(b + "ffn_gate", E, FF); add(b + "ffn_gate.input_scale", kTypeF32, {1});
            add_fp4(b + "ffn_up", E, FF); add(b + "ffn_up.input_scale", kTypeF32, {1});
            add_fp4(b + "ffn_down", FF, E); add(b + "ffn_down.input_scale", kTypeF32, {1});
            add(b + "post_ffw_norm.weight", kTypeBf16, {E});
        }
        return true;
    }
    bool build_pack_meta(const SafetensorsDir& dir, const Json& cfg, Json& out_meta,
                         std::vector<ModelFile::Section>&, std::string& err) const override {
        VirtualGguf view; if (!build_virtual_gguf(dir, cfg, view, err)) return false;
        out_meta = Json{}; out_meta.type = Json::Type::Object; out_meta.members["arch"] = j_str("museglimmer");
        Json kv; kv.type = Json::Type::Object;
        for (const auto& [k, v] : view.meta) {
            if (v.type == MetaType::STRING) kv.members[k] = j_str(v.s);
            else if (v.type == MetaType::F32 || v.type == MetaType::F64) kv.members[k] = j_flt(v.f);
            else if (v.type == MetaType::BOOL) kv.members[k] = j_bool(v.u != 0);
            else if (v.type == MetaType::ARRAY) {
                Json arr; arr.type = Json::Type::Array; arr.count = v.count;
                for (const auto& it : v.items)
                    arr.items.push_back(it.type == MetaType::STRING ? j_str(it.s) : it.type == MetaType::BOOL ? j_bool(it.u != 0) : j_int(it.u));
                kv.members[k] = std::move(arr);
            } else kv.members[k] = j_int(v.u);
        }
        out_meta.members["gguf_kv"] = std::move(kv);
        Json tensors; tensors.type = Json::Type::Object;
        for (const TensorInfo& ti : view.tensors) {
            Json tj; tj.type = Json::Type::Object; tj.members["type_id"] = j_int(ti.type); tj.members["offset"] = j_int(0);
            const uint64_t nb = (ti.type == kTypeNvfp4Planes && ti.shape.size() == 2) ? (uint64_t) nvfp4p::bytes((int64_t) ti.shape[1], (int64_t) ti.shape[0])
                              : (ti.type == kTypeBf16 && !ti.shape.empty()) ? ti.shape[0] * 2ull : 4ull;
            tj.members["bytes"] = j_int(nb);
            Json sh; sh.type = Json::Type::Array; for (uint64_t d : ti.shape) sh.items.push_back(j_int(d)); sh.count = sh.items.size();
            tj.members["shape"] = std::move(sh); tensors.members[ti.name] = std::move(tj);
        }
        out_meta.members["tensors"] = std::move(tensors);
        return true;
    }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override {
        TokenizerLayoutOptions o; o.pre = "museglimmer"; o.expected_split_regex = kMuseGlimmerSplit;
        o.allow_ignore_merges = true; o.angle_pipe_specials = true; o.compat_subdir_fallback = false;
        return o;
    }
};
}  // namespace

void register_safetensors_provider() { core::register_safetensors_provider(std::make_unique<MuseGlimmerLayoutProvider>()); }

std::string hf_norm_name(const SafetensorsDir& dir, const std::string& gguf_name) {
    const std::string& p = dir.layer_prefix();
    if (gguf_name == "output_norm.weight") return p + "norm.weight";
    if (gguf_name.rfind("blk.", 0) != 0) return {};
    const size_t dot = gguf_name.find('.', 4);
    if (dot == std::string::npos) return {};
    const std::string lp = p + "layers." + gguf_name.substr(4, dot - 4) + ".", tail = gguf_name.substr(dot + 1);
    if (tail == "attn_norm.weight") return lp + "input_layernorm.weight";
    if (tail == "post_attention_norm.weight") return lp + "post_attention_layernorm.weight";
    if (tail == "ffn_norm.weight") return lp + "pre_feedforward_layernorm.weight";
    if (tail == "post_ffw_norm.weight") return lp + "post_feedforward_layernorm.weight";
    return {};
}

bool read_st_norm_bf16(const SafetensorsDir& dir, const std::string& gguf_name, int64_t n_embd,
                       std::vector<uint16_t>& out, std::string& err) {
    const std::string hf = hf_norm_name(dir, gguf_name);
    const ShardTensor* st = hf.empty() ? nullptr : dir.find_raw(hf);
    if (!st || st->dtype != StDtype::BF16 || st->nbytes != (uint64_t) n_embd * 2ull) {
        err = "museglimmer: norm '" + gguf_name + "' missing or not BF16 [" + std::to_string(n_embd) + "]"; return false;
    }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(hf, raw, err)) return false;
    out.resize((size_t) n_embd); std::memcpy(out.data(), raw.data(), raw.size());
    return true;
}

bool read_st_norm_f32(const SafetensorsDir& dir, const std::string& gguf_name, int64_t n_embd,
                      bool centered, std::vector<float>& out, std::string& err) {
    std::vector<uint16_t> raw; if (!read_st_norm_bf16(dir, gguf_name, n_embd, raw, err)) return false;
    out.resize((size_t) n_embd);
    for (int64_t i = 0; i < n_embd; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16; float w = 0.0f; std::memcpy(&w, &u, 4);
        out[(size_t) i] = centered ? 1.0f + w : w;
    }
    return true;
}

bool tile_nvfp4_scales(const uint8_t* raw_scales, int64_t rows, int64_t K, uint8_t* tiled_out, std::string& err) {
    if (!nvfp4p::fits(rows, K)) { err = "museglimmer: NVFP4 scale shape does not fit 128x64 tiles"; return false; }
    const int64_t groups = K / 16; const size_t total = (size_t) rows * (size_t) groups;
    for (size_t i = 0; i < total; ++i) {
        const uint8_t u = raw_scales[i];
        if ((u & 0x80u) != 0 || u == 0x7Fu) { err = "museglimmer: invalid UE4M3 scale byte (sign bit set or NaN)"; return false; }
    }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* src = raw_scales + (size_t) r * (size_t) groups;
        for (int64_t g = 0; g < groups; ++g) tiled_out[nvfp4p::scale_index(r, g, K)] = src[(size_t) g];
    }
    return true;
}

bool build_nvfp4_tiled_scales(const SafetensorsDir& dir, const std::vector<std::string>& hf_bases,
                              const std::vector<int64_t>& part_rows, int64_t K, int64_t padded_rows,
                              uint8_t* out_tiled, float& out_s2, std::string& err) {
    if (hf_bases.empty() || hf_bases.size() != part_rows.size() || !nvfp4p::fits(padded_rows, K)) {
        err = "museglimmer: invalid NVFP4 matrix specification"; return false;
    }
    int64_t total_rows = 0; for (int64_t r : part_rows) total_rows += r;
    if (total_rows > padded_rows) { err = "museglimmer: NVFP4 logical rows exceed padded_rows"; return false; }
    const int64_t groups = K / 16; float s2_ref = 0.0f;
    std::vector<uint8_t> raw_scales((size_t) padded_rows * (size_t) groups, 0u);
    int64_t row_off = 0;
    for (size_t i = 0; i < hf_bases.size(); ++i) {
        const std::string& base = hf_bases[i]; const int64_t r = part_rows[i];
        const ShardTensor* rs = dir.find_raw(base + ".weight_scale");
        if (!rs || rs->dtype != StDtype::F8_E4M3 || rs->shape.size() != 2 ||
            (int64_t) rs->shape[0] != r || (int64_t) rs->shape[1] != groups || rs->nbytes != (uint64_t) r * (uint64_t) groups) {
            err = "museglimmer: '" + base + ".weight_scale' missing or wrong F8_E4M3 shape"; return false;
        }
        float s2 = 0.0f;
        if (!dir.read_raw_scalar_f32(base + ".weight_scale_2", s2, err)) return false;
        if (!std::isfinite(s2) || s2 <= 0.0f) { err = "museglimmer: '" + base + ".weight_scale_2' must be finite positive"; return false; }
        if (i == 0) s2_ref = s2;
        else if (s2 != s2_ref) { err = "museglimmer: stacked projections have mismatched weight_scale_2"; return false; }
        std::vector<uint8_t> part; if (!dir.read_raw_bytes(base + ".weight_scale", part, err)) return false;
        std::memcpy(raw_scales.data() + (size_t) row_off * (size_t) groups, part.data(), part.size());
        row_off += r;
    }
    out_s2 = s2_ref;
    return tile_nvfp4_scales(raw_scales.data(), padded_rows, K, out_tiled, err);
}

bool build_nvfp4_planes_host(const SafetensorsDir& dir, const std::vector<std::string>& hf_bases,
                             const std::vector<int64_t>& part_rows, int64_t K, int64_t padded_rows,
                             std::vector<uint8_t>& out_planes, float& out_s2, std::string& err) {
    if (!nvfp4p::fits(padded_rows, K)) { err = "museglimmer: bad NVFP4_PLANES shape"; return false; }
    out_planes.assign(nvfp4p::bytes(padded_rows, K), 0u);
    uint64_t code_off = 0;
    for (size_t i = 0; i < hf_bases.size(); ++i) {
        const std::string wn = hf_bases[i] + ".weight"; const int64_t r = part_rows[i];
        const ShardTensor* rw = dir.find_raw(wn);
        if (!rw || rw->dtype != StDtype::U8 || rw->shape.size() != 2 ||
            (int64_t) rw->shape[0] != r || (int64_t) rw->shape[1] != K / 2 || rw->nbytes != (uint64_t) r * (uint64_t) (K / 2)) {
            err = "museglimmer: '" + wn + "' missing or wrong U8 shape"; return false;
        }
        std::vector<uint8_t> part; if (!dir.read_raw_bytes(wn, part, err)) return false;
        std::memcpy(out_planes.data() + code_off, part.data(), part.size()); code_off += part.size();
    }
    return build_nvfp4_tiled_scales(dir, hf_bases, part_rows, K, padded_rows, out_planes.data() + nvfp4p::scale_offset(padded_rows, K), out_s2, err);
}

bool validate_layer_mlp_scales(const SafetensorsDir& dir, const std::string& layer_hf_prefix,
                               float& gate_up_input_scale, float& down_input_scale, std::string& err) {
    float g_s2 = 0.0f, u_s2 = 0.0f, g_in = 0.0f, u_in = 0.0f, d_in = 0.0f;
    if (!dir.read_raw_scalar_f32(layer_hf_prefix + "mlp.gate_proj.weight_scale_2", g_s2, err) ||
        !dir.read_raw_scalar_f32(layer_hf_prefix + "mlp.up_proj.weight_scale_2", u_s2, err) ||
        !dir.read_raw_scalar_f32(layer_hf_prefix + "mlp.gate_proj.input_scale", g_in, err) ||
        !dir.read_raw_scalar_f32(layer_hf_prefix + "mlp.up_proj.input_scale", u_in, err) ||
        !dir.read_raw_scalar_f32(layer_hf_prefix + "mlp.down_proj.input_scale", d_in, err)) return false;
    if (g_s2 != u_s2) { err = "museglimmer: mlp gate_proj/up_proj weight_scale_2 mismatch"; return false; }
    if (g_in != u_in) { err = "museglimmer: mlp gate_proj/up_proj input_scale mismatch"; return false; }
    if (!std::isfinite(g_in) || g_in <= 0.0f || !std::isfinite(d_in) || d_in <= 0.0f) { err = "museglimmer: mlp input_scale must be finite positive"; return false; }
    gate_up_input_scale = g_in; down_input_scale = d_in;
    return true;
}

}  // namespace basalt::models::museglimmer
