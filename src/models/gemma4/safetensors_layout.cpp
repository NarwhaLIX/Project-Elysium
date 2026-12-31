// src/models/gemma4/safetensors_layout.cpp - pure-host Option-C HF .safetensors layout & transforms for gemma4.
#include "models/gemma4/safetensors_layout.hpp"
#include "basalt/core/safetensors_provider.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <string_view>
#include <thread>
#include <utility>
namespace basalt::models::gemma4 {
namespace {
using namespace basalt::core;
namespace nvfp4p = basalt::kernels::nvfp4p;
constexpr uint32_t kTypeF32 = 0, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45, kTypeMxfp8 = 46;
constexpr const char* kOptCReject = "gemma4: direct HF loading requires pre-quantized FP8 attention/MLP (and NVFP4/MXFP8 experts for MoE); convert raw BF16 checkpoints offline with tools/convert/convert.py";
int64_t pad128(int64_t n) { return (n + 127) / 128 * 128; }
int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
double jd(const Json& o, const char* k, double d = 0.0) { const Json* v = o.get(k); return v && v->is_number() ? v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
bool jb(const Json& o, const char* k, bool d) { const Json* v = o.get(k); return v && v->type == Json::Type::Bool ? v->b : d; }
bool is_int_j(const Json* j) { return j && j->type == Json::Type::Int; }
MetaValue mv_u(uint32_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; }
MetaValue mv_f(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_s(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
MetaValue mv_b(bool b) { MetaValue m; m.type = MetaType::BOOL; m.u = b ? 1u : 0u; return m; }
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
Json mv_to_json(const MetaValue& v) {
    Json j;
    if (v.type == MetaType::STRING) { j.type = Json::Type::String; j.s = v.s; }
    else if (v.type == MetaType::F32 || v.type == MetaType::F64) { j.type = Json::Type::Float; j.f = v.f; }
    else if (v.type == MetaType::BOOL) { j.type = Json::Type::Bool; j.b = v.u != 0; }
    else if (v.type == MetaType::ARRAY) { j.type = Json::Type::Array; j.count = v.count; for (const auto& it : v.items) j.items.push_back(mv_to_json(it)); }
    else { j.type = Json::Type::Int; j.u = v.u; }
    return j;
}
const Json& text_cfg_of(const Json& r) { const Json* tc = r.get("text_config"); return (tc && tc->is_object()) ? *tc : r; }
bool json_scalar_eq(const Json* a, const Json& b) {
    return a && a->type == b.type && (b.type == Json::Type::Int ? (a->neg == b.neg && a->u == b.u) : b.type == Json::Type::Float ? (a->f == b.f) : b.type == Json::Type::Bool ? (a->b == b.b) : b.type == Json::Type::String ? (a->s == b.s) : (b.type == Json::Type::Null));
}
float f64_to_bf16_value(double x) {
    uint64_t u = 0; std::memcpy(&u, &x, 8); u += ((1ull << 44) - 1ull) + ((u >> 45) & 1ull);
    return bf16_bits_to_f32((uint16_t) (((uint32_t) ((int) ((u >> 52) & 0x7FFu) - 896) << 7) | ((u >> 45) & 0x7Fu)));
}
float f16_bits_to_f32(uint16_t b) {
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    if (e == 0 && m != 0) { const float v = std::ldexp((float) m, -24); return s ? -v : v; }
    const uint32_t u = s | (e == 0 ? 0u : e == 31 ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float out = 0.0f; std::memcpy(&out, &u, 4); return out;
}
bool parse_nonneg_int(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    int v = 0; for (char c : sv) { if (c < '0' || c > '9' || v > 10000000) return false; v = v * 10 + (c - '0'); }
    out = v; return true;
}
std::string detect_prefix(const SafetensorsDir& d) { return (d.find_raw("model.language_model.embed_tokens.weight") || d.find_raw("model.language_model.layers.0.self_attn.q_proj.weight")) ? "model.language_model." : "model."; }
struct ParsedGeo {
    int n_layers = 0, h = 0, ff = 0, n_vocab = 0, n_head = 0, n_kv_swa = 0, n_kv_full = 0, hd_swa = 0, hd_full = 0, window = 0, context = 0, image_token = 0, n_expert = 0, n_used = 0, n_ff_exp = 0;
    bool k_eq_v = false, moe = false, tied = true;
    float rms_eps = 1e-6f, rope_full = 0.0f, rope_swa = 0.0f, partial_rotary = 1.0f, softcap = 0.0f, embed_scale = 0.0f;
    std::vector<bool> swa;
};

bool parse_geo(const Json& root, ParsedGeo& g, std::string& err) {
    const Json& tc = text_cfg_of(root);
    const Json *rtie = root.get("tie_word_embeddings"), *ttie = tc.get("tie_word_embeddings"), *lt = tc.get("layer_types");
    if (jb(tc, "attention_bias", false) || ji(tc, "hidden_size_per_layer_input", 0) != 0 || ji(tc, "num_kv_shared_layers", 0) != 0 ||
        jb(tc, "use_double_wide_mlp", false) || js(tc, "hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh" ||
        (rtie && ttie && rtie->type == Json::Type::Bool && ttie->type == Json::Type::Bool && rtie->b != ttie->b)) { err = "gemma4: unsupported text_config flags"; return false; }
    g.tied = ttie && ttie->type == Json::Type::Bool ? ttie->b : (rtie && rtie->type == Json::Type::Bool ? rtie->b : true);
    g.n_layers = ji(tc, "num_hidden_layers"); g.h = ji(tc, "hidden_size"); g.ff = ji(tc, "intermediate_size"); g.n_vocab = ji(tc, "vocab_size");
    g.n_head = ji(tc, "num_attention_heads"); g.n_kv_swa = ji(tc, "num_key_value_heads"); g.hd_swa = ji(tc, "head_dim"); g.k_eq_v = jb(tc, "attention_k_eq_v", false);
    g.window = ji(tc, "sliding_window"); g.context = ji(tc, "max_position_embeddings", 8192); g.rms_eps = (float) jd(tc, "rms_norm_eps", 1e-6);
    g.softcap = (float) jd(tc, "final_logit_softcapping"); g.image_token = ji(root, "image_token_id", ji(tc, "image_token_id", 0)); g.moe = jb(tc, "enable_moe_block", false);
    if (g.moe) { g.n_expert = ji(tc, "num_experts"); g.n_used = ji(tc, "top_k_experts"); g.n_ff_exp = ji(tc, "moe_intermediate_size"); }
    if (!lt || !lt->is_array() || (int) lt->items.size() != g.n_layers || g.n_layers <= 0) { err = "gemma4: invalid layer_types"; return false; }
    g.swa.assign((size_t) g.n_layers, false);
    for (int l = 0; l < g.n_layers; ++l) { if (lt->items[(size_t) l].s == "sliding_attention") g.swa[(size_t) l] = true; else if (lt->items[(size_t) l].s != "full_attention") { err = "gemma4: unsupported layer_types entry"; return false; } }
    int top_hd = is_int_j(tc.get("global_head_dim")) ? (int) tc.get("global_head_dim")->i64() : -1;
    int top_nkv = is_int_j(tc.get("num_global_key_value_heads")) ? (int) tc.get("num_global_key_value_heads")->i64() : -1;
    if (const Json* plc = tc.get("per_layer_config"); plc && plc->type != Json::Type::Null) {
        if (!plc->is_object()) { err = "gemma4: per_layer_config must be an object"; return false; }
        std::vector<const Json*> by_l((size_t) g.n_layers, nullptr);
        for (const auto& [rk, ent] : plc->members) {
            int idx = -1;
            if (!parse_nonneg_int(rk, idx) || idx < 0 || idx >= g.n_layers || by_l[(size_t) idx] || !ent.is_object()) { err = "gemma4: invalid per_layer_config"; return false; }
            for (const auto& [ek, ev] : ent.members) if (ek != "head_dim" && ek != "num_key_value_heads" && !json_scalar_eq(tc.get(ek), ev)) { err = "gemma4: unsupported per_layer_config override"; return false; }
            by_l[(size_t) idx] = &ent;
        }
        int full_hd = -1, full_nkv = -1;
        for (int l = 0; l < g.n_layers; ++l) {
            const Json* e = by_l[(size_t) l];
            const int ehd = e && is_int_j(e->get("head_dim")) ? (int) e->get("head_dim")->i64() : -1, enkv = e && is_int_j(e->get("num_key_value_heads")) ? (int) e->get("num_key_value_heads")->i64() : -1;
            if (g.swa[(size_t) l]) { if ((ehd >= 0 && ehd != g.hd_swa) || (enkv >= 0 && enkv != g.n_kv_swa)) { err = "gemma4: sliding layer overrides head dims"; return false; } continue; }
            const int hd = ehd >= 0 ? ehd : (top_hd >= 0 ? top_hd : g.hd_swa), nkv = enkv >= 0 ? enkv : (top_nkv >= 0 ? top_nkv : g.n_kv_swa);
            if ((full_hd >= 0 && full_hd != hd) || (full_nkv >= 0 && full_nkv != nkv)) { err = "gemma4: full layers disagree on head dims"; return false; }
            full_hd = hd; full_nkv = nkv;
        }
        if (full_hd >= 0) { if (top_hd >= 0 && top_hd != full_hd) { err = "gemma4: global_head_dim mismatch"; return false; } top_hd = full_hd; }
        if (full_nkv >= 0) { if ((!g.k_eq_v && full_nkv != g.n_kv_swa) || (top_nkv >= 0 && top_nkv != full_nkv)) { err = "gemma4: global kv head count mismatch"; return false; } top_nkv = full_nkv; }
    }
    const Json* rp = tc.get("rope_parameters");
    const Json *fr = (rp && rp->is_object()) ? rp->get("full_attention") : nullptr, *sr = (rp && rp->is_object()) ? rp->get("sliding_attention") : nullptr;
    if (top_hd <= 0 || (g.k_eq_v && top_nkv <= 0) || !fr || !fr->is_object() || !sr || !sr->is_object() ||
        js(*sr, "rope_type") != "default" || js(*fr, "rope_type") != "proportional") { err = "gemma4: invalid global head dims or rope_parameters"; return false; }
    g.hd_full = top_hd; g.n_kv_full = g.k_eq_v ? top_nkv : g.n_kv_swa;
    g.rope_full = (float) jd(*fr, "rope_theta"); g.rope_swa = (float) jd(*sr, "rope_theta");
    g.partial_rotary = (float) jd(*fr, "partial_rotary_factor", 1.0); g.embed_scale = f64_to_bf16_value(std::sqrt((double) g.h));
    if (g.h <= 0 || g.h % 128 || g.ff <= 0 || g.n_vocab <= 0 || g.window <= 0 || g.softcap <= 0.0f || g.rope_full <= 0.0f || g.rope_swa <= 0.0f ||
        (g.moe && (g.n_expert <= 0 || g.n_used <= 0 || g.n_ff_exp <= 0 || g.n_ff_exp % 64))) { err = "gemma4: invalid text_config geometry"; return false; }
    return true;
}

const ShardTensor* find_any(const SafetensorsDir& d, const std::string& b, std::initializer_list<const char*> sufs, std::string* hit = nullptr) {
    for (const char* s : sufs) if (const ShardTensor* t = d.find_raw(b + s)) { if (hit) *hit = b + s; return t; }
    return nullptr;
}
bool is_fp8_p(const SafetensorsDir& d, const std::string& b) { const ShardTensor *w = d.find_raw(b + ".weight"), *s = d.find_raw(b + ".weight_scale"); return w && s && (d.metadata_only() || w->dtype == StDtype::F8_E4M3); }
bool is_nv4_p(const SafetensorsDir& d, const std::string& b) {
    const ShardTensor *w = find_any(d, b, {".weight", ".weight_packed"}), *s = d.find_raw(b + ".weight_scale"), *s2 = find_any(d, b, {".weight_scale_2", ".weight_global_scale"});
    return w && s && s2 && (d.metadata_only() || (w->dtype == StDtype::U8 && s->dtype == StDtype::F8_E4M3));
}
bool is_mx_sc(StDtype dt) { return dt == StDtype::U8 || dt == StDtype::F8_E8M0; }
enum class ExpFmt { None, Nv4_3D, Nv4_2D, Mx8_3D, Mx8_2D };
ExpFmt detect_experts(const SafetensorsDir& d, const std::string& lp) {
    const std::string ep = lp + "experts.";
    if (const ShardTensor *gu = find_any(d, ep + "gate_up_proj", {"", ".weight"}), *dn = find_any(d, ep + "down_proj", {"", ".weight"}); gu && dn) {
        const ShardTensor *gus = find_any(d, ep + "gate_up_proj", {"_scale", ".weight_scale"}), *dns = find_any(d, ep + "down_proj", {"_scale", ".weight_scale"});
        if (!gus || !dns) return ExpFmt::None;
        const bool has_s2 = find_any(d, ep + "gate_up_proj", {"_scale_2", ".weight_scale_2", "_global_scale", ".weight_global_scale"}) &&
                            find_any(d, ep + "down_proj", {"_scale_2", ".weight_scale_2", "_global_scale", ".weight_global_scale"});
        if (gu->dtype == StDtype::U8 || (d.metadata_only() && has_s2))
            return (has_s2 && (d.metadata_only() || (dn->dtype == StDtype::U8 && gus->dtype == StDtype::F8_E4M3 && dns->dtype == StDtype::F8_E4M3))) ? ExpFmt::Nv4_3D : ExpFmt::None;
        return (gu->dtype == StDtype::F8_E4M3 || d.metadata_only()) && (d.metadata_only() || (dn->dtype == StDtype::F8_E4M3 && is_mx_sc(gus->dtype) && is_mx_sc(dns->dtype))) ? ExpFmt::Mx8_3D : ExpFmt::None;
    }
    const std::string e0 = ep + "0.";
    if (is_nv4_p(d, e0 + "gate_proj") && is_nv4_p(d, e0 + "up_proj") && is_nv4_p(d, e0 + "down_proj")) return ExpFmt::Nv4_2D;
    for (const char* r : {"gate_proj", "up_proj", "down_proj"}) {
        const ShardTensor *w = d.find_raw(e0 + r + ".weight"), *s = d.find_raw(e0 + r + ".weight_scale");
        if (!w || !s || (!d.metadata_only() && (w->dtype != StDtype::F8_E4M3 || !is_mx_sc(s->dtype)))) return ExpFmt::None;
    }
    return ExpFmt::Mx8_2D;
}
bool check_option_c(const SafetensorsDir& dir, const ParsedGeo& g, bool& mlp_nv4, std::vector<ExpFmt>& ef, std::string& err) {
    const std::string p = detect_prefix(dir), l0 = p + "layers.0.";
    const ShardTensor* emb = dir.find_raw(p + "embed_tokens.weight");
    if (!emb || (!dir.metadata_only() && emb->dtype != StDtype::BF16)) { err = "gemma4: embed_tokens.weight missing or not BF16"; return false; }
    if (g.tied && dir.find_raw("lm_head.weight")) { err = "gemma4: tie_word_embeddings=true but lm_head.weight exists"; return false; }
    if ((!g.tied && !is_fp8_p(dir, "lm_head")) || !is_fp8_p(dir, l0 + "self_attn.q_proj") || !is_fp8_p(dir, l0 + "self_attn.k_proj") ||
        (!(!g.swa[0] && g.k_eq_v) && !is_fp8_p(dir, l0 + "self_attn.v_proj")) || !is_fp8_p(dir, l0 + "self_attn.o_proj")) { err = kOptCReject; return false; }
    const bool f8m = is_fp8_p(dir, l0 + "mlp.gate_proj") && is_fp8_p(dir, l0 + "mlp.up_proj") && is_fp8_p(dir, l0 + "mlp.down_proj");
    const bool f4m = is_nv4_p(dir, l0 + "mlp.gate_proj") && is_nv4_p(dir, l0 + "mlp.up_proj") && is_nv4_p(dir, l0 + "mlp.down_proj");
    if (!f8m && !f4m) { err = kOptCReject; return false; }
    mlp_nv4 = f4m && !f8m;
    if (mlp_nv4 && (g.h % 256 || g.ff % 256)) { err = "gemma4: NVFP4 dense MLP requires hidden/ff multiples of 256"; return false; }
    ef.assign(g.moe ? (size_t) g.n_layers : 0u, ExpFmt::None);
    for (int l = 0; g.moe && l < g.n_layers; ++l) {
        const std::string lp = p + "layers." + std::to_string(l) + ".";
        if ((ef[(size_t) l] = detect_experts(dir, lp)) == ExpFmt::None || !dir.find_raw(lp + "router.per_expert_scale")) { err = kOptCReject; return false; }
    }
    return true;
}
bool read_f32_vec(const SafetensorsDir& dir, const ShardTensor* st, const std::string& name, std::vector<float>& out, std::string& err) {
    if (!st || (st->dtype != StDtype::F32 && st->dtype != StDtype::BF16)) { err = "gemma4: '" + name + "' missing or not F32/BF16"; return false; }
    const size_t eb = st->dtype == StDtype::F32 ? 4 : 2;
    if (st->nbytes == 0 || st->nbytes % eb != 0) { err = "gemma4: '" + name + "' bad byte size"; return false; }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(name, raw, err)) return false;
    out.resize(raw.size() / eb);
    if (st->dtype == StDtype::F32) std::memcpy(out.data(), raw.data(), raw.size());
    else for (size_t i = 0; i < out.size(); ++i) { uint16_t b = 0; std::memcpy(&b, raw.data() + i * 2, 2); out[i] = bf16_bits_to_f32(b); }
    for (float v : out) if (!std::isfinite(v)) { err = "gemma4: non-finite value in '" + name + "'"; return false; }
    return true;
}
void fill_view(const ParsedGeo& g, bool mlp_nv, VirtualGguf& view) {
    view.no_mmap = true; auto& M = view.meta; const std::string A = "gemma4.";
    M["general.architecture"] = mv_s("gemma4"); M[A + "attention.k_eq_v"] = mv_b(g.k_eq_v);
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, int>>{
             {"block_count", g.n_layers}, {"context_length", g.context}, {"embedding_length", g.h}, {"vocab_size", g.n_vocab}, {"feed_forward_length", g.ff},
             {"attention.head_count", g.n_head}, {"attention.head_count_kv", g.n_kv_swa}, {"attention.head_count_kv_full", g.n_kv_full},
             {"attention.key_length", g.hd_swa}, {"attention.key_length_full", g.hd_full}, {"attention.sliding_window", g.window}, {"image_token_id", g.image_token}}) M[A + k] = mv_u((uint32_t) v);
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, float>>{
             {"embedding_scale", g.embed_scale}, {"attention.layer_norm_rms_epsilon", g.rms_eps}, {"rope.freq_base", g.rope_full},
             {"rope.freq_base_swa", g.rope_swa}, {"rope.partial_rotary_factor", g.partial_rotary}, {"final_logit_softcapping", g.softcap}}) M[A + k] = mv_f(v);
    MetaValue swa, toks; swa.type = toks.type = MetaType::ARRAY; swa.elem = MetaType::BOOL; swa.count = (uint64_t) g.n_layers; toks.elem = MetaType::STRING; toks.count = (uint64_t) g.n_vocab;
    for (bool b : g.swa) swa.items.push_back(mv_b(b));
    M[A + "attention.sliding_window_pattern"] = std::move(swa); M["tokenizer.ggml.tokens"] = std::move(toks);
    if (g.moe) { M[A + "expert_count"] = mv_u((uint32_t) g.n_expert); M[A + "expert_used_count"] = mv_u((uint32_t) g.n_used); M[A + "expert_feed_forward_length"] = mv_u((uint32_t) g.n_ff_exp); }
    const uint64_t E = (uint64_t) g.h, V = (uint64_t) g.n_vocab, FFP = (uint64_t) (mlp_nv ? g.ff : pad128(g.ff));
    const uint32_t mt = mlp_nv ? kTypeNvfp4Planes : kTypeF8;
    auto add = [&](std::string n, uint32_t tid, std::vector<uint64_t> sh) { view.tensors.push_back({std::move(n), std::move(sh), tid, 0}); };
    auto add_m = [&](const std::string& n, uint32_t tid, uint64_t K, uint64_t R, bool pr = false) { add(n + ".weight", tid, {K, R}); add(n + ".scale", kTypeF32, {pr ? R : 1ull}); };
    add("token_embd.weight", kTypeBf16, {E, V}); add_m("output", kTypeF8, E, V, true); add("output_norm.weight", kTypeF32, {E});
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + "."; const bool sw = g.swa[(size_t) l];
        const uint64_t hd = (uint64_t) (sw ? g.hd_swa : g.hd_full), nkv = (uint64_t) (sw ? g.n_kv_swa : g.n_kv_full), qd = (uint64_t) g.n_head * hd, kd = nkv * hd;
        add_m(b + "attn_q", kTypeF8, E, qd); add_m(b + "attn_k", kTypeF8, E, kd); if (!(!sw && g.k_eq_v)) add_m(b + "attn_v", kTypeF8, E, kd);
        add_m(b + "attn_output", kTypeF8, qd, E); add_m(b + "ffn_gate", mt, E, FFP); add_m(b + "ffn_up", mt, E, FFP); add_m(b + "ffn_down", mt, FFP, E);
        for (const char* n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"}) add(b + n, kTypeF32, {E});
        add(b + "attn_q_norm.weight", kTypeF32, {hd}); add(b + "attn_k_norm.weight", kTypeF32, {hd}); add(b + "layer_scalar", kTypeF32, {1});
        if (g.moe) { for (const char* n : {"post_ffw_norm_1.weight", "post_ffw_norm_2.weight", "pre_ffw_norm_2.weight"}) add(b + n, kTypeF32, {E}); add(b + "ffn_gate_inp.weight", kTypeF32, {E, (uint64_t) g.n_expert}); }
    }
}

class Gemma4LayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "gemma4"; }
    Match match_config(const Json& cfg, const SafetensorsDir& dir, std::string& err) const override {
        const std::string a = js(cfg, "model_type"), b = js(text_cfg_of(cfg), "model_type");
        if (a != "gemma4" && a != "gemma4_unified" && a != "gemma4_text" && a != "gemma4_unified_text" && b != "gemma4_text" && b != "gemma4_unified_text") return Match::No;
        ParsedGeo g; bool mlp_nv = false; std::vector<ExpFmt> ef;
        return (parse_geo(cfg, g, err) && check_option_c(dir, g, mlp_nv, ef, err)) ? Match::Yes : Match::Reject;
    }
    bool populate_dir(const SafetensorsDir& dir, const Json& cfg, DirSummary& out, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        out.arch = "gemma4"; out.n_layers = g.n_layers; out.n_embd = g.h; out.n_vocab = g.n_vocab;
        out.n_experts = g.n_expert; out.n_experts_used = g.n_used; out.moe_ff = g.n_ff_exp; out.layer_prefix = detect_prefix(dir);
        return true;
    }
    bool build_virtual_gguf(const SafetensorsDir& dir, const Json& cfg, VirtualGguf& view, std::string& err) const override {
        ParsedGeo g; bool mlp_nv = false; std::vector<ExpFmt> ef;
        if (!parse_geo(cfg, g, err) || !check_option_c(dir, g, mlp_nv, ef, err)) return false;
        fill_view(g, mlp_nv, view); return true;
    }
    bool build_pack_meta(const SafetensorsDir& dir, const Json& cfg, Json& out_meta, std::vector<ModelFile::Section>& sections, std::string& err) const override {
        ParsedGeo g; bool mlp_nv = false; std::vector<ExpFmt> ef; VirtualGguf view;
        if (!parse_geo(cfg, g, err) || !check_option_c(dir, g, mlp_nv, ef, err)) return false;
        fill_view(g, mlp_nv, view);
        out_meta = Json{}; out_meta.type = Json::Type::Object; out_meta.members["arch"] = mv_to_json(mv_s("gemma4"));
        Json kv, tensors; kv.type = tensors.type = Json::Type::Object;
        for (const auto& [k, v] : view.meta) kv.members[k] = mv_to_json(v);
        for (const TensorInfo& ti : view.tensors) {
            Json tj, sh; tj.type = Json::Type::Object; sh.type = Json::Type::Array;
            uint64_t ne = 1; for (uint64_t d : ti.shape) { ne *= d; sh.items.push_back(j_int(d)); } sh.count = sh.items.size();
            const uint64_t nb = ti.type == kTypeNvfp4Planes ? (uint64_t) nvfp4p::bytes((int64_t) ti.shape[1], (int64_t) ti.shape[0]) : ti.type == kTypeF8 ? ne : ti.type == kTypeBf16 ? ne * 2ull : ne * 4ull;
            tj.members["type_id"] = j_int(ti.type); tj.members["offset"] = j_int(0); tj.members["bytes"] = j_int(nb); tj.members["shape"] = std::move(sh);
            tensors.members[ti.name] = std::move(tj);
        }
        out_meta.members["gguf_kv"] = std::move(kv); out_meta.members["tensors"] = std::move(tensors);
        if (g.moe) {
            uint64_t off = 0; std::string body;
            for (int l = 0; l < g.n_layers; ++l) {
                const bool mx = ef[(size_t) l] == ExpFmt::Mx8_3D || ef[(size_t) l] == ExpFmt::Mx8_2D;
                const uint64_t bb = repack_blob_bytes({mx ? RepackMode::Mxfp8Type46 : RepackMode::Nvfp4Type40, g.h, g.n_ff_exp, false, {}, 1.0f});
                const uint32_t ty = mx ? kTypeMxfp8 : kTypeNvfp4;
                body += std::to_string(l) + " " + std::to_string(ty) + " " + std::to_string(ty) + " " + std::to_string(off) + " " + std::to_string(bb) + "\n"; off += bb * (uint64_t) g.n_expert;
            }
            std::string lay = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(g.n_expert) + ", total " + std::to_string(off) + ")\n" + body;
            sections.push_back(ModelFile::Section{"experts.layout", 0, lay.size(), dir.root(), std::make_shared<std::vector<uint8_t>>(lay.begin(), lay.end())});
        }
        return true;
    }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override {
        TokenizerLayoutOptions o; o.pre = "gemma4"; o.sentencepiece_respell = true; o.angle_pipe_specials = false; o.allow_ignore_merges = false; o.compat_subdir_fallback = false; return o;
    }
};
}  // namespace
void register_safetensors_provider() { core::register_safetensors_provider(std::make_unique<Gemma4LayoutProvider>()); }

std::string hf_tensor_name(const SafetensorsDir& dir, const std::string& g) {
    std::string p = dir.layer_prefix();
    if (g == "token_embd.weight") return p + "embed_tokens.weight";
    if (g == "output_norm.weight") return p + "norm.weight";
    if (g == "output.weight") return "lm_head.weight";
    const size_t dot = g.starts_with("blk.") ? g.find('.', 4) : std::string::npos; int l = -1;
    if (dot == std::string::npos || !parse_nonneg_int(std::string_view(g).substr(4, dot - 4), l)) return {};
    const std::string t = g.substr(dot + 1), lp = p + "layers." + std::to_string(l) + ".";
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, const char*>>{
             {"attn_q.weight", "self_attn.q_proj.weight"}, {"attn_k.weight", "self_attn.k_proj.weight"}, {"attn_v.weight", "self_attn.v_proj.weight"}, {"attn_output.weight", "self_attn.o_proj.weight"},
             {"ffn_gate.weight", "mlp.gate_proj.weight"}, {"ffn_up.weight", "mlp.up_proj.weight"}, {"ffn_down.weight", "mlp.down_proj.weight"},
             {"attn_norm.weight", "input_layernorm.weight"}, {"attn_q_norm.weight", "self_attn.q_norm.weight"}, {"attn_k_norm.weight", "self_attn.k_norm.weight"},
             {"post_attention_norm.weight", "post_attention_layernorm.weight"}, {"ffn_norm.weight", "pre_feedforward_layernorm.weight"}, {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"},
             {"layer_scalar", "layer_scalar"}, {"post_ffw_norm_1.weight", "post_feedforward_layernorm_1.weight"}, {"post_ffw_norm_2.weight", "post_feedforward_layernorm_2.weight"},
             {"pre_ffw_norm_2.weight", "pre_feedforward_layernorm_2.weight"}}) if (t == k) return lp + v;
    return {};
}
bool read_st_f32_tensor(const SafetensorsDir& dir, const std::string& hf, uint64_t expected, float* out, std::string& err) {
    std::vector<float> tmp; if (!read_f32_vec(dir, dir.find_raw(hf), hf, tmp, err) || tmp.size() != (size_t) expected) { if (err.empty()) err = "gemma4: size mismatch '" + hf + "'"; return false; }
    std::memcpy(out, tmp.data(), tmp.size() * 4); return true;
}
bool read_st_pos_scalar(const SafetensorsDir& dir, const std::string& hf, float& out, std::string& err) {
    std::vector<float> v; if (!read_f32_vec(dir, dir.find_raw(hf), hf, v, err) || v.size() != 1 || v[0] <= 0.0f) { if (err.empty()) err = "gemma4: scalar '" + hf + "' must be positive"; return false; }
    out = v[0]; return true;
}
bool read_st_router_f32(const SafetensorsDir& dir, int l, int n_expert, int n_embd, float* out, std::string& err) {
    const std::string lp = dir.layer_prefix() + "layers." + std::to_string(l) + "."; std::vector<float> proj, sc;
    if (!read_f32_vec(dir, dir.find_raw(lp + "router.proj.weight"), lp + "router.proj.weight", proj, err) ||
        !read_f32_vec(dir, dir.find_raw(lp + "router.scale"), lp + "router.scale", sc, err) ||
        proj.size() != (size_t) n_expert * (size_t) n_embd || sc.size() != (size_t) n_embd) { if (err.empty()) err = "gemma4: bad router shape"; return false; }
    const double inv = 1.0 / std::sqrt((double) n_embd);
    for (int e = 0; e < n_expert; ++e) for (int j = 0; j < n_embd; ++j) {
        const float v = (float) ((double) proj[(size_t) e * n_embd + j] * (double) sc[(size_t) j] * inv);
        if (!std::isfinite(v)) { err = "gemma4: non-finite router weight"; return false; }
        out[(size_t) e * n_embd + j] = v;
    }
    return true;
}
bool read_st_fp8_padded(const SafetensorsDir& dir, const std::string& hf, int64_t sr, int64_t sc, int64_t dr, int64_t dc, uint8_t* out, std::string& err) {
    const ShardTensor* st = dir.find_raw(hf);
    if (!st || st->dtype != StDtype::F8_E4M3 || st->nbytes != (uint64_t) sr * (uint64_t) sc || sr > dr || sc > dc) { err = "gemma4: bad FP8 matrix '" + hf + "'"; return false; }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(hf, raw, err)) return false;
    for (uint8_t b : raw) if ((b & 0x7Fu) == 0x7Fu) { err = "gemma4: FP8 NaN in '" + hf + "'"; return false; }
    std::memset(out, 0, (size_t) dr * (size_t) dc);
    for (int64_t r = 0; r < sr; ++r) std::memcpy(out + (size_t) r * (size_t) dc, raw.data() + (size_t) r * (size_t) sc, (size_t) sc);
    return true;
}
bool tile_st_nvfp4_scales(const SafetensorsDir& dir, const std::string& base, int64_t rows, int64_t K, uint8_t* out_tiled, float& out_s2, std::string& err) {
    const ShardTensor* rs = dir.find_raw(base + ".weight_scale"); const int64_t groups = K / 16;
    if (!nvfp4p::fits(rows, K) || !rs || rs->dtype != StDtype::F8_E4M3 || rs->nbytes != (uint64_t) rows * (uint64_t) groups) { err = "gemma4: bad NVFP4 scale '" + base + "'"; return false; }
    if (dir.find_raw(base + ".weight_scale_2")) { if (!read_st_pos_scalar(dir, base + ".weight_scale_2", out_s2, err)) return false; }
    else { float gs = 0.0f; if (!read_st_pos_scalar(dir, base + ".weight_global_scale", gs, err)) return false; out_s2 = (float) (1.0 / (double) gs); }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(base + ".weight_scale", raw, err)) return false;
    for (uint8_t u : raw) if ((u & 0x80u) != 0 || u == 0x7Fu) { err = "gemma4: invalid UE4M3 scale"; return false; }
    for (int64_t r = 0; r < rows; ++r) for (int64_t g = 0; g < groups; ++g) out_tiled[nvfp4p::scale_index(r, g, K)] = raw[(size_t) r * (size_t) groups + (size_t) g];
    return true;
}
bool quantize_tied_bf16_to_fp8_head(const uint16_t* bf16_rows, int64_t rows, int64_t cols, uint8_t* codes_out, float* scales_out, std::string& err, int n_threads) {
    if (!bf16_rows || !codes_out || !scales_out || rows <= 0 || cols <= 0) { err = "gemma4: invalid tied head args"; return false; }
    const int nt = std::clamp(n_threads, 1, (int) std::min<int64_t>(rows, std::max<unsigned>(1u, std::thread::hardware_concurrency())));
    std::atomic<bool> failed{false};
    auto worker = [&](int tid) {
        const int64_t r0 = rows * tid / nt, r1 = rows * (tid + 1) / nt;
        for (int64_t r = r0; r < r1 && !failed.load(std::memory_order_relaxed); ++r) {
            const uint16_t* src = bf16_rows + (size_t) r * (size_t) cols; uint16_t amax_bits = 0;
            for (int64_t c = 0; c < cols; ++c) { const uint16_t m = src[c] & 0x7FFFu; if ((m & 0x7F80u) == 0x7F80u) { failed.store(true, std::memory_order_relaxed); return; } amax_bits = std::max(amax_bits, m); }
            const float amax = bf16_bits_to_f32(amax_bits), s = amax > 0.0f ? (amax / 448.0f) : 1.0f;
            scales_out[r] = s; const double ds = (double) s; uint8_t* dst = codes_out + (size_t) r * (size_t) cols;
            for (int64_t c = 0; c < cols; ++c) dst[c] = f64_to_f8_e4m3_rn((double) bf16_bits_to_f32(src[c]) / ds);
        }
    };
    if (nt == 1) worker(0); else { std::vector<std::thread> ths; for (int t = 0; t < nt; ++t) ths.emplace_back(worker, t); for (auto& th : ths) th.join(); }
    if (failed.load(std::memory_order_relaxed)) { err = "gemma4: non-finite BF16 in tied embed_tokens"; return false; }
    return true;
}
bool build_st_expert_specs(const SafetensorsDir& dir, int n_layers, int n_expert, int h, int ff, std::vector<std::vector<RepackExpertSpec>>& specs, std::string& err) {
    specs.assign((size_t) n_layers, {}); const std::string& pref = dir.layer_prefix();
    struct Ws2Req { int shard_idx = -1; uint64_t data_offset = 0; StDtype dtype = StDtype::Unknown; bool reciprocal = false; int l = 0, e = 0, r = 0; float pes = 1.0f; };
    std::vector<Ws2Req> ws2_reqs;
    for (int l = 0; l < n_layers; ++l) {
        const std::string lp = pref + "layers." + std::to_string(l) + ".", ep = lp + "experts.";
        const ExpFmt fmt = detect_experts(dir, lp); std::vector<float> pes;
        if (fmt == ExpFmt::None || !read_f32_vec(dir, dir.find_raw(lp + "router.per_expert_scale"), lp + "router.per_expert_scale", pes, err) || pes.size() != (size_t) n_expert) { if (err.empty()) err = "gemma4: bad experts/per_expert_scale"; return false; }
        const bool is_mx = (fmt == ExpFmt::Mx8_3D || fmt == ExpFmt::Mx8_2D), is_3d = (fmt == ExpFmt::Nv4_3D || fmt == ExpFmt::Mx8_3D);
        const uint64_t c_gu = (uint64_t) ff * (is_mx ? h : h / 2), s_gu = (uint64_t) ff * (h / (is_mx ? 32 : 16)), c_dn = (uint64_t) h * (is_mx ? ff : ff / 2), s_dn = (uint64_t) h * (ff / (is_mx ? 32 : 16));
        specs[(size_t) l].resize((size_t) n_expert);
        const ShardTensor *gu = nullptr, *dn = nullptr, *gus = nullptr, *dns = nullptr; std::vector<float> s2_gu, s2_dn;
        if (is_3d) {
            gu = find_any(dir, ep + "gate_up_proj", {"", ".weight"}); dn = find_any(dir, ep + "down_proj", {"", ".weight"});
            gus = find_any(dir, ep + "gate_up_proj", {"_scale", ".weight_scale"}); dns = find_any(dir, ep + "down_proj", {"_scale", ".weight_scale"});
            if (!dir.metadata_only() && (gu->nbytes != (uint64_t) n_expert * 2 * c_gu || gus->nbytes != (uint64_t) n_expert * 2 * s_gu || dn->nbytes != (uint64_t) n_expert * c_dn || dns->nbytes != (uint64_t) n_expert * s_dn)) { err = "gemma4: 3D expert byte mismatch"; return false; }
            auto load_s2 = [&](const std::string& b, std::vector<float>& v) {
                std::string kn; const ShardTensor* t = find_any(dir, b, {"_scale_2", ".weight_scale_2", "_global_scale", ".weight_global_scale"}, &kn);
                if (!read_f32_vec(dir, t, kn, v, err)) return false;
                for (float& x : v) { if (x <= 0.0f) { err = "gemma4: non-positive scale_2"; return false; } if (kn.ends_with("global_scale")) x = (float) (1.0 / (double) x); }
                return true;
            };
            if (!is_mx && (!load_s2(ep + "gate_up_proj", s2_gu) || !load_s2(ep + "down_proj", s2_dn) || (s2_gu.size() != 1 && s2_gu.size() != 2 && s2_gu.size() != (size_t) n_expert && s2_gu.size() != (size_t) (2 * n_expert)) || (s2_dn.size() != 1 && s2_dn.size() != (size_t) n_expert))) { if (err.empty()) err = "gemma4: bad 3D scale_2 shape"; return false; }
        }
        for (int e = 0; e < n_expert; ++e) {
            if (pes[(size_t) e] <= 0.0f) { err = "gemma4: non-positive per_expert_scale"; return false; }
            RepackExpertSpec& sp = specs[(size_t) l][(size_t) e];
            sp.repack = {is_mx ? RepackMode::Mxfp8Type46 : RepackMode::Nvfp4Type40, h, ff, is_3d, {1, 1, 1, 0}, pes[(size_t) e]};
            if (is_3d) {
                if (!is_mx) {
                    const float sg = s2_gu.size() == (size_t) (2 * n_expert) ? s2_gu[(size_t) (2 * e)] : s2_gu.size() == (size_t) n_expert ? s2_gu[(size_t) e] : s2_gu[0];
                    sp.repack.ws2[0] = sg; sp.repack.ws2[1] = s2_gu.size() == (size_t) (2 * n_expert) ? s2_gu[(size_t) (2 * e + 1)] : (s2_gu.size() == 2 ? s2_gu[1] : sg);
                    sp.repack.ws2[2] = (s2_dn.size() == (size_t) n_expert ? s2_dn[(size_t) e] : s2_dn[0]) * pes[(size_t) e];
                }
                sp.n_slices = 4; sp.slices[0] = {gu->shard_idx, gu->data_offset + (uint64_t) e * 2 * c_gu, 0, 2 * c_gu}; sp.slices[1] = {gus->shard_idx, gus->data_offset + (uint64_t) e * 2 * s_gu, 2 * c_gu, 2 * s_gu};
                sp.slices[2] = {dn->shard_idx, dn->data_offset + (uint64_t) e * c_dn, 2 * c_gu + 2 * s_gu, c_dn}; sp.slices[3] = {dns->shard_idx, dns->data_offset + (uint64_t) e * s_dn, 2 * c_gu + 2 * s_gu + c_dn, s_dn};
            } else {
                const std::string eb = ep + std::to_string(e) + ".";
                const ShardTensor *gw = find_any(dir, eb + "gate_proj", {".weight", ".weight_packed"}), *gs = dir.find_raw(eb + "gate_proj.weight_scale"),
                                  *uw = find_any(dir, eb + "up_proj", {".weight", ".weight_packed"}), *us = dir.find_raw(eb + "up_proj.weight_scale"),
                                  *dw = find_any(dir, eb + "down_proj", {".weight", ".weight_packed"}), *ds = dir.find_raw(eb + "down_proj.weight_scale");
                if (!gw || !gs || !uw || !us || !dw || !ds || (!dir.metadata_only() && (gw->nbytes != c_gu || gs->nbytes != s_gu || uw->nbytes != c_gu || us->nbytes != s_gu || dw->nbytes != c_dn || ds->nbytes != s_dn))) { err = "gemma4: bad 2D experts at " + eb; return false; }
                if (!is_mx) {
                    static constexpr const char* kRoles[3] = {"gate_proj", "up_proj", "down_proj"};
                    for (int r = 0; r < 3; ++r) {
                        const std::string base = eb + kRoles[r];
                        const ShardTensor* s2 = dir.find_raw(base + ".weight_scale_2");
                        bool recip = false;
                        if (!s2) { s2 = dir.find_raw(base + ".weight_global_scale"); recip = true; }
                        const uint64_t eb_sz = !s2 ? 0u : (s2->dtype == StDtype::F32 ? 4u : (s2->dtype == StDtype::BF16 || s2->dtype == StDtype::F16 ? 2u : 0u));
                        bool numel_one = s2 != nullptr;
                        if (s2) for (uint64_t d : s2->shape) if (d != 1) { numel_one = false; break; }
                        if (!s2 || eb_sz == 0 || !numel_one || s2->nbytes != eb_sz || s2->shard_idx < 0 || (size_t) s2->shard_idx >= dir.shard_paths().size()) {
                            err = "gemma4: bad 2D NVFP4 scale_2 at '" + base + "'"; return false;
                        }
                        ws2_reqs.push_back({s2->shard_idx, s2->data_offset, s2->dtype, recip, l, e, r, pes[(size_t) e]});
                    }
                }
                sp.n_slices = 6; sp.slices[0] = {gw->shard_idx, gw->data_offset, 0, c_gu}; sp.slices[1] = {gs->shard_idx, gs->data_offset, c_gu, s_gu};
                sp.slices[2] = {uw->shard_idx, uw->data_offset, c_gu + s_gu, c_gu}; sp.slices[3] = {us->shard_idx, us->data_offset, 2 * c_gu + s_gu, s_gu};
                sp.slices[4] = {dw->shard_idx, dw->data_offset, 2 * (c_gu + s_gu), c_dn}; sp.slices[5] = {ds->shard_idx, ds->data_offset, 2 * (c_gu + s_gu) + c_dn, s_dn};
            }
            sp.raw_bytes = repack_raw_bytes(sp.repack); sp.blob_bytes = repack_blob_bytes(sp.repack);
        }
    }
    if (!ws2_reqs.empty()) {
        std::sort(ws2_reqs.begin(), ws2_reqs.end(), [](const Ws2Req& a, const Ws2Req& b) {
            return a.shard_idx != b.shard_idx ? a.shard_idx < b.shard_idx : a.data_offset < b.data_offset;
        });
        struct FdGuard {
            int fd = -1;
            ~FdGuard() { if (fd >= 0) basalt::platform::close_fd(fd); }
            void reset(int nfd = -1) { if (fd >= 0) basalt::platform::close_fd(fd); fd = nfd; }
        } cur_fd;
        int cur_shard = -1;
        const auto& shards = dir.shard_paths();
        for (const Ws2Req& q : ws2_reqs) {
            if (q.shard_idx != cur_shard) {
                cur_fd.reset(basalt::platform::open_fd_utf8(shards[(size_t) q.shard_idx]));
                cur_shard = q.shard_idx;
                if (cur_fd.fd < 0) { err = "gemma4: cannot open shard '" + shards[(size_t) q.shard_idx] + "'"; return false; }
            }
            uint8_t raw[4]{};
            const uint64_t nb = q.dtype == StDtype::F32 ? 4u : 2u;
            if (!basalt::platform::pread_all(cur_fd.fd, raw, nb, q.data_offset)) {
                err = "gemma4: short read of 2D NVFP4 scale_2 in '" + shards[(size_t) q.shard_idx] + "'"; return false;
            }
            float v = 0.0f;
            if (q.dtype == StDtype::F32) std::memcpy(&v, raw, 4);
            else { uint16_t bits = 0; std::memcpy(&bits, raw, 2); v = q.dtype == StDtype::BF16 ? bf16_bits_to_f32(bits) : f16_bits_to_f32(bits); }
            if (!std::isfinite(v) || v <= 0.0f) { err = "gemma4: 2D NVFP4 scale_2 must be finite and positive"; return false; }
            if (q.reciprocal) v = (float) (1.0 / (double) v);
            const float out_v = (q.r == 2) ? (v * q.pes) : v;
            if (!std::isfinite(out_v) || out_v <= 0.0f) { err = "gemma4: 2D NVFP4 scale_2 must be finite and positive"; return false; }
            specs[(size_t) q.l][(size_t) q.e].repack.ws2[q.r] = out_v;
        }
    }
    return true;
}
}  // namespace basalt::models::gemma4
