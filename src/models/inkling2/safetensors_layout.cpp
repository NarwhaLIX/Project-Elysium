// src/models/inkling2/safetensors_layout.cpp - pure-host HF .safetensors layout provider & transforms for inkling2.
#include "models/inkling2/safetensors_layout.hpp"

#include "basalt/core/safetensors_provider.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace basalt::models::inkling2 {
namespace {

using namespace basalt::core;
constexpr uint32_t kTypeF32 = 0, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeMxfp8 = 46;
constexpr const char* kInkling2Split =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
double jd(const Json& o, const char* k, double d = 0.0) { const Json* v = o.get(k); return v && v->is_number() ? v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
bool jb(const Json& o, const char* k, bool d) { const Json* v = o.get(k); return v && v->type == Json::Type::Bool ? v->b : d; }
MetaValue mv_u32(uint32_t v) { MetaValue m; m.type = MetaType::U32; m.u = v; return m; }
MetaValue mv_f32(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_str(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
MetaValue mv_bool(bool b) { MetaValue m; m.type = MetaType::BOOL; m.u = b ? 1u : 0u; return m; }
Json mv_to_json(const MetaValue& v) {
    Json j;
    if (v.type == MetaType::STRING) { j.type = Json::Type::String; j.s = v.s; }
    else if (v.type == MetaType::F32 || v.type == MetaType::F64) { j.type = Json::Type::Float; j.f = v.f; }
    else if (v.type == MetaType::BOOL) { j.type = Json::Type::Bool; j.b = v.u != 0; }
    else if (v.type == MetaType::ARRAY) { j.type = Json::Type::Array; j.count = v.count; for (const auto& it : v.items) j.items.push_back(mv_to_json(it)); }
    else { j.type = Json::Type::Int; j.u = v.u; }
    return j;
}
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
const Json& text_cfg_of(const Json& r) { const Json* tc = r.get("text_config"); return (tc && tc->is_object()) ? *tc : r; }
bool parse_nonneg_int(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    int v = 0; for (char c : sv) { if (c < '0' || c > '9' || v > 10000000) return false; v = v * 10 + (c - '0'); }
    out = v; return true;
}

bool parse_quant_schemes(const SafetensorsDir& dir, std::unordered_map<std::string, std::string>& out, std::string& err) {
    std::string d = dir.root(); uint64_t sz = 0;
    if (platform::file_size(d, sz)) { const size_t s = d.find_last_of("/\\"); d = s == std::string::npos ? "." : (s == 0 ? "/" : d.substr(0, s)); }
    else while (d.size() > 1 && (d.back() == '/' || d.back() == '\\') && !(d.size() == 3 && d[1] == ':')) d.pop_back();
    const std::string qpath = d + "/hf_quant_config.json";
    if (!platform::file_size(qpath, sz) || sz == 0 || sz > (16ull << 20)) { err = "inkling2: hf_quant_config.json not found under " + dir.root(); return false; }
    std::string raw((size_t) sz, '\0'); const int fd = platform::open_fd_utf8(qpath);
    const bool ok = fd >= 0 && platform::pread_all(fd, raw.data(), sz, 0); if (fd >= 0) platform::close_fd(fd);
    Json j;
    if (!ok || !parse_json(raw.data(), raw.size(), j, err, true) || !j.is_object()) { err = "inkling2: invalid hf_quant_config.json"; return false; }
    const Json* model = j.get("model"); const Json* groups = (model && model->is_object()) ? model->get("parameter_groups") : nullptr;
    if (!groups || !groups->is_array()) { err = "inkling2: hf_quant_config.json missing model.parameter_groups"; return false; }
    out.clear();
    for (const Json& g : groups->items) {
        const Json* ts = g.is_object() ? g.get("tensors") : nullptr;
        if (!ts || !ts->is_array()) continue;
        const std::string wt = js(g, "weight_transform"), sf = js(g, "weight_scale_format");
        for (const Json& tn : ts->items) {
            if (!tn.is_string() || (!tn.s.ends_with(".w13_weight") && !tn.s.ends_with(".w2_weight"))) continue;
            if (wt == "nvfp4_nearest" && sf != "amax_denominator") { err = "inkling2: NVFP4 scale format must be amax_denominator"; return false; }
            out[tn.s] = wt;
        }
    }
    return true;
}

struct ParsedGeo {
    int n_layers = 0, h = 0, ff = 0, vocab = 0, unpadded_vocab = 0, n_head = 0, n_kv = 0, hd = 0;
    int d_rel = 0, rel_extent = 0, window = 0, conv = 0, block = 0, context = 0, n_expert = 0, n_used = 0;
    int core_start = 0, core_end = 0, passes = 1, gate_rank = 0, log_floor = 0, image_token = 200054;
    float rms_eps = 1e-6f, qk_clip = 0.0f, rel_clip = 0.0f, log_alpha = 0.0f;
    float route_scale = 1.0f, gate_softcap = 0.0f, up_softcap = 0.0f, logit_softcap = 0.0f;
    std::vector<bool> swa;
};

bool parse_geo(const Json& root, ParsedGeo& g, std::string& err) {
    const Json& tc = text_cfg_of(root); const Json* loop = tc.get("loop_config");
    if (!loop || !loop->is_object() || jb(tc, "q_bias", false) || jb(tc, "o_bias", false) || ji(tc, "n_shared_experts", 0) != 0 ||
        !jb(tc, "use_value_norm_no_gamma", true) || !jb(tc, "attn_res_normalize_values", true) ||
        !jb(tc, "use_gate_bias", true) || jb(*loop, "is_varloop", false) || js(tc, "scoring_func", "sigmoid") != "sigmoid") {
        err = "inkling2: unsupported or incomplete config.json flags"; return false;
    }
    g.n_layers = ji(tc, "num_hidden_layers"); g.h = ji(tc, "hidden_size"); g.ff = ji(tc, "intermediate_size");
    g.vocab = ji(tc, "vocab_size"); g.unpadded_vocab = ji(tc, "unpadded_vocab_size", g.vocab);
    g.n_head = ji(tc, "num_attention_heads"); g.n_kv = ji(tc, "num_key_value_heads"); g.hd = ji(tc, "head_dim");
    g.d_rel = ji(tc, "d_rel"); g.rel_extent = ji(tc, "rel_extent"); g.window = ji(tc, "sliding_window_size");
    g.conv = ji(tc, "sconv_kernel_size"); g.block = ji(tc, "n_layers_per_attn_res_block");
    g.context = ji(tc, "model_max_length", 65536); g.n_expert = ji(tc, "n_routed_experts"); g.n_used = ji(tc, "num_experts_per_tok");
    g.core_start = ji(*loop, "core_start"); g.core_end = ji(*loop, "core_end"); g.passes = ji(*loop, "num_passes", 1); g.gate_rank = ji(*loop, "gate_rank");
    g.rms_eps = (float) jd(tc, "rms_norm_eps", 1e-6); g.qk_clip = (float) jd(tc, "qk_l2_clip_threshold");
    g.rel_clip = (float) jd(tc, "rel_l2_clip_threshold"); g.log_floor = ji(tc, "log_scaling_n_floor");
    g.log_alpha = (float) jd(tc, "log_scaling_alpha"); g.route_scale = (float) jd(tc, "route_scale", 1.0);
    g.gate_softcap = (float) jd(tc, "mlp_gate_softcap"); g.up_softcap = (float) jd(tc, "mlp_up_softcap");
    g.logit_softcap = (float) jd(tc, "final_logit_softcapping"); g.image_token = ji(root, "image_token_id", ji(tc, "image_token_id", 200054));
    const Json* loc = tc.get("local_layer_ids");
    if (!loc || !loc->is_array() || ji(tc, "swa_head_dim", g.hd) != g.hd || ji(tc, "swa_num_attention_heads", g.n_head) != g.n_head ||
        ji(tc, "swa_num_key_value_heads", g.n_kv) != g.n_kv || g.rel_extent != g.window || g.n_layers <= 0 || g.h <= 0 || g.ff <= 0 ||
        g.unpadded_vocab <= 0 || g.unpadded_vocab > g.vocab || g.n_expert <= 0 || g.n_used <= 0 || g.core_start < 0 ||
        g.core_start >= g.core_end || g.core_end > g.n_layers) { err = "inkling2: invalid or incomplete text_config geometry"; return false; }
    g.swa.assign((size_t) g.n_layers, false);
    for (const Json& x : loc->items) { const int lid = (int) x.i64(); if (lid >= 0 && lid < g.n_layers) g.swa[(size_t) lid] = true; }
    return true;
}

bool parse_layer_schemes(const SafetensorsDir& dir, const ParsedGeo& g, std::vector<bool>& is_mxfp8, std::string& err) {
    std::unordered_map<std::string, std::string> sch;
    if (!parse_quant_schemes(dir, sch, err)) return false;
    is_mxfp8.assign((size_t) g.n_layers, false);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        auto i13 = sch.find(p + "w13_weight"), i2 = sch.find(p + "w2_weight");
        if (i13 == sch.end() || i2 == sch.end() || i13->second != i2->second ||
            (i13->second != "nvfp4_nearest" && i13->second != "mxfp8_nearest")) { err = "inkling2: missing/mismatched expert quant scheme"; return false; }
        const bool mx = (i13->second == "mxfp8_nearest"); is_mxfp8[(size_t) l] = mx;
        const ShardTensor *w13 = dir.find_raw(p + "w13_weight"), *s13 = dir.find_raw(p + "w13_weight_scale"),
                          *w2 = dir.find_raw(p + "w2_weight"), *s2 = dir.find_raw(p + "w2_weight_scale");
        const ShardTensor *a13 = dir.find_raw(p + "w13_weight_amax"), *a2 = dir.find_raw(p + "w2_weight_amax"),
                          *d13 = dir.find_raw(p + "w13_weight_outer_scale_denominator"), *d2 = dir.find_raw(p + "w2_weight_outer_scale_denominator");
        if (!w13 || !s13 || !w2 || !s2) { err = "inkling2: missing expert tensors at layer " + std::to_string(l); return false; }
        if (mx ? (g.h % 128 || g.ff % 128 || a13 || a2 || d13 || d2) : (g.h % 64 || g.ff % 64 || !a13 || !a2 || !d13 || !d2)) {
            err = "inkling2: invalid expert dims or companion tensors at layer " + std::to_string(l); return false;
        }
        if (!dir.metadata_only()) {
            const bool dt_ok = mx ? (w13->dtype == StDtype::F8_E4M3 && w2->dtype == StDtype::F8_E4M3 &&
                                     (s13->dtype == StDtype::U8 || s13->dtype == StDtype::F8_E8M0) &&
                                     (s2->dtype == StDtype::U8 || s2->dtype == StDtype::F8_E8M0))
                                  : (w13->dtype == StDtype::U8 && w2->dtype == StDtype::U8 &&
                                     s13->dtype == StDtype::F8_E4M3 && s2->dtype == StDtype::F8_E4M3);
            if (!dt_ok) { err = "inkling2: bad expert dtypes at layer " + std::to_string(l); return false; }
        }
    }
    return true;
}

bool read_f32_or_bf16(const SafetensorsDir& dir, const std::string& hf, uint64_t expected, std::vector<float>& out, std::string& err) {
    const ShardTensor* st = dir.find_raw(hf);
    if (!st || (st->dtype != StDtype::F32 && st->dtype != StDtype::BF16) || st->nbytes != expected * (st->dtype == StDtype::F32 ? 4ull : 2ull)) {
        err = "inkling2: tensor '" + hf + "' missing, wrong dtype, or size mismatch"; return false;
    }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(hf, raw, err)) return false;
    out.resize((size_t) expected);
    if (st->dtype == StDtype::F32) std::memcpy(out.data(), raw.data(), raw.size());
    else for (uint64_t i = 0; i < expected; ++i) { uint16_t b = 0; std::memcpy(&b, raw.data() + i * 2, 2); out[(size_t) i] = bf16_bits_to_f32(b); }
    for (float v : out) if (!std::isfinite(v)) { err = "inkling2: non-finite value in '" + hf + "'"; return false; }
    return true;
}

class Inkling2LayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "inkling2"; }
    Match match_config(const Json& cfg, const SafetensorsDir& dir, std::string& err) const override {
        const std::string rt = js(cfg, "model_type"), tt = js(text_cfg_of(cfg), "model_type");
        if (rt != "inkling2_loop" && rt != "inkling2_loop_text" && tt != "inkling2_loop_text") return Match::No;
        ParsedGeo g; std::vector<bool> mx;
        return (parse_geo(cfg, g, err) && parse_layer_schemes(dir, g, mx, err)) ? Match::Yes : Match::Reject;
    }
    bool populate_dir(const SafetensorsDir&, const Json& cfg, DirSummary& out, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        out.arch = "inkling2"; out.n_layers = g.n_layers; out.n_embd = g.h; out.n_vocab = g.unpadded_vocab;
        out.n_experts = g.n_expert; out.n_experts_used = g.n_used; out.moe_ff = g.ff; out.layer_prefix = "model.llm.";
        return true;
    }
    bool build_virtual_gguf(const SafetensorsDir&, const Json& cfg, VirtualGguf& view, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        view.no_mmap = true; auto& M = view.meta; const std::string A = "inkling2.";
        M["general.architecture"] = mv_str("inkling2");
        for (const auto& [k, v] : std::initializer_list<std::pair<const char*, int>>{
                 {"block_count", g.n_layers}, {"context_length", g.context}, {"embedding_length", g.h}, {"vocab_size", g.vocab},
                 {"attention.head_count", g.n_head}, {"attention.head_count_kv", g.n_kv}, {"attention.key_length", g.hd},
                 {"attention.sliding_window", g.window}, {"attention.relative_length", g.d_rel}, {"attention.relative_extent", g.rel_extent},
                 {"attention.log_scale_floor", g.log_floor}, {"shortconv.l_cache", g.conv}, {"attn_res.block_size", g.block},
                 {"expert_count", g.n_expert}, {"expert_used_count", g.n_used}, {"expert_feed_forward_length", g.ff},
                 {"loop.start", g.core_start}, {"loop.end", g.core_end}, {"loop.count", g.passes}, {"loop.gate_rank", g.gate_rank},
                 {"image_token_id", g.image_token}}) M[A + k] = mv_u32((uint32_t) v);
        for (const auto& [k, v] : std::initializer_list<std::pair<const char*, float>>{
                 {"attention.layer_norm_rms_epsilon", g.rms_eps}, {"attention.qk_clip", g.qk_clip}, {"attention.relative_clip", g.rel_clip},
                 {"attention.log_scale_alpha", g.log_alpha}, {"expert_weights_scale", g.route_scale}, {"expert_gate_softcap", g.gate_softcap},
                 {"expert_up_softcap", g.up_softcap}, {"final_logit_softcapping", g.logit_softcap}}) M[A + k] = mv_f32(v);
        MetaValue swa; swa.type = MetaType::ARRAY; swa.elem = MetaType::BOOL; swa.count = (uint64_t) g.n_layers;
        for (bool b : g.swa) swa.items.push_back(mv_bool(b));
        M[A + "attention.sliding_window_pattern"] = std::move(swa);
        MetaValue toks; toks.type = MetaType::ARRAY; toks.elem = MetaType::STRING; toks.count = (uint64_t) g.unpadded_vocab;
        M["tokenizer.ggml.tokens"] = std::move(toks);

        const uint64_t E = (uint64_t) g.h, V = (uint64_t) g.unpadded_vocab, qd = (uint64_t) g.n_head * g.hd;
        const uint64_t kd = (uint64_t) g.n_kv * g.hd, rd = (uint64_t) g.n_head * g.d_rel, ck = (uint64_t) g.conv, rk = (uint64_t) g.gate_rank;
        auto add = [&](std::string n, uint32_t tid, std::vector<uint64_t> sh) { view.tensors.push_back({std::move(n), std::move(sh), tid, 0}); };
        add("token_embd.weight", kTypeBf16, {E, V}); add("output.weight", kTypeBf16, {E, V});
        for (const char* n : {"token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"}) add(n, kTypeF32, {E});
        for (int l = 0; l < g.n_layers; ++l) {
            const std::string b = "blk." + std::to_string(l) + "."; const bool full = !g.swa[(size_t) l];
            for (const auto& [n, r] : std::initializer_list<std::pair<const char*, uint64_t>>{
                     {"attn_q.weight", qd}, {"attn_k.weight", kd}, {"attn_v.weight", kd}, {"attn_rel.weight", rd},
                     {"attn_gate.weight", qd}, {"attn_sink.weight", (uint64_t) g.n_head}}) add(b + n, kTypeBf16, {E, r});
            add(b + "attn_output.weight", kTypeBf16, {qd, E});
            if (full) {
                for (const char* n : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}) add(b + n, kTypeF32, {E});
                for (const char* n : {"attn_k_conv_proj.weight", "attn_v_conv_proj.weight"}) add(b + n, kTypeBf16, {E, (uint64_t) g.n_kv * ck});
            } else add(b + "attn_norm.weight", kTypeF32, {E});
            add(b + "attn_q_clip.weight", kTypeF32, {(uint64_t) g.hd, (uint64_t) g.n_head}); add(b + "attn_rel_clip.weight", kTypeF32, {(uint64_t) g.d_rel, (uint64_t) g.n_head});
            add(b + "attn_rel_bias.weight", kTypeF32, {(uint64_t) g.rel_extent, (uint64_t) g.d_rel});
            for (const char* n : {"attn_k_conv.weight", "attn_v_conv.weight"}) add(b + n, kTypeF32, {ck, kd});
            for (const char* n : {"attn_post_conv.weight", "ffn_post_conv.weight"}) add(b + n, kTypeF32, {ck, E});
            if (l > 0) add(b + "attn_res_query.weight", kTypeF32, full ? std::vector<uint64_t>{E, 3} : std::vector<uint64_t>{E});
            add(b + "ffn_res_query.weight", kTypeF32, {E}); add(b + "ffn_norm.weight", kTypeF32, {E});
            add(b + "ffn_gate_inp.weight", kTypeF32, {E, (uint64_t) g.n_expert}); add(b + "exp_probs_b.bias", kTypeF32, {(uint64_t) g.n_expert});
            if (l >= g.core_start && l < g.core_end) {
                add(b + "loop_msg_query.weight", kTypeF32, {E, 4});
                for (const char* sn : {"q", "k", "v", "ffn"}) {
                    const std::string c = b + "loop_" + sn + "_ctrl_";
                    add(c + "down.weight", kTypeBf16, {2 * E, rk}); add(c + "gain.weight", kTypeBf16, {rk, E}); add(c + "forget.weight", kTypeBf16, {rk, E});
                }
            }
        }
        return true;
    }
    bool build_pack_meta(const SafetensorsDir& dir, const Json& cfg, Json& out_meta,
                         std::vector<ModelFile::Section>& sections, std::string& err) const override {
        ParsedGeo g; std::vector<bool> is_mx; VirtualGguf view;
        if (!parse_geo(cfg, g, err) || !parse_layer_schemes(dir, g, is_mx, err) || !build_virtual_gguf(dir, cfg, view, err)) return false;
        out_meta = Json{}; out_meta.type = Json::Type::Object; out_meta.members["arch"] = mv_to_json(mv_str("inkling2"));
        Json kv; kv.type = Json::Type::Object;
        for (const auto& [k, v] : view.meta) kv.members[k] = mv_to_json(v);
        out_meta.members["gguf_kv"] = std::move(kv);
        Json tensors; tensors.type = Json::Type::Object;
        for (const TensorInfo& ti : view.tensors) {
            Json tj, sh; tj.type = Json::Type::Object; sh.type = Json::Type::Array;
            uint64_t ne = 1; for (uint64_t d : ti.shape) { ne *= d; sh.items.push_back(j_int(d)); }
            sh.count = sh.items.size();
            tj.members["type_id"] = j_int(ti.type); tj.members["offset"] = j_int(0);
            tj.members["bytes"] = j_int(ne * (ti.type == kTypeBf16 ? 2ull : 4ull)); tj.members["shape"] = std::move(sh);
            tensors.members[ti.name] = std::move(tj);
        }
        out_meta.members["tensors"] = std::move(tensors);
        uint64_t off = 0; std::string body;
        for (int l = 0; l < g.n_layers; ++l) {
            RepackSpec rs; rs.mode = is_mx[(size_t) l] ? RepackMode::Mxfp8Type46FusedEvenOdd : RepackMode::Nvfp4Type40FusedEvenOdd; rs.hidden = g.h; rs.ff = g.ff;
            const uint64_t bb = repack_blob_bytes(rs); const uint32_t ty = is_mx[(size_t) l] ? kTypeMxfp8 : kTypeNvfp4;
            body += std::to_string(l) + " " + std::to_string(ty) + " " + std::to_string(ty) + " " + std::to_string(off) + " " + std::to_string(bb) + "\n";
            off += bb * (uint64_t) g.n_expert;
        }
        std::string layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(g.n_expert) + ", total " + std::to_string(off) + ")\n" + body;
        sections.push_back(ModelFile::Section{"experts.layout", 0, layout.size(), dir.root(), std::make_shared<std::vector<uint8_t>>(layout.begin(), layout.end())});
        return true;
    }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json& cfg) const override {
        TokenizerLayoutOptions o; o.pre = "inkling2"; o.expected_split_regex = kInkling2Split;
        o.allow_ignore_merges = true; o.angle_pipe_specials = true; o.compat_subdir_fallback = false;
        o.unpadded_vocab_size = ji(text_cfg_of(cfg), "unpadded_vocab_size", ji(text_cfg_of(cfg), "vocab_size", 0));
        return o;
    }
};
}  // namespace
void register_safetensors_provider() { core::register_safetensors_provider(std::make_unique<Inkling2LayoutProvider>()); }

std::string hf_tensor_name(const SafetensorsDir&, int layer_count, const std::vector<bool>& swa, const std::string& g) {
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, const char*>>{
             {"token_embd.weight", "model.llm.embed.weight"}, {"token_embd_norm.weight", "model.llm.embed_norm.weight"},
             {"output_norm.weight", "model.llm.norm.weight"}, {"output.weight", "model.llm.unembed.weight"},
             {"output_res_query.weight", "model.llm.attn_res.output_query"}}) if (g == k) return v;
    if (!g.starts_with("blk.")) return {};
    const size_t dot = g.find('.', 4); int l = -1;
    if (dot == std::string::npos || !parse_nonneg_int(std::string_view(g).substr(4, dot - 4), l) || l < 0 || l >= layer_count || (size_t) l >= swa.size()) return {};
    const std::string t = g.substr(dot + 1), lp = "model.llm.layers." + std::to_string(l) + "."; const bool full = !swa[(size_t) l];
    if (t == "attn_res_query.weight") return l > 0 ? "model.llm.attn_res.attn_queries." + std::to_string(l - 1) : "";
    if (t == "ffn_res_query.weight") return "model.llm.attn_res.mlp_queries." + std::to_string(l);
    if (t == "attn_k_conv.weight") return lp + (full ? "attn.k_sconv.static_w" : "attn.k_sconv.weight");
    if (t == "attn_v_conv.weight") return lp + (full ? "attn.v_sconv.static_w" : "attn.v_sconv.weight");
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, const char*>>{
             {"attn_q.weight", "attn.wq_du.weight"}, {"attn_k.weight", "attn.wk_dv.weight"}, {"attn_v.weight", "attn.wv_dv.weight"},
             {"attn_rel.weight", "attn.wr_du.weight"}, {"attn_gate.weight", "attn.gate_attn.weight"}, {"attn_sink.weight", "attn.attn_sink_proj.weight"},
             {"attn_output.weight", "attn.wo_ud.weight"}, {"attn_q_clip.weight", "attn.q_l2_clip.scale"}, {"attn_rel_clip.weight", "attn.rel_l2_clip.scale"},
             {"attn_rel_bias.weight", "attn.rel_logits_proj.proj"}, {"attn_k_conv_proj.weight", "attn.k_sconv.weight_proj"},
             {"attn_v_conv_proj.weight", "attn.v_sconv.weight_proj"}, {"attn_norm.weight", "attn_norm.weight"},
             {"attn_q_inp_norm.weight", "q_input_norm.weight"}, {"attn_k_inp_norm.weight", "k_input_norm.weight"},
             {"attn_v_inp_norm.weight", "v_input_norm.weight"}, {"attn_post_conv.weight", "attn_sconv.weight"},
             {"ffn_post_conv.weight", "mlp_sconv.weight"}, {"ffn_norm.weight", "mlp_norm.weight"},
             {"ffn_gate_inp.weight", "mlp.gate.weight"}, {"exp_probs_b.bias", "mlp.gate.bias"}}) if (t == k) return lp + v;
    static constexpr const char *kG[4] = {"q", "k", "v", "ffn"}, *kH[4] = {"attn", "k", "v", "mlp"};
    for (int s = 0; s < 4; ++s)
        for (const char* part : {"down", "gain", "forget"})
            if (t == std::string("loop_") + kG[s] + "_ctrl_" + part + ".weight") return lp + "controllers." + kH[s] + "." + part + "_weight";
    return {};
}

bool read_st_f32_tensor(const SafetensorsDir& dir, const std::vector<bool>& swa, int loop_start, int loop_end,
                        int n_embd, int conv_k, const std::string& gguf_name, uint64_t expected_floats, float* out, std::string& err) {
    if (gguf_name.starts_with("blk.") && gguf_name.ends_with(".loop_msg_query.weight")) {
        const size_t dot = gguf_name.find('.', 4); int l = -1;
        if (dot == std::string::npos || !parse_nonneg_int(std::string_view(gguf_name).substr(4, dot - 4), l)) { err = "inkling2: bad loop_msg_query name"; return false; }
        const int n_core = loop_end - loop_start, ci = l - loop_start;
        if (ci < 0 || ci >= n_core || expected_floats != 4ull * (uint64_t) n_embd) { err = "inkling2: bad loop_msg_query range"; return false; }
        std::vector<float> q, kv; const uint64_t tot = (uint64_t) (2 * n_core) * (uint64_t) n_embd;
        if (!read_f32_or_bf16(dir, "model.llm.middle_cycle_cross_pass_queries", tot, q, err) ||
            !read_f32_or_bf16(dir, "model.llm.middle_cycle_cross_pass_kv_queries", tot, kv, err)) return false;
        const size_t h = (size_t) n_embd;
        std::memcpy(out, q.data() + (size_t) (2 * ci) * h, h * 4); std::memcpy(out + h, kv.data() + (size_t) (2 * ci) * h, h * 4);
        std::memcpy(out + 2 * h, kv.data() + (size_t) (2 * ci + 1) * h, h * 4); std::memcpy(out + 3 * h, q.data() + (size_t) (2 * ci + 1) * h, h * 4);
        return true;
    }
    const std::string hf = hf_tensor_name(dir, (int) swa.size(), swa, gguf_name);
    std::vector<float> tmp;
    if (hf.empty() || !read_f32_or_bf16(dir, hf, expected_floats, tmp, err)) { if (err.empty()) err = "inkling2: unknown HF mapping for " + gguf_name; return false; }
    if (hf.ends_with(".static_w")) {
        if (conv_k <= 0 || expected_floats % (uint64_t) conv_k != 0) { err = "inkling2: bad flip shape"; return false; }
        const size_t K = (size_t) conv_k, C = (size_t) (expected_floats / K);
        for (size_t c = 0; c < C; ++c) for (size_t k = 0; k < K; ++k) out[c * K + k] = tmp[(K - 1 - k) * C + c];
    } else std::memcpy(out, tmp.data(), (size_t) expected_floats * 4);
    return true;
}

bool build_st_expert_specs(const SafetensorsDir& dir, int n_layers, int n_expert, int h, int ff,
                           std::vector<std::vector<RepackExpertSpec>>& specs, std::string& err) {
    ParsedGeo g; g.n_layers = n_layers; g.n_expert = n_expert; g.h = h; g.ff = ff;
    std::vector<bool> is_mx; if (!parse_layer_schemes(dir, g, is_mx, err)) return false;
    specs.assign((size_t) n_layers, {});
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        const ShardTensor *w13 = dir.find_raw(p + "w13_weight"), *s13 = dir.find_raw(p + "w13_weight_scale"),
                          *w2 = dir.find_raw(p + "w2_weight"), *s2 = dir.find_raw(p + "w2_weight_scale");
        const bool mx = is_mx[(size_t) l]; std::vector<float> amax13, amax2; float den13 = 1.0f, den2 = 1.0f;
        if (!mx && (!read_f32_or_bf16(dir, p + "w13_weight_amax", (uint64_t) n_expert, amax13, err) ||
                    !read_f32_or_bf16(dir, p + "w2_weight_amax", (uint64_t) n_expert, amax2, err) ||
                    !dir.read_raw_scalar_f32(p + "w13_weight_outer_scale_denominator", den13, err) ||
                    !dir.read_raw_scalar_f32(p + "w2_weight_outer_scale_denominator", den2, err))) return false;
        const uint64_t c13 = (uint64_t) ff * h * (mx ? 2ull : 1ull), sc13 = (uint64_t) ff * (h / (mx ? 16 : 8));
        const uint64_t c2 = (uint64_t) h * (mx ? ff : ff / 2), sc2 = (uint64_t) h * (ff / (mx ? 32 : 16));
        if (!dir.metadata_only() && (w13->nbytes != (uint64_t) n_expert * c13 || s13->nbytes != (uint64_t) n_expert * sc13 ||
                                     w2->nbytes != (uint64_t) n_expert * c2 || s2->nbytes != (uint64_t) n_expert * sc2)) { err = "inkling2: expert byte size mismatch"; return false; }
        specs[(size_t) l].resize((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            RepackExpertSpec& sp = specs[(size_t) l][(size_t) e];
            sp.repack.mode = mx ? RepackMode::Mxfp8Type46FusedEvenOdd : RepackMode::Nvfp4Type40FusedEvenOdd; sp.repack.hidden = h; sp.repack.ff = ff;
            if (!mx) {
                const float s_gu = amax13[(size_t) e] / den13, s_d = amax2[(size_t) e] / den2;
                if (!std::isfinite(s_gu) || s_gu <= 0.0f || !std::isfinite(s_d) || s_d <= 0.0f) { err = "inkling2: invalid amax/denom"; return false; }
                sp.repack.ws2[0] = sp.repack.ws2[1] = s_gu; sp.repack.ws2[2] = s_d;
            }
            sp.raw_bytes = repack_raw_bytes(sp.repack); sp.blob_bytes = repack_blob_bytes(sp.repack); sp.n_slices = 4;
            sp.slices[0] = {w13->shard_idx, w13->data_offset + (uint64_t) e * c13, 0, c13};
            sp.slices[1] = {s13->shard_idx, s13->data_offset + (uint64_t) e * sc13, c13, sc13};
            sp.slices[2] = {w2->shard_idx, w2->data_offset + (uint64_t) e * c2, c13 + sc13, c2};
            sp.slices[3] = {s2->shard_idx, s2->data_offset + (uint64_t) e * sc2, c13 + sc13 + c2, sc2};
        }
    }
    return true;
}

}  // namespace basalt::models::inkling2
