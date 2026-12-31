// src/models/deepseek41/safetensors_layout.cpp - pure-host HF .safetensors layout provider & zero-quant transforms.
#include "models/deepseek41/safetensors_layout.hpp"

#include "basalt/core/safetensors_provider.hpp"
#include "models/deepseek41/engram_synth.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <set>
#include <string_view>
#include <utility>
namespace basalt::models::deepseek41 {
namespace {
using namespace basalt::core;
constexpr uint32_t kTypeF32 = 0, kTypeBf16 = 30, kTypeF8Rows = 43, kTypeMxfp8 = 46;
constexpr uint64_t kEngramRowValues = 256, kEngramRowBytes = 264;
int ji(const Json& o, const char* k, int d = 0) { const Json* v = o.get(k); return v && v->is_number() ? (int) v->i64() : d; }
int64_t ji64(const Json& o, const char* k, int64_t d = 0) { const Json* v = o.get(k); return v && v->is_number() ? v->i64() : d; }
double jd(const Json& o, const char* k, double d = 0.0) { const Json* v = o.get(k); return v && v->is_number() ? v->num() : d; }
std::string js(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return v && v->is_string() ? v->s : std::string(d); }
bool jb(const Json& o, const char* k, bool d) { const Json* v = o.get(k); return v && v->type == Json::Type::Bool ? v->b : d; }
const Json& text_cfg_of(const Json& r) { const Json* tc = r.get("text_config"); return (tc && tc->is_object()) ? *tc : r; }
MetaValue mv_u(MetaType t, uint64_t u) { MetaValue m; m.type = t; m.u = u; return m; }
MetaValue mv_i(int32_t v) { return mv_u(MetaType::I32, (uint64_t) (int64_t) v); }
MetaValue mv_f(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_s(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
Json j_int(uint64_t u) { Json j; j.type = Json::Type::Int; j.u = u; return j; }
Json j_str(std::string s) { Json j; j.type = Json::Type::String; j.s = std::move(s); return j; }
Json mv_to_json(const MetaValue& v) {
    Json j;
    if (v.type == MetaType::STRING) { j.type = Json::Type::String; j.s = v.s; }
    else if (v.type == MetaType::F32 || v.type == MetaType::F64) { j.type = Json::Type::Float; j.f = v.f; }
    else if (v.type == MetaType::BOOL) { j.type = Json::Type::Bool; j.b = v.u != 0; }
    else if (v.type == MetaType::I32 || v.type == MetaType::I64) { const int64_t sv = (int64_t) v.u; j.type = Json::Type::Int; j.neg = sv < 0; j.u = sv < 0 ? (0ull - (uint64_t) sv) : (uint64_t) sv; }
    else if (v.type == MetaType::ARRAY) { j.type = Json::Type::Array; j.count = v.count; for (const auto& it : v.items) j.items.push_back(mv_to_json(it)); }
    else { j.type = Json::Type::Int; j.u = v.u; }
    return j;
}
bool parse_nonneg_int(std::string_view sv, int& out) {
    if (sv.empty()) return false;
    int v = 0; for (char c : sv) { if (c < '0' || c > '9' || v > 10000000) return false; v = v * 10 + (c - '0'); }
    out = v; return true;
}

enum class FormKind : uint8_t { Auto, F32, Bf16 };
struct MapPair { const char* hf; const char* gguf; FormKind kind; };
static constexpr MapPair kLayerMap[] = {
    {"attn.attn_sink", "attn_sinks.weight", FormKind::F32}, {"attn.wq_a.weight", "attn_q_a.weight", FormKind::Auto}, {"attn.wq_b.weight", "attn_q_b.weight", FormKind::Auto},
    {"attn.q_norm.weight", "attn_q_a_norm.weight", FormKind::F32}, {"attn.wkv.weight", "attn_kv.weight", FormKind::Auto}, {"attn.kv_norm.weight", "attn_kv_a_norm.weight", FormKind::F32},
    {"attn.wo_a.weight", "attn_output_a.weight", FormKind::Auto}, {"attn.wo_b.weight", "attn_output_b.weight", FormKind::Auto},
    {"attn.compressor.wkv.weight", "attn_compressor_kv.weight", FormKind::Bf16}, {"attn.compressor.wgate.weight", "attn_compressor_gate.weight", FormKind::Bf16},
    {"attn.compressor.norm.weight", "attn_compressor_norm.weight", FormKind::F32}, {"attn.indexer.wq_b.weight", "indexer.attn_q_b.weight", FormKind::Bf16},
    {"attn.indexer.wk.weight", "indexer.attn_k.weight", FormKind::Bf16}, {"attn.indexer.k_norm.weight", "indexer.k_norm.weight", FormKind::F32},
    {"attn.indexer.weights_proj.weight", "indexer.proj.weight", FormKind::Bf16}, {"attn_norm.weight", "attn_norm.weight", FormKind::F32},
    {"ffn_norm.weight", "ffn_norm.weight", FormKind::F32}, {"ffn.gate.weight", "ffn_gate_inp.weight", FormKind::F32}, {"ffn.gate.bias", "exp_probs_b.bias", FormKind::F32},
    {"ffn.gate.bias_vl", "exp_probs_b_vl.bias", FormKind::F32}, {"ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight", FormKind::Auto},
    {"ffn.shared_experts.w3.weight", "ffn_up_shexp.weight", FormKind::Auto}, {"ffn.shared_experts.w2.weight", "ffn_down_shexp.weight", FormKind::Auto},
    {"engram.wkv.weight", "engram_kv.weight", FormKind::Auto}, {"hc_attn_fn", "hc_attn_fn.weight", FormKind::F32}, {"hc_attn_base", "hc_attn_base.weight", FormKind::F32},
    {"hc_attn_scale", "hc_attn_scale.weight", FormKind::F32}, {"hc_ffn_fn", "hc_ffn_fn.weight", FormKind::F32}, {"hc_ffn_base", "hc_ffn_base.weight", FormKind::F32},
    {"hc_ffn_scale", "hc_ffn_scale.weight", FormKind::F32},
};

struct ParsedGeo {
    int n_layers = 0, h = 0, ff = 0, vocab = 0, n_expert = 0, n_used = 0, hc_mult = 4, engram_max_ngram = 4, engram_n_heads = 8;
    uint64_t engram_vocab_size = 0, engram_cvocab = 0;
    std::vector<int> engram_layers; std::vector<uint64_t> engram_num_emb;
};
bool parse_geo(const Json& root, ParsedGeo& g, std::string& err) {
    const Json& tc = text_cfg_of(root);
    if (js(tc, "scoring_func") != "sqrtsoftplus" || js(tc, "hidden_act", "silu") != "silu") { err = "deepseek41: router must be sqrtsoftplus and silu"; return false; }
    const Json* rs = tc.get("rope_scaling");
    if (!rs || !rs->is_object()) { err = "deepseek41: missing rope_scaling"; return false; }
    g.n_layers = ji(tc, "num_hidden_layers"); g.h = ji(tc, "hidden_size"); g.ff = ji(tc, "moe_intermediate_size");
    g.vocab = ji(tc, "vocab_size"); g.n_expert = ji(tc, "n_routed_experts"); g.n_used = ji(tc, "num_experts_per_tok");
    g.hc_mult = ji(tc, "hc_mult", 4); g.engram_max_ngram = ji(tc, "engram_max_ngram_size", 4);
    g.engram_n_heads = ji(tc, "engram_n_heads", 8); g.engram_vocab_size = (uint64_t) ji64(tc, "engram_vocab_size");
    g.engram_cvocab = (uint64_t) ji64(tc, "engram_compressed_vocab_size");
    if (const Json* a = tc.get("engram_layer_ids"); a && a->is_array()) for (const Json& x : a->items) g.engram_layers.push_back((int) x.i64());
    if (const Json* a = tc.get("engram_num_embeddings"); a && a->is_array()) for (const Json& x : a->items) g.engram_num_emb.push_back(x.u64());
    if (g.n_layers <= 0 || g.h <= 0 || g.h % 32 != 0 || g.ff <= 0 || g.ff % 32 != 0 || g.vocab <= 0 || g.n_expert <= 0 || g.n_used <= 0 || g.n_used > 8 || g.n_used > g.n_expert ||
        g.engram_layers.empty() || g.engram_layers.size() != g.engram_num_emb.size() || ji(tc, "engram_head_dim", 256) != (int) kEngramRowValues || g.engram_vocab_size == 0 || g.engram_cvocab == 0) { err = "deepseek41: invalid geometry"; return false; }
    return true;
}
bool check_release_format(const SafetensorsDir& dir, const ParsedGeo& g, std::string& err) {
    const ShardTensor *emb = dir.find_raw("embed.weight"), *hd = dir.find_raw("head.weight"), *nm = dir.find_raw("norm.weight"),
                      *ew = dir.find_raw("layers.0.ffn.experts.0.w1.weight"), *es = dir.find_raw("layers.0.ffn.experts.0.w1.scale");
    if (!emb || !hd || !nm || !ew || !es) { err = "deepseek41: requires official MXFP4+FP8 release layout"; return false; }
    if (!dir.metadata_only() && (emb->dtype != StDtype::BF16 || hd->dtype != StDtype::BF16 || (nm->dtype != StDtype::BF16 && nm->dtype != StDtype::F32) ||
                                 ew->dtype != StDtype::I8 || es->dtype != StDtype::F8_E8M0)) { err = "deepseek41: expected BF16 embed/head and I8+F8_E8M0 experts"; return false; }
    for (int l : g.engram_layers) {
        const std::string p = "layers." + std::to_string(l) + ".engram.embed.";
        const ShardTensor *w = dir.find_raw(p + "weight"), *s = dir.find_raw(p + "scale");
        if (!w || !s || (!dir.metadata_only() && (w->dtype != StDtype::F8_E4M3 || s->dtype != StDtype::F8_E8M0))) { err = "deepseek41: bad Engram at layer " + std::to_string(l); return false; }
    }
    return true;
}

struct DenseEntry { std::string gguf; uint32_t type_id = 0; std::vector<uint64_t> shape; uint64_t bytes = 0, offset = 0; };
bool collect_dense_entries(const SafetensorsDir& dir, const ParsedGeo& g, std::vector<DenseEntry>& out, std::string& err) {
    out.clear(); std::set<int> gate_q, gate_k;
    auto push_one = [&](const std::string& gname, const std::string& hf, const ShardTensor& st, FormKind fk) -> bool {
        if (dir.metadata_only()) {
            const bool has_sc = hf.ends_with(".weight") && dir.find_raw(hf.substr(0, hf.size() - 7) + ".scale") != nullptr;
            const uint32_t tid = fk == FormKind::F32 ? kTypeF32 : (fk == FormKind::Bf16 ? kTypeBf16 : (has_sc ? kTypeMxfp8 : kTypeBf16));
            out.push_back({gname, tid, {1}, tid == kTypeF32 ? 4ull : (tid == kTypeBf16 ? 2ull : 132ull), 0}); return true;
        }
        std::vector<uint64_t> ne; uint64_t elems = 1;
        for (size_t i = st.shape.size(); i-- > 0;) { ne.push_back(st.shape[i]); elems *= st.shape[i]; }
        uint32_t tid = 0; uint64_t nb = 0;
        if (fk == FormKind::F32) { if (st.dtype != StDtype::F32 && st.dtype != StDtype::BF16) { err = "deepseek41: " + gname + " must be F32/BF16"; return false; } tid = kTypeF32; nb = elems * 4ull; }
        else if (fk == FormKind::Bf16) { if (st.dtype != StDtype::F8_E4M3 && st.dtype != StDtype::BF16) { err = "deepseek41: " + gname + " must be FP8/BF16"; return false; } tid = kTypeBf16; nb = elems * 2ull; }
        else if (st.dtype == StDtype::F8_E4M3) { if (st.shape.size() != 2 || st.shape[1] % 128 != 0) { err = "deepseek41: " + hf + " FP8 cols % 128"; return false; } tid = kTypeMxfp8; nb = st.shape[0] * (st.shape[1] / 128ull) * 132ull; }
        else if (st.dtype == StDtype::BF16 || st.dtype == StDtype::F32) { tid = st.dtype == StDtype::BF16 ? kTypeBf16 : kTypeF32; nb = elems * (st.dtype == StDtype::BF16 ? 2ull : 4ull); }
        else { err = "deepseek41: unsupported dtype on " + hf; return false; }
        out.push_back({gname, tid, std::move(ne), nb, gname == "token_embd.weight" ? st.data_offset : 0ull}); return true;
    };
    for (const auto& [nsv, st] : dir.raw_tensors().items) {
        const std::string name(nsv);
        if (name.starts_with("mtp.") || name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_")) continue;
        if (name.ends_with(".scale") && dir.find_raw(name.substr(0, name.size() - 6) + ".weight")) continue;
        if (name == "embed.weight" || name == "head.weight" || name == "norm.weight") {
            const bool is_norm = name == "norm.weight";
            if (!push_one(name == "embed.weight" ? "token_embd.weight" : (is_norm ? "output_norm.weight" : "output.weight"), name, st, is_norm ? FormKind::F32 : FormKind::Auto)) return false;
            continue;
        }
        if (!name.starts_with("layers.")) continue;
        const size_t dot = name.find('.', 7); int l = -1;
        if (dot == std::string::npos || !parse_nonneg_int(std::string_view(name).substr(7, dot - 7), l) || l < 0 || l >= g.n_layers) continue;
        const std::string_view rest = std::string_view(name).substr(dot + 1);
        if (rest.starts_with("ffn.experts.") || rest == "engram.embed.weight" || rest == "engram.embed.scale") continue;
        if (rest == "engram.q_weight" || rest == "engram.k_weight") { (rest[7] == 'q' ? gate_q : gate_k).insert(l); continue; }
        for (const MapPair& mp : kLayerMap)
            if (rest == mp.hf) { if (!push_one("blk." + std::to_string(l) + "." + mp.gguf, name, st, mp.kind)) return false; break; }
    }
    if (gate_q != gate_k) { err = "deepseek41: incomplete engram q_weight/k_weight pair"; return false; }
    for (int l : gate_q) {
        const ShardTensor *q = dir.find_raw("layers." + std::to_string(l) + ".engram.q_weight"), *k = dir.find_raw("layers." + std::to_string(l) + ".engram.k_weight");
        if (!q || !k) { err = "deepseek41: missing engram gate tensor"; return false; }
        std::vector<uint64_t> ne; uint64_t elems = 1;
        if (dir.metadata_only()) { ne = {(uint64_t) g.h, (uint64_t) g.hc_mult}; elems = (uint64_t) g.h * (uint64_t) g.hc_mult; }
        else for (size_t i = q->shape.size(); i-- > 0;) { ne.push_back(q->shape[i]); elems *= q->shape[i]; }
        out.push_back({"blk." + std::to_string(l) + ".engram_gate.weight", kTypeF32, std::move(ne), elems * 4ull, 0});
    }
    return true;
}

bool build_view_and_dense(const SafetensorsDir& dir, const Json& cfg, ParsedGeo& g, VirtualGguf& view, std::vector<DenseEntry>& dense, std::string& err) {
    if (!parse_geo(cfg, g, err) || !collect_dense_entries(dir, g, dense, err)) return false;
    std::vector<uint64_t> sizes, offs;
    if (!synthesize_engram_primes(g.engram_num_emb, g.engram_max_ngram, g.engram_n_heads, g.engram_vocab_size, sizes, offs, err)) return false;
    const std::vector<uint64_t> mults = synthesize_engram_multipliers(g.engram_layers, g.engram_max_ngram, g.engram_cvocab);
    const Json &tc = text_cfg_of(cfg), &rs = *tc.get("rope_scaling");
    view.no_mmap = true; auto& M = view.meta; const std::string P = "deepseek41.";
    M["general.architecture"] = mv_s("deepseek41"); M["general.sampling.temp"] = mv_f(1.0f); M["general.sampling.top_p"] = mv_f(1.0f); M["general.sampling.top_k"] = mv_i(0);
    static constexpr const char* kTcU32[][2] = {
        {"block_count", "num_hidden_layers"}, {"context_length", "max_position_embeddings"}, {"embedding_length", "hidden_size"},
        {"attention.head_count", "num_attention_heads"}, {"attention.head_count_kv", "num_key_value_heads"}, {"attention.key_length", "head_dim"},
        {"attention.value_length", "head_dim"}, {"rope.dimension_count", "qk_rope_head_dim"}, {"attention.q_lora_rank", "q_lora_rank"},
        {"attention.sliding_window", "sliding_window"}, {"attention.output_group_count", "o_groups"}, {"attention.output_lora_rank", "o_lora_rank"},
        {"expert_count", "n_routed_experts"}, {"expert_used_count", "num_experts_per_tok"}, {"expert_shared_count", "n_shared_experts"},
        {"expert_feed_forward_length", "moe_intermediate_size"}, {"attention.indexer.head_count", "index_n_heads"}, {"attention.indexer.key_length", "index_head_dim"},
        {"attention.indexer.top_k", "index_topk"}, {"hash_layer_count", "num_hash_layers"}, {"engram.vocab_size", "engram_vocab_size"},
        {"engram.compressed_vocab_size", "engram_compressed_vocab_size"},
    };
    for (const auto& kv : kTcU32) M[P + kv[0]] = mv_u(MetaType::U32, (uint32_t) ji64(tc, kv[1]));
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, uint32_t>>{
             {"rope.scaling.original_context_length", (uint32_t) ji(rs, "original_max_position_embeddings", 65536)}, {"expert_gating_func", 4u},
             {"hyper_connection.count", (uint32_t) g.hc_mult}, {"hyper_connection.sinkhorn_iterations", (uint32_t) ji(tc, "hc_sinkhorn_iters", 20)},
             {"embedding_length_out", (uint32_t) (g.h * g.hc_mult)}, {"ple.ngram_size", (uint32_t) g.engram_max_ngram}, {"ple.heads_per_ngram", (uint32_t) g.engram_n_heads},
             {"embedding_length_per_layer_input", (uint32_t) kEngramRowValues}, {"engram.pad_token_id", (uint32_t) ji(tc, "engram_pad_token_id", 2)}})
        M[P + k] = mv_u(MetaType::U32, v);
    const std::string rt = js(rs, "rope_type", js(rs, "type", "yarn").c_str());
    M[P + "rope.scaling.type"] = mv_s(rt.empty() ? "yarn" : rt); M[P + "expert_weights_norm"] = mv_u(MetaType::BOOL, jb(tc, "norm_topk_prob", true) ? 1u : 0u);
    for (const auto& [k, v] : std::initializer_list<std::pair<const char*, double>>{
             {"rope.scaling.factor", jd(rs, "factor", 16.0)}, {"rope.scaling.yarn_beta_fast", jd(rs, "beta_fast", 32.0)}, {"rope.scaling.yarn_beta_slow", jd(rs, "beta_slow", 1.0)},
             {"rope.freq_base", jd(tc, "rope_theta", 10000.0)}, {"attention.compress_rope_freq_base", jd(tc, "compress_rope_theta", 160000.0)},
             {"attention.layer_norm_rms_epsilon", jd(tc, "rms_norm_eps", 1e-20)}, {"expert_weights_scale", jd(tc, "routed_scaling_factor", 1.0)}, {"hyper_connection.epsilon", jd(tc, "hc_eps", 1e-6)}})
        M[P + k] = mv_f((float) v);
    auto jarr = [&](const char* jk, MetaType et) {
        MetaValue m; m.type = MetaType::ARRAY; m.elem = et;
        if (const Json* a = tc.get(jk); a && a->is_array()) for (const Json& x : a->items) m.items.push_back(et == MetaType::I32 ? mv_i((int32_t) x.i64()) : mv_u(MetaType::U32, (uint32_t) x.i64()));
        m.count = m.items.size(); return m;
    };
    auto u64arr = [](const std::vector<uint64_t>& v) { MetaValue m; m.type = MetaType::ARRAY; m.elem = MetaType::U64; m.count = v.size(); for (uint64_t x : v) m.items.push_back(mv_u(MetaType::U64, x)); return m; };
    MetaValue cl; cl.type = MetaType::ARRAY; cl.elem = MetaType::F32; cl.count = (uint64_t) g.n_layers; cl.items.assign((size_t) g.n_layers, mv_f((float) jd(tc, "swiglu_limit", 10.0)));
    M[P + "swiglu_clamp_exp"] = cl; M[P + "swiglu_clamp_shexp"] = std::move(cl);
    M[P + "attention.compress_ratios"] = jarr("compress_ratios", MetaType::I32); M[P + "attention.kv_source_layers"] = jarr("kv_source_layer_ids", MetaType::U32);
    M[P + "attention.indexer.source_layers"] = jarr("index_source_layer_ids", MetaType::U32); M[P + "ple.layers"] = jarr("engram_layer_ids", MetaType::U32);
    M[P + "ple.layer_multipliers"] = u64arr(mults); M[P + "ple.head_offsets"] = u64arr(offs); M[P + "ple.head_vocab_sizes"] = u64arr(sizes);
    if (const int cand = ji(tc, "candidate_source_layer_id", -1); cand >= 0) {
        M[P + "attention.indexer.candidate_source_layer"] = mv_i(cand); M[P + "attention.indexer.candidate_top_k_blocks"] = mv_u(MetaType::U32, (uint32_t) ji(tc, "candidate_topk_blocks"));
        M[P + "attention.indexer.candidate_block_size"] = mv_u(MetaType::U32, (uint32_t) ji(tc, "candidate_block_size"));
    }
    MetaValue toks; toks.type = MetaType::ARRAY; toks.elem = MetaType::STRING; toks.count = (uint64_t) g.vocab; M["tokenizer.ggml.tokens"] = std::move(toks);
    for (const DenseEntry& d : dense) view.tensors.push_back({d.gguf, d.shape, d.type_id, d.offset});
    return true;
}
bool read_f32_vec(const SafetensorsDir& dir, const std::string& hf, std::vector<float>& out, std::string& err) {
    const ShardTensor* st = dir.find_raw(hf);
    if (!st || (st->dtype != StDtype::BF16 && st->dtype != StDtype::F32)) { err = "deepseek41: '" + hf + "' not BF16/F32"; return false; }
    std::vector<uint8_t> raw; if (!dir.read_raw_bytes(hf, raw, err)) return false;
    const size_t eb = st->dtype == StDtype::F32 ? 4u : 2u; if (raw.size() % eb != 0) { err = "deepseek41: bad byte size on " + hf; return false; }
    out.resize(raw.size() / eb);
    if (st->dtype == StDtype::F32) std::memcpy(out.data(), raw.data(), raw.size());
    else for (size_t i = 0; i < out.size(); ++i) { uint16_t b = 0; std::memcpy(&b, raw.data() + i * 2, 2); out[i] = bf16_bits_to_f32(b); }
    for (float v : out) if (!std::isfinite(v)) { err = "deepseek41: non-finite value in " + hf; return false; }
    return true;
}
class DeepSeek41LayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "deepseek41"; }
    Match match_config(const Json& cfg, const SafetensorsDir& dir, std::string& err) const override {
        const std::string rt = js(cfg, "model_type"), tt = js(text_cfg_of(cfg), "model_type");
        if (rt != "deepseek_v41" && tt != "deepseek_v41" && tt != "deepseek_v41_text") return Match::No;
        ParsedGeo g; return (parse_geo(cfg, g, err) && check_release_format(dir, g, err)) ? Match::Yes : Match::Reject;
    }
    bool populate_dir(const SafetensorsDir&, const Json& cfg, DirSummary& out, std::string& err) const override {
        ParsedGeo g; if (!parse_geo(cfg, g, err)) return false;
        out.arch = "deepseek41"; out.n_layers = g.n_layers; out.n_embd = g.h; out.n_vocab = g.vocab; out.n_experts = g.n_expert; out.n_experts_used = g.n_used; out.moe_ff = g.ff; out.layer_prefix = ""; return true;
    }
    bool build_virtual_gguf(const SafetensorsDir& dir, const Json& cfg, VirtualGguf& view, std::string& err) const override { ParsedGeo g; std::vector<DenseEntry> dense; return build_view_and_dense(dir, cfg, g, view, dense, err); }
    bool build_pack_meta(const SafetensorsDir& dir, const Json& cfg, Json& out_meta, std::vector<ModelFile::Section>& sections, std::string& err) const override {
        ParsedGeo g; VirtualGguf view; std::vector<DenseEntry> dense; std::vector<int32_t> token_map;
        if (!build_view_and_dense(dir, cfg, g, view, dense, err) || !check_release_format(dir, g, err) || !synthesize_engram_token_map_from_dir(dir.root(), g.vocab, g.engram_cvocab, token_map, err)) return false;
        uint64_t total_rows = 0; for (uint64_t r : g.engram_num_emb) total_rows += r;
        if (!dir.metadata_only()) { std::vector<StEngramShardSeg> segs; if (!build_st_engram_segments(dir, g.engram_layers, total_rows, segs, err)) return false; }
        out_meta = Json{}; out_meta.type = Json::Type::Object; out_meta.members["arch"] = j_str("deepseek41");
        Json kv, geo, eng, tens; kv.type = geo.type = eng.type = tens.type = Json::Type::Object;
        for (const auto& [k, v] : view.meta) {
            kv.members[k] = mv_to_json(v);
            if (k.starts_with("deepseek41.")) { const std::string sub = k.substr(11); ((sub.starts_with("ple.") || sub.starts_with("engram.") || sub == "embedding_length_per_layer_input") ? eng : geo).members[sub] = mv_to_json(v); }
        }
        eng.members["section"] = j_str("engram"); eng.members["tensor"] = j_str("per_layer_token_embd.weight"); eng.members["type"] = j_str("F8_E4M3_RAW");
        eng.members["type_id"] = j_int(kTypeF8Rows); eng.members["rows"] = j_int(total_rows); eng.members["row_values"] = j_int(kEngramRowValues);
        eng.members["row_bytes"] = j_int(kEngramRowBytes); eng.members["bytes"] = j_int(total_rows * kEngramRowBytes);
        auto set_t = [](Json& dst, uint32_t tid, uint64_t off, uint64_t bytes, const std::vector<uint64_t>& dims) {
            Json sh; dst.type = Json::Type::Object; sh.type = Json::Type::Array;
            for (uint64_t x : dims) sh.items.push_back(j_int(x));
            sh.count = sh.items.size(); dst.members["type_id"] = j_int(tid); dst.members["offset"] = j_int(off); dst.members["bytes"] = j_int(bytes); dst.members["shape"] = std::move(sh);
        };
        for (const DenseEntry& d : dense) set_t(tens.members[d.gguf], d.type_id, d.offset, d.bytes, d.shape);
        Json& ej = tens.members["per_layer_token_embd.weight"]; set_t(ej, kTypeF8Rows, 0, total_rows * kEngramRowBytes, {kEngramRowValues, total_rows}); ej.members["section"] = j_str("engram");
        out_meta.members["gguf_kv"] = std::move(kv); out_meta.members["geometry"] = std::move(geo); out_meta.members["engram"] = std::move(eng); out_meta.members["tensors"] = std::move(tens);
        RepackSpec rs{RepackMode::Mxfp4Type39, g.h, g.ff};
        const uint64_t bb = repack_blob_bytes(rs), tot = (uint64_t) g.n_layers * (uint64_t) g.n_expert * bb;
        std::string lay = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(g.n_expert) + ", total " + std::to_string(tot) + ")\n";
        for (int l = 0; l < g.n_layers; ++l) lay += std::to_string(l) + " 39 39 " + std::to_string((uint64_t) l * (uint64_t) g.n_expert * bb) + " " + std::to_string(bb) + "\n";
        sections.push_back(ModelFile::Section{"experts.layout", 0, lay.size(), dir.root(), std::make_shared<std::vector<uint8_t>>(lay.begin(), lay.end())});
        auto tmb = std::make_shared<std::vector<uint8_t>>(token_map.size() * sizeof(int32_t)); std::memcpy(tmb->data(), token_map.data(), tmb->size());
        sections.push_back(ModelFile::Section{"engram.token_map", 0, tmb->size(), dir.root(), std::move(tmb)});
        return true;
    }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override { TokenizerLayoutOptions o; o.pre = "joyai-llm"; o.fullwidth_specials = true; return o; }
};
}  // namespace

void register_safetensors_provider() { core::register_safetensors_provider(std::make_unique<DeepSeek41LayoutProvider>()); }
std::string st_embed_shard_path(const SafetensorsDir& dir) {
    const ShardTensor* e = dir.find_raw("embed.weight");
    return (e && e->shard_idx >= 0 && (size_t) e->shard_idx < dir.shard_paths().size()) ? dir.shard_paths()[(size_t) e->shard_idx] : std::string{};
}
bool read_st_engram_token_map(const ModelFile& file, std::vector<int32_t>& out, std::string& err) {
    std::vector<uint8_t> raw;
    if (!file.read("engram.token_map", raw, err) || raw.size() % sizeof(int32_t) != 0) { if (err.empty()) err = "deepseek41: invalid engram.token_map"; return false; }
    out.resize(raw.size() / sizeof(int32_t)); if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size()); return true;
}
std::string st_hf_tensor_name(const std::string& g) {
    if (g == "token_embd.weight") return "embed.weight";
    if (g == "output.weight") return "head.weight";
    if (g == "output_norm.weight") return "norm.weight";
    if (!g.starts_with("blk.")) return {};
    const size_t dot = g.find('.', 4); int l = -1;
    if (dot == std::string::npos || !parse_nonneg_int(std::string_view(g).substr(4, dot - 4), l)) return {};
    const std::string_view suf = std::string_view(g).substr(dot + 1);
    for (const MapPair& mp : kLayerMap) if (suf == mp.gguf) return "layers." + std::to_string(l) + "." + mp.hf;
    return {};
}
bool fp8_block_to_mxfp8(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t cols, uint8_t* out, std::string& err) {
    if (!codes || !scales || !out || rows <= 0 || cols <= 0 || cols % 128 != 0) { err = "deepseek41: invalid MXFP8 block shape"; return false; }
    const int64_t sc_rows = (rows + 31) / 32, sc_cols = cols / 32, nb = cols / 128;
    for (int64_t i = 0; i < sc_rows * sc_cols; ++i) if (scales[i] == 0xFFu) { err = "deepseek41: E8M0 scale is NaN (0xFF)"; return false; }
    for (int64_t i = 0; i < rows * cols; ++i) if ((codes[i] & 0x7Fu) == 0x7Fu) { err = "deepseek41: E4M3 code is NaN"; return false; }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t *cr = codes + (size_t) r * (size_t) cols, *sr = scales + (size_t) (r / 32) * (size_t) sc_cols;
        for (int64_t b = 0; b < nb; ++b) { std::memcpy(out, sr + (size_t) b * 4, 4); std::memcpy(out + 4, cr + (size_t) b * 128, 128); out += 132; }
    }
    return true;
}
bool fp8_block_to_bf16(const uint8_t* codes, const uint8_t* scales, int64_t rows, int64_t cols, uint16_t* out, std::string& err) {
    if (!codes || !scales || !out || rows <= 0 || cols <= 0) { err = "deepseek41: invalid FP8->BF16 block shape"; return false; }
    const int64_t sc_rows = (rows + 31) / 32, sc_cols = (cols + 31) / 32;
    for (int64_t i = 0; i < sc_rows * sc_cols; ++i) if (scales[i] == 0xFFu) { err = "deepseek41: E8M0 scale is NaN (0xFF)"; return false; }
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t *cr = codes + (size_t) r * (size_t) cols, *sr = scales + (size_t) (r / 32) * (size_t) sc_cols;
        for (int64_t c = 0; c < cols; ++c) {
            if ((cr[c] & 0x7Fu) == 0x7Fu) { err = "deepseek41: E4M3 code is NaN"; return false; }
            const float v = f8_e4m3_to_f32(cr[c]) * std::ldexp(1.0f, (int) sr[c / 32] - 127);
            uint32_t u = 0; std::memcpy(&u, &v, 4);
            if (!std::isfinite(v) || (u & 0xFFFFu) != 0) { err = "deepseek41: FP8 value not exact in BF16"; return false; }
            out[(size_t) r * (size_t) cols + (size_t) c] = (uint16_t) (u >> 16);
        }
    }
    return true;
}
bool engram_row_assemble(const void*, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err) {
    if (!codes || !scales || !out) { err = "deepseek41: null Engram row buffer"; return false; }
    for (int g = 0; g < 8; ++g) { if (scales[g] == 0xFFu) { err = "deepseek41: Engram E8M0 scale is 0xFF"; return false; } out[g * 33] = scales[g]; std::memcpy(out + g * 33 + 1, codes + g * 32, 32); }
    return true;
}
bool read_st_dense_tensor(const SafetensorsDir& dir, const std::string& gguf_name, int ggml_type, uint64_t expected_bytes, uint8_t* out, std::string& err) {
    if (gguf_name.starts_with("blk.") && gguf_name.ends_with(".engram_gate.weight")) {
        const size_t dot = gguf_name.find('.', 4); int l = -1; std::vector<float> q, k;
        if (dot == std::string::npos || !parse_nonneg_int(std::string_view(gguf_name).substr(4, dot - 4), l) ||
            !read_f32_vec(dir, "layers." + std::to_string(l) + ".engram.q_weight", q, err) ||
            !read_f32_vec(dir, "layers." + std::to_string(l) + ".engram.k_weight", k, err) || q.size() != k.size() || q.size() * 4ull != expected_bytes) {
            if (err.empty()) err = "deepseek41: bad engram_gate";
            return false;
        }
        auto* dst = reinterpret_cast<float*>(out);
        for (size_t i = 0; i < q.size(); ++i) { dst[i] = q[i] * k[i]; if (!std::isfinite(dst[i])) { err = "deepseek41: non-finite engram_gate"; return false; } }
        return true;
    }
    const std::string hf = st_hf_tensor_name(gguf_name); const ShardTensor* st = hf.empty() ? nullptr : dir.find_raw(hf);
    if (!st) { err = "deepseek41: missing HF tensor for " + gguf_name; return false; }
    if (ggml_type == (int) kTypeF32) {
        std::vector<float> v; if (!read_f32_vec(dir, hf, v, err) || v.size() * 4ull != expected_bytes) { if (err.empty()) err = "deepseek41: F32 mismatch " + gguf_name; return false; }
        std::memcpy(out, v.data(), (size_t) expected_bytes); return true;
    }
    if (st->dtype == StDtype::BF16 && ggml_type == (int) kTypeBf16) {
        std::vector<uint8_t> raw; if (!dir.read_raw_bytes(hf, raw, err) || raw.size() != expected_bytes) { if (err.empty()) err = "deepseek41: BF16 mismatch " + gguf_name; return false; }
        std::memcpy(out, raw.data(), raw.size()); return true;
    }
    if (st->dtype == StDtype::F8_E4M3 && (ggml_type == (int) kTypeMxfp8 || ggml_type == (int) kTypeBf16)) {
        if (st->shape.size() != 2 || hf.size() < 8 || !hf.ends_with(".weight")) { err = "deepseek41: bad FP8 tensor " + hf; return false; }
        const std::string shf = hf.substr(0, hf.size() - 7) + ".scale"; const ShardTensor* sc = dir.find_raw(shf);
        const uint64_t ur = st->shape[0], uc = st->shape[1], sc_r = (ur + 31ull) / 32ull, sc_c = (uc + 31ull) / 32ull;
        if (ur == 0 || uc == 0 || ur > (1ull << 30) || uc > (1ull << 30) || ur > UINT64_MAX / uc || !sc || sc->dtype != StDtype::F8_E8M0 ||
            sc->shape.size() != 2 || sc->shape[0] != sc_r || sc->shape[1] != sc_c || st->nbytes != ur * uc || sc->nbytes != sc_r * sc_c) {
            err = "deepseek41: invalid FP8 tensor/scale size " + hf; return false;
        }
        std::vector<uint8_t> codes, scales;
        if (!dir.read_raw_bytes(hf, codes, err) || !dir.read_raw_bytes(shf, scales, err) || codes.size() != ur * uc || scales.size() != sc_r * sc_c) {
            if (err.empty()) err = "deepseek41: FP8 byte read mismatch " + hf;
            return false;
        }
        const int64_t r = (int64_t) ur, c = (int64_t) uc;
        if (ggml_type == (int) kTypeMxfp8) return (uc % 128ull == 0 && ur * (uc / 128ull) * 132ull == expected_bytes) ? fp8_block_to_mxfp8(codes.data(), scales.data(), r, c, out, err) : (err = "deepseek41: MXFP8 size mismatch", false);
        return (ur * uc * 2ull == expected_bytes) ? fp8_block_to_bf16(codes.data(), scales.data(), r, c, reinterpret_cast<uint16_t*>(out), err) : (err = "deepseek41: BF16 size mismatch", false);
    }
    err = "deepseek41: unsupported conversion for " + gguf_name; return false;
}
bool build_st_expert_specs(const SafetensorsDir& dir, int layer_lo, int n_layers, int n_expert, int h, int ff, std::vector<std::vector<RepackExpertSpec>>& specs, std::string& err) {
    if (layer_lo < 0 || n_layers <= 0 || n_expert <= 0 || h <= 0 || ff <= 0 || h % 32 != 0 || ff % 32 != 0) { err = "deepseek41: invalid expert dims"; return false; }
    const uint64_t c_sz[3] = {(uint64_t) ff * (uint64_t) (h / 2), (uint64_t) ff * (uint64_t) (h / 2), (uint64_t) h * (uint64_t) (ff / 2)};
    const uint64_t s_sz[3] = {(uint64_t) ff * (uint64_t) (h / 32), (uint64_t) ff * (uint64_t) (h / 32), (uint64_t) h * (uint64_t) (ff / 32)};
    static constexpr const char* kRoles[3] = {"w1", "w3", "w2"};
    specs.assign((size_t) n_layers, {});
    for (int li = 0; li < n_layers; ++li) {
        specs[(size_t) li].resize((size_t) n_expert);
        for (int e = 0; e < n_expert; ++e) {
            RepackExpertSpec& sp = specs[(size_t) li][(size_t) e];
            sp.repack = {RepackMode::Mxfp4Type39, h, ff}; sp.raw_bytes = repack_raw_bytes(sp.repack); sp.blob_bytes = repack_blob_bytes(sp.repack); sp.n_slices = 6;
            for (int ri = 0; ri < 3; ++ri) {
                const uint64_t raw_off = (ri == 0 ? 0ull : (ri == 1 ? c_sz[0] + s_sz[0] : c_sz[0] + s_sz[0] + c_sz[1] + s_sz[1]));
                const std::string p = "layers." + std::to_string(layer_lo + li) + ".ffn.experts." + std::to_string(e) + "." + kRoles[ri] + ".";
                const ShardTensor *wt = dir.find_raw(p + "weight"), *sc = dir.find_raw(p + "scale");
                if (!wt || !sc || (!dir.metadata_only() && (wt->dtype != StDtype::I8 || sc->dtype != StDtype::F8_E8M0 || wt->nbytes != c_sz[ri] || sc->nbytes != s_sz[ri]))) { err = "deepseek41: invalid MXFP4 expert " + p; return false; }
                sp.slices[ri * 2] = {wt->shard_idx, wt->data_offset, raw_off, c_sz[ri]};
                sp.slices[ri * 2 + 1] = {sc->shard_idx, sc->data_offset, raw_off + c_sz[ri], s_sz[ri]};
            }
        }
    }
    return true;
}
bool build_st_engram_segments(const SafetensorsDir& dir, const std::vector<int>& engram_layers, uint64_t expected_rows, std::vector<StEngramShardSeg>& out_segs, std::string& err) {
    out_segs.clear(); uint64_t cur = 0;
    for (int l : engram_layers) {
        const std::string p = "layers." + std::to_string(l) + ".engram.embed.";
        const ShardTensor *w = dir.find_raw(p + "weight"), *s = dir.find_raw(p + "scale");
        if (!w || !s || w->shard_idx < 0 || s->shard_idx < 0 || w->dtype != StDtype::F8_E4M3 || s->dtype != StDtype::F8_E8M0 ||
            w->shape.size() != 2 || s->shape.size() != 2 || w->shape[1] != kEngramRowValues || s->shape[1] != 8 || w->shape[0] != s->shape[0] ||
            w->shape[0] == 0 || w->nbytes != w->shape[0] * kEngramRowValues || s->nbytes != s->shape[0] * 8) { err = "deepseek41: invalid Engram shard at layer " + std::to_string(l); return false; }
        out_segs.push_back({cur, w->shape[0], w->shard_idx, w->data_offset, s->shard_idx, s->data_offset}); cur += w->shape[0];
    }
    if (cur != expected_rows) { err = "deepseek41: Engram shard row sum mismatch"; return false; }
    return true;
}
}  // namespace basalt::models::deepseek41
