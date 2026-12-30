// src/models/qwen4exp/safetensors_layout.cpp - pure-host qwen4exp HF .safetensors layout & PLE metadata (zero CUDA).
#include "models/qwen4exp/safetensors_layout.hpp"

#include "basalt/core/safetensors_provider.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string_view>

namespace basalt::models::qwen4exp {
namespace {
using namespace core;
constexpr uint64_t kAlign = 256;
constexpr const char* kQwen35HfSplit = R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
uint64_t align256(uint64_t n) { return (n + kAlign - 1ull) & ~(kAlign - 1ull); }
int64_t j_i64(const Json& o, const char* k, int64_t d) { const Json* v = o.get(k); return (v && v->is_number()) ? v->i64() : d; }
double j_f64(const Json& o, const char* k, double d) { const Json* v = o.get(k); return (v && v->is_number()) ? v->num() : d; }
bool j_bool(const Json& o, const char* k, bool d) { const Json* v = o.get(k); return (v && v->type == Json::Type::Bool) ? v->b : d; }
std::string j_str(const Json& o, const char* k, const char* d = "") { const Json* v = o.get(k); return (v && v->is_string()) ? v->s : std::string(d); }
Json mk_u64(uint64_t v) { Json j; j.type = Json::Type::Int; j.u = v; return j; }
Json mk_str(std::string s) { Json j; j.type = Json::Type::String; j.s = std::move(s); return j; }
Json mk_obj(std::map<std::string, Json> m = {}) { Json j; j.type = Json::Type::Object; j.members = std::move(m); return j; }
MetaValue mv_u(MetaType t, uint64_t v) { MetaValue m; m.type = t; m.u = v; return m; }
MetaValue mv_f32(float v) { MetaValue m; m.type = MetaType::F32; m.f = v; return m; }
MetaValue mv_str(std::string s) { MetaValue m; m.type = MetaType::STRING; m.s = std::move(s); return m; }
template <class T> MetaValue mv_arr(MetaType et, const std::vector<T>& vs) {
    MetaValue m; m.type = MetaType::ARRAY; m.elem = et; m.count = vs.size(); m.items.reserve(vs.size());
    for (const T& v : vs) m.items.push_back(mv_u(et, (uint64_t) v));
    return m;
}
uint64_t splitmix64(uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull; v = (v ^ (v >> 27)) * 0x94D049BB133111EBull; return v ^ (v >> 31); }
bool is_prime_u64(uint64_t v) {
    if (v < 2 || (v & 1u) == 0) return v == 2;
    for (uint64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false;
    return true;
}

void compute_ple_consts(const SafetensorsDir& dir, const Qwen4ExpSpec& sp,
                        std::vector<uint64_t>& mult, std::vector<uint64_t>& sizes, std::vector<uint64_t>& offs) {
    auto read_i64 = [&](const char* suf, int64_t want, std::vector<uint64_t>& out) -> bool {
        if (dir.metadata_only() || sp.ple_layer < 0 || want <= 0) return false;
        const std::string k = sp.prefix + "layers." + std::to_string(sp.ple_layer) + ".ple.ple_embedding." + suf;
        const ShardTensor* st = dir.find_raw(k); std::vector<uint8_t> raw; std::string derr;
        if (!st || st->dtype != StDtype::I64 || st->nbytes != (uint64_t) want * 8ull || !dir.read_raw_bytes(k, raw, derr)) return false;
        out.resize((size_t) want); std::memcpy(out.data(), raw.data(), raw.size()); return true;
    };
    if (!read_i64("layer_multipliers", sp.ple_ngram, mult)) {
        const uint64_t half = std::max<uint64_t>(1, ((1ull << 63) - 1ull) / (uint64_t) std::max<int64_t>(sp.vocab, 1) / 2ull);
        mult.resize((size_t) sp.ple_ngram);
        for (int64_t i = 0; i < sp.ple_ngram; ++i)
            mult[(size_t) i] = 2ull * (splitmix64((uint64_t) sp.ple_seed + 0x9E3779B97F4A7C15ull * (uint64_t) (i + 1)) % half) + 1ull;
    }
    if (!read_i64("ngram_heads_vocab_sizes", sp.ple_heads(), sizes) || !read_i64("ngram_heads_offsets", sp.ple_heads(), offs)) {
        sizes.clear(); offs.clear();
        for (uint64_t h = 0, p = (uint64_t) std::max<int64_t>(sp.ple_vocab_base, 2) - 1ull, total = 0; (int64_t) h < sp.ple_heads(); ++h) {
            do { ++p; } while (!is_prime_u64(p));
            sizes.push_back(p); offs.push_back(total); total += p;
        }
    }
}

bool parse_shard_idx(std::string_view key, std::string_view pfx, int& out) {
    if (!key.starts_with(pfx) || !key.ends_with(".weight")) return false;
    const std::string_view num = key.substr(pfx.size(), key.size() - pfx.size() - 7u);
    if (num.empty() || num.size() > 7 || (num.size() > 1 && num[0] == '0')) return false;
    uint64_t v = 0;
    for (unsigned char c : num) { if (c < '0' || c > '9') return false; v = v * 10u + (uint64_t) (c - '0'); }
    if (v > 1000000u) return false;
    out = (int) v; return true;
}

std::string build_dense_index_text(const Qwen4ExpSpec& sp, Json& out_dense_i8) {
    std::string lines; lines.reserve(32768);
    uint64_t pool = 0, i8_off = 0; int count = 0; Json i8_tensors = mk_obj();
    struct Row { const char* s; int k; int64_t n0, n1; bool i8; bool arena; };
    auto add = [&](const std::string& name, int kind, int64_t ne0, int64_t ne1, bool in_i8, bool in_arena) {
        const uint64_t nb = in_arena ? (uint64_t) ne0 * (uint64_t) (ne1 > 0 ? ne1 : 1) * (kind == 2 ? 4ull : 2ull) : 0ull;
        char buf[320];
        std::snprintf(buf, sizeof buf, "%s 0 %d 0 %llu %llu %llu %lld %lld 0 0 0 0 0 0 0 0 0 0\n", name.c_str(), kind,
                      (unsigned long long) nb, (unsigned long long) pool, (unsigned long long) nb, (long long) ne0, (long long) ne1);
        lines += buf; if (in_arena) pool += align256(nb); ++count;
        if (!in_i8) return;
        const uint64_t sc = i8_off + align256((uint64_t) ne0 * (uint64_t) ne1);
        i8_tensors.members[name] = mk_obj({{"offset", mk_u64(i8_off)}, {"in", mk_u64((uint64_t) ne0)},
                                           {"out", mk_u64((uint64_t) ne1)}, {"scales_offset", mk_u64(sc)}});
        i8_off = sc + align256((uint64_t) ne1 * 4ull);
    };
    const int64_t H = sp.hidden, D = sp.hc_dim(), LR = sp.hc_lowrank, FF = sp.shared_ff, P = sp.ple_embed;
    const int64_t q_r = sp.heads * 2 * sp.head_dim, kv_r = sp.kv_heads * sp.head_dim, cc = sp.gdn_conv_channels(), vw = sp.gdn_value_width();
    add("token_embd.weight", 4, H, sp.vocab, false, false); add("output.weight", 4, H, sp.vocab, false, false); add("output_hc_norm.weight", 2, D, 0, false, true);
    if (!sp.use_hc_fp8()) { add("output_hc_down.weight", 4, D, LR, false, true); add("output_hc_up.weight", 4, LR, D, false, true); }
    const Row common[] = {
        {"hc_attn_norm.weight", 2, D, 0, false, true}, {"hc_attn_inject.weight", 4, D, sp.hc, false, true},
        {"hc_ffn_norm.weight", 2, D, 0, false, true}, {"hc_ffn_inject.weight", 4, D, sp.hc, false, true},
        {"ffn_gate_inp.weight", 4, H, sp.experts, false, true}, {"ffn_gate_inp_shexp.weight", 4, H, 0, false, true},
        {"ffn_gate_shexp.weight", 4, H, FF, true, false}, {"ffn_up_shexp.weight", 4, H, FF, true, false}, {"ffn_down_shexp.weight", 4, FF, H, true, false}};
    const Row hc_bf16[] = {
        {"hc_attn_down.weight", 4, D, LR, false, true}, {"hc_attn_up.weight", 4, LR, D, false, true},
        {"hc_ffn_down.weight", 4, D, LR, false, true}, {"hc_ffn_up.weight", 4, LR, D, false, true}};
    const Row qsa_rows[] = {
        {"attn_q.weight", 4, H, q_r, true, false}, {"attn_k.weight", 4, H, kv_r, true, false}, {"attn_v.weight", 4, H, kv_r, true, false},
        {"attn_output.weight", 4, sp.heads * sp.head_dim, H, true, false}, {"attn_q_norm.weight", 2, sp.head_dim, 0, false, true},
        {"attn_k_norm.weight", 2, sp.head_dim, 0, false, true}, {"indexer.q_proj.weight", 4, H, sp.idx_heads * sp.idx_dim, true, true},
        {"indexer.k_proj.weight", 4, H, sp.idx_dim, true, true}, {"indexer.q_norm.weight", 2, sp.idx_dim, 0, false, true}, {"indexer.k_norm.weight", 2, sp.idx_dim, 0, false, true}};
    const Row gdn_rows[] = {
        {"attn_qkv.weight", 4, H, cc, true, false}, {"attn_gate.weight", 4, H, vw, true, false}, {"ssm_out.weight", 4, vw, H, true, false},
        {"ssm_conv1d.weight", 2, sp.gdn_conv, cc, false, true}, {"ssm_alpha.weight", 4, H, sp.gdn_v_heads, false, true}, {"ssm_beta.weight", 4, H, sp.gdn_v_heads, false, true},
        {"ssm_a", 2, sp.gdn_v_heads, 0, false, true}, {"ssm_dt.bias", 2, sp.gdn_v_heads, 0, false, true}, {"ssm_norm.weight", 2, sp.gdn_k_dim, 0, false, true}};
    const Row ple_rows[] = {
        {"ple_key.weight", 4, P, D, false, true}, {"ple_value.weight", 4, P, H, false, true}, {"ple_norm_key.weight", 2, D, 0, false, true},
        {"ple_norm_query.weight", 2, D, 0, false, true}, {"ple_norm_conv.weight", 2, D, 0, false, true}, {"ple_conv1d.weight", 5, sp.ple_conv, D, false, true}};
    for (int64_t l = 0; l < sp.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const auto& r : common) add(p + r.s, r.k, r.n0, r.n1, r.i8, r.arena);
        if (!sp.use_hc_fp8()) for (const auto& r : hc_bf16) add(p + r.s, r.k, r.n0, r.n1, r.i8, r.arena);
        if (sp.is_qsa[(size_t) l]) for (const auto& r : qsa_rows) add(p + r.s, r.k, r.n0, r.n1, r.i8, r.arena);
        else for (const auto& r : gdn_rows) add(p + r.s, r.k, r.n0, r.n1, r.i8, r.arena);
        if (l == sp.ple_layer) for (const auto& r : ple_rows) add(p + r.s, r.k, r.n0, r.n1, r.i8, r.arena);
    }
    out_dense_i8 = mk_obj({{"section", mk_str("dense_i8")}, {"bytes", mk_u64(i8_off)}, {"scale", mk_str("fp32")}, {"align", mk_u64(kAlign)}, {"tensors", std::move(i8_tensors)}});
    char hdr[160]; std::snprintf(hdr, sizeof hdr, "# dense index v3\n# align 256 pool %llu tensors %d\n", (unsigned long long) pool, count);
    return std::string(hdr) + lines;
}
class Qwen4ExpLayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "qwen4exp"; }
    Match match_config(const Json& config_json, const SafetensorsDir& dir, std::string& err) const override {
        const std::string mt = j_str(dir.text_config(), "model_type", j_str(config_json, "model_type").c_str());
        if (mt == "qwen4" || mt == "qwen4_text") { err = dir.root() + ": dense qwen4 direct .safetensors is unsupported"; return Match::Reject; }
        if (mt != "qwen4_moe" && mt != "qwen4_moe_text" && mt != "qwen4_exp" && mt != "qwen4_exp_text") return Match::No;
        Qwen4ExpSpec sp; int ety = 0; bool csf = false;
        return (parse_qwen4exp_spec(config_json, dir, sp, err, true) && detect_st_expert_kind(dir, sp, ety, csf, err)) ? Match::Yes : Match::Reject;
    }
    bool populate_dir(const SafetensorsDir& dir, const Json& config_json, DirSummary& out, std::string& err) const override {
        Qwen4ExpSpec sp; if (!parse_qwen4exp_spec(config_json, dir, sp, err, true)) return false;
        out.arch = "qwen4exp"; out.n_layers = sp.layers; out.n_embd = sp.hidden; out.n_vocab = sp.vocab;
        out.n_experts = sp.experts; out.n_experts_used = sp.used; out.moe_ff = sp.moe_ff; out.layer_prefix = sp.prefix;
        out.gdn_k_heads = (int) sp.gdn_k_heads; out.gdn_v_heads = (int) sp.gdn_v_heads; out.gdn_head_dim = (int) sp.gdn_k_dim; out.gdn_conv = (int) sp.gdn_conv;
        return true;
    }
    bool build_pack_meta(const SafetensorsDir& dir, const Json& config_json,
                         Json& out_meta, std::vector<ModelFile::Section>& out_sections, std::string& err) const override {
        Qwen4ExpSpec sp; int ety = 0; bool csf = false;
        if (!parse_qwen4exp_spec(config_json, dir, sp, err, true) || !detect_st_expert_kind(dir, sp, ety, csf, err)) return false;
        Json tensors = mk_obj();
        auto put_t = [&](const char* nm, uint64_t ne0, uint64_t ne1, uint64_t bytes) {
            Json sh; sh.type = Json::Type::Array; sh.items = {mk_u64(ne0), mk_u64(ne1)}; sh.count = 2;
            tensors.members[nm] = mk_obj({{"shape", std::move(sh)}, {"bytes", mk_u64(bytes)}});
        };
        const uint64_t ev_b = (uint64_t) sp.hidden * (uint64_t) sp.vocab * 2ull;
        put_t("token_embd.weight", (uint64_t) sp.hidden, (uint64_t) sp.vocab, ev_b);
        put_t("output.weight", (uint64_t) sp.hidden, (uint64_t) sp.vocab, sp.use_head_i8() ? ev_b : (uint64_t) (sp.hidden / 32) * 34ull * (uint64_t) sp.vocab);
        if (sp.ple_layer >= 0) {
            StPleInfo ple; if (!parse_st_ple(dir, sp, ple, err)) return false;
            put_t("per_layer_token_embd.weight", (uint64_t) ple.head_dim, ple.total_rows, ple.ram_bytes());
        }
        Json di8; const std::string idx_txt = build_dense_index_text(sp, di8);
        out_meta = mk_obj({
            {"gguf_kv", mk_obj({{"general.architecture", mk_str("qwen4exp")}, {"qwen4exp.block_count", mk_u64((uint64_t) sp.layers)},
                                {"qwen4exp.embedding_length", mk_u64((uint64_t) sp.hidden)},
                                {"qwen4exp.expert_count", mk_u64((uint64_t) sp.experts)}, {"qwen4exp.context_length", mk_u64((uint64_t) sp.context)}})},
            {"tensors", std::move(tensors)}, {"dense_i8", std::move(di8)}});
        if (sp.use_head_i8()) {
            const uint64_t sc = align256((uint64_t) sp.hidden * (uint64_t) sp.vocab);
            out_meta.members["head_i8"] = mk_obj({{"section", mk_str("head_i8")}, {"in", mk_u64((uint64_t) sp.hidden)}, {"out", mk_u64((uint64_t) sp.vocab)},
                                                  {"scales_offset", mk_u64(sc)}, {"bytes", mk_u64(sc + align256((uint64_t) sp.vocab * 4ull))}, {"scale", mk_str("fp32")}, {"align", mk_u64(kAlign)}});
        }
        if (sp.use_hc_fp8()) {
            Json ht = mk_obj(); uint64_t total = 0;
            for (const auto& [name, c] : build_st_hc_fp8_entries(sp)) {
                const uint64_t cb = align256((uint64_t) c.rows * c.cols), sb = align256((uint64_t) c.rows * 2ull);
                ht.members[name] = mk_obj({{"rows", mk_u64(c.rows)}, {"cols", mk_u64(c.cols)}, {"codes", mk_u64(total)}, {"scales", mk_u64(total + cb)}}); total += cb + sb;
            }
            out_meta.members["hc_fp8"] = mk_obj({{"section", mk_str("hc_fp8")}, {"bytes", mk_u64(total)}, {"scale", mk_str("bf16")}, {"align", mk_u64(kAlign)}, {"tensors", std::move(ht)}});
        }
        RepackSpec rs; rs.mode = (ety == 46) ? RepackMode::Mxfp8Type46 : RepackMode::Nvfp4Type40; rs.hidden = (int) sp.hidden; rs.ff = (int) sp.moe_ff;
        const uint64_t blob = repack_blob_bytes(rs), tot = (uint64_t) sp.layers * (uint64_t) sp.experts * blob;
        std::string elay = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert " + std::to_string(sp.experts) + ", total " + std::to_string(tot) + "); an NVFP4 blob ends in FP32 {s_gate, s_up, s_down, 0}\n";
        for (int64_t l = 0; l < sp.layers; ++l) elay += std::to_string(l) + " " + std::to_string(ety) + " " + std::to_string(ety) + " " + std::to_string((uint64_t) l * (uint64_t) sp.experts * blob) + " " + std::to_string(blob) + "\n";
        for (const std::pair<const char*, const std::string*>& kv : {std::pair<const char*, const std::string*>{"dense.index", &idx_txt}, {"experts.layout", &elay}}) {
            auto buf = std::make_shared<std::vector<uint8_t>>(kv.second->begin(), kv.second->end());
            out_sections.push_back(ModelFile::Section{kv.first, 0, buf->size(), dir.root(), std::move(buf)});
        }
        return true;
    }
    bool build_virtual_gguf(const SafetensorsDir& dir, const Json& config_json, VirtualGguf& out, std::string& err) const override {
        Qwen4ExpSpec sp; if (!parse_qwen4exp_spec(config_json, dir, sp, err, true)) return false;
        auto& kv = out.meta; kv["general.architecture"] = mv_str("qwen4exp");
        for (const auto& [k, v] : {
            std::pair{"qwen4exp.block_count", sp.layers}, {"qwen4exp.context_length", sp.context}, {"qwen4exp.embedding_length", sp.hidden},
            {"qwen4exp.attention.head_count", sp.heads}, {"qwen4exp.attention.head_count_kv", sp.kv_heads}, {"qwen4exp.attention.key_length", sp.head_dim},
            {"qwen4exp.attention.value_length", sp.head_dim}, {"qwen4exp.rope.dimension_count", sp.rope_dim}, {"qwen4exp.full_attention_interval", sp.qsa_interval},
            {"qwen4exp.ssm.conv_kernel", sp.gdn_conv}, {"qwen4exp.ssm.state_size", sp.gdn_k_dim}, {"qwen4exp.ssm.group_count", sp.gdn_k_heads},
            {"qwen4exp.ssm.time_step_rank", sp.gdn_v_heads}, {"qwen4exp.ssm.inner_size", sp.gdn_value_width()}, {"qwen4exp.hyper_connection.count", sp.hc},
            {"qwen4exp.hyper_connection.low_rank", sp.hc_lowrank}, {"qwen4exp.attention.indexer.head_count", sp.idx_heads},
            {"qwen4exp.attention.indexer.key_length", sp.idx_dim}, {"qwen4exp.attention.indexer.top_k", sp.idx_budget}, {"qwen4exp.expert_count", sp.experts},
            {"qwen4exp.expert_used_count", sp.used}, {"qwen4exp.expert_feed_forward_length", sp.moe_ff}, {"qwen4exp.expert_shared_feed_forward_length", sp.shared_ff},
            {"qwen4exp.ple.eos_token_id", sp.eos_token_id}, {"qwen4exp.ple.image_token_id", sp.image_token_id}}) kv[k] = mv_u(MetaType::U32, (uint32_t) v);
        kv["qwen4exp.attention.layer_norm_rms_epsilon"] = mv_f32(sp.eps); kv["qwen4exp.rope.freq_base"] = mv_f32(sp.rope_theta);
        kv["qwen4exp.rope.dimension_sections"] = mv_arr(MetaType::U32, std::vector<uint32_t>{
            (uint32_t) sp.mrope_section[0], (uint32_t) sp.mrope_section[1], (uint32_t) sp.mrope_section[2], (uint32_t) sp.mrope_section[3]});
        kv["qwen4exp.rope.mrope_interleaved"] = mv_u(MetaType::BOOL, sp.mrope_interleaved ? 1u : 0u);
        kv["qwen4exp.expert_weights_norm"] = mv_u(MetaType::BOOL, sp.norm_topk ? 1u : 0u);
        kv["qwen4exp.ssm.output_gate_activation"] = mv_str(sp.gdn_gate_silu ? "silu" : "sigmoid");
        std::vector<uint32_t> cr((size_t) sp.layers, 0); std::vector<uint8_t> rec((size_t) sp.layers, 0);
        for (int64_t l = 0; l < sp.layers; ++l) { cr[(size_t) l] = sp.is_qsa[(size_t) l] ? (uint32_t) sp.idx_ratio : 0u; rec[(size_t) l] = !sp.is_qsa[(size_t) l]; }
        kv["qwen4exp.attention.compress_ratios"] = mv_arr(MetaType::U32, cr); kv["qwen4exp.attention.recurrent_layers"] = mv_arr(MetaType::BOOL, rec);
        if (sp.ple_layer >= 0) {
            std::vector<uint64_t> mult, sizes, offs; compute_ple_consts(dir, sp, mult, sizes, offs);
            kv["qwen4exp.ple.layers"] = mv_arr(MetaType::U32, std::vector<uint32_t>{(uint32_t) sp.ple_layer});
            kv["qwen4exp.ple.ngram_size"] = mv_u(MetaType::U32, (uint32_t) sp.ple_ngram); kv["qwen4exp.ple.heads_per_ngram"] = mv_u(MetaType::U32, (uint32_t) sp.ple_heads_per_ngram);
            kv["qwen4exp.ple.conv_kernel"] = mv_u(MetaType::U32, (uint32_t) sp.ple_conv); kv["qwen4exp.embedding_length_per_layer_input"] = mv_u(MetaType::U32, (uint32_t) sp.ple_head_dim());
            kv["qwen4exp.ple.layer_multipliers"] = mv_arr(MetaType::U64, mult); kv["qwen4exp.ple.head_vocab_sizes"] = mv_arr(MetaType::U64, sizes);
            kv["qwen4exp.ple.head_offsets"] = mv_arr(MetaType::U64, offs);
        }
        out.tensors = {{"token_embd.weight", {(uint64_t) sp.hidden, (uint64_t) sp.vocab}, 30u, 0},
                       {"output.weight", {(uint64_t) sp.hidden, (uint64_t) sp.vocab}, sp.use_head_i8() ? 30u : 8u, 0}};
        return true;
    }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir& dir, const Json& config_json) const override {
        TokenizerLayoutOptions o; o.pre = "qwen35"; o.ignore_merges_pre = "qwen4"; o.allow_ignore_merges = true;
        o.expected_split_regex = kQwen35HfSplit; o.tiktoken_fallback = true; o.compat_subdir_fallback = true; o.angle_pipe_specials = true;
        Qwen4ExpSpec sp; std::string dummy; if (parse_qwen4exp_spec(config_json, dir, sp, dummy, false)) o.unpadded_vocab_size = sp.vocab;
        return o;
    }
};
}  // namespace

bool detect_st_expert_kind(const SafetensorsDir& dir, const Qwen4ExpSpec& sp, int& expert_type, bool& has_csf, std::string& err) {
    const std::string ep = sp.prefix + "layers.0.mlp.experts.";
    if (dir.find_raw(ep + "gate_up_proj") || dir.find_raw(ep + "0.gate_proj.weight_scale_inv")) { err = dir.root() + ": qwen4exp rejects raw BF16/block-FP8 experts"; return false; }
    bool all_fp4 = true, all_mx8 = true, any_csf = false;
    for (const char* role : {"gate_proj", "up_proj", "down_proj"}) {
        const std::string rp = ep + "0." + role + ".";
        const ShardTensor *w = dir.find_raw(rp + "weight"), *ws = dir.find_raw(rp + "weight_scale"), *ws2 = dir.find_raw(rp + "weight_scale_2"),
                          *cf = dir.find_raw(rp + "weight_scale.nvfp4_csf_fixed"), *ce = dir.find_raw(rp + "weight_scale.nvfp4_csf_exceptions");
        if (!w || ((cf != nullptr) != (ce != nullptr))) { err = dir.root() + ": missing/incomplete expert tensors on " + rp; return false; }
        all_fp4 &= ((cf != nullptr) || ws != nullptr) && ws2 != nullptr && (dir.metadata_only() || w->dtype == StDtype::U8);
        all_mx8 &= !cf && ws != nullptr && !ws2 && (dir.metadata_only() || (w->dtype == StDtype::F8_E4M3 && (ws->dtype == StDtype::U8 || ws->dtype == StDtype::F8_E8M0)));
        any_csf |= (cf != nullptr);
    }
    if (all_fp4) { expert_type = 40; has_csf = any_csf; return true; }
    if (all_mx8 && sp.hidden % 128 == 0 && sp.moe_ff % 128 == 0) { expert_type = 46; has_csf = false; return true; }
    err = dir.root() + ": qwen4exp requires pre-quantized NVFP4, NVFP4-CSF, or MXFP8 experts; convert raw BF16 with tools/convert/convert.py"; return false;
}

bool parse_qwen4exp_spec(const Json& config, const SafetensorsDir& dir, Qwen4ExpSpec& out, std::string& err, bool require_shipping_shape) {
    const Json& tc = dir.text_config(); out = Qwen4ExpSpec{};
    for (const auto& [k, dst] : {
        std::pair{"hidden_size", &out.hidden}, {"num_hidden_layers", &out.layers}, {"num_attention_heads", &out.heads}, {"num_key_value_heads", &out.kv_heads},
        {"head_dim", &out.head_dim}, {"max_position_embeddings", &out.context}, {"vocab_size", &out.vocab}, {"num_experts", &out.experts},
        {"num_experts_per_tok", &out.used}, {"moe_intermediate_size", &out.moe_ff}, {"linear_conv_kernel_dim", &out.gdn_conv}, {"linear_key_head_dim", &out.gdn_k_dim},
        {"linear_value_head_dim", &out.gdn_v_dim}, {"linear_num_key_heads", &out.gdn_k_heads}, {"linear_num_value_heads", &out.gdn_v_heads},
        {"hc_count", &out.hc}, {"hc_lowrank", &out.hc_lowrank}, {"indexer_n_heads", &out.idx_heads}, {"indexer_kv_heads", &out.idx_kv_heads},
        {"indexer_head_dim", &out.idx_dim}, {"indexer_budget", &out.idx_budget}, {"indexer_compress_ratio", &out.idx_ratio}, {"ngram_size", &out.ple_ngram},
        {"heads_per_ngram", &out.ple_heads_per_ngram}, {"ple_conv_kernel_size", &out.ple_conv}, {"ngram_vocab_size_base", &out.ple_vocab_base},
        {"make_ngram_vocab_size_divisible_by", &out.ple_vocab_div}, {"seed", &out.ple_seed}, {"split_ngram_parts", &out.ple_parts}}) *dst = j_i64(tc, k, *dst);
    out.shared_ff = j_i64(tc, "shared_expert_intermediate_size", out.moe_ff); out.ple_embed = j_i64(tc, "ple_embed_dim", out.hidden);
    out.eps = (float) j_f64(tc, "rms_norm_eps", 1e-6); out.norm_topk = j_bool(tc, "norm_topk_prob", true);
    out.image_token_id = j_i64(config, "image_token_id", j_i64(tc, "image_token_id", 0));
    if (const Json* ej = tc.get("eos_token_id")) out.eos_token_id = ej->is_number() ? ej->i64() : (ej->is_array() && !ej->items.empty() ? ej->items[0].i64() : out.eos_token_id);
    std::string gact = j_str(tc, "output_gate_type"); if (gact.empty()) gact = j_str(tc, "hidden_act", "silu");
    if (gact != "silu" && gact != "sigmoid") { err = "qwen4exp: unsupported output_gate_type '" + gact + "'"; return false; }
    out.gdn_gate_silu = (gact == "silu");
    const Json* rp = tc.get("rope_parameters"); const Json& ro = (rp && rp->is_object()) ? *rp : tc;
    out.rope_theta = (float) j_f64(ro, "rope_theta", j_f64(tc, "rope_theta", 1000000.0));
    out.rope_dim = (int64_t) ((double) out.head_dim * j_f64(ro, "partial_rotary_factor", j_f64(tc, "partial_rotary_factor", 1.0)));
    out.mrope_interleaved = j_bool(ro, "mrope_interleaved", false);
    if (const Json* ms = ro.get("mrope_section"); ms && ms->is_array() && !ms->items.empty()) {
        int64_t msum = 0; for (size_t i = 0; i < std::min<size_t>(4, ms->items.size()); ++i) msum += (out.mrope_section[i] = ms->items[i].i64());
        if (msum != out.rope_dim / 2) { err = "qwen4exp: mrope_section does not sum to rope_dim/2"; return false; }
    }
    out.prefix = dir.find_raw("model.language_model.embed_tokens.weight") ? "model.language_model." : "model.";
    if (const ShardTensor* emb = dir.find_raw(out.prefix + "embed_tokens.weight"); emb && emb->shape.size() == 2 && emb->shape[0] > 0) out.vocab = (int64_t) emb->shape[0];
    if (out.layers <= 0 || out.experts <= 0 || out.used <= 0 || out.used > out.experts || out.gdn_k_heads <= 0 || out.gdn_v_heads <= 0 || out.gdn_v_heads % out.gdn_k_heads != 0 || out.vocab <= 0) { err = "qwen4exp: invalid layer/expert/GDN/vocab config"; return false; }
    out.is_qsa.assign((size_t) out.layers, false);
    if (const Json* lt = tc.get("layer_types"); lt && lt->is_array() && (int64_t) lt->items.size() == out.layers) {
        for (int64_t l = 0; l < out.layers; ++l) {
            const std::string& s = lt->items[(size_t) l].s;
            if (s == "full_attention" || s == "indexed_attention") out.is_qsa[(size_t) l] = true;
            else if (s != "linear_attention") { err = "qwen4exp: unsupported layer_types '" + s + "'"; return false; }
        }
    } else {
        const int64_t step = j_i64(tc, "full_attention_interval", 4); if (step <= 0) { err = "qwen4exp: bad full_attention_interval"; return false; }
        for (int64_t l = 0; l < out.layers; ++l) out.is_qsa[(size_t) l] = ((l + 1) % step == 0);
    }
    out.qsa_interval = 0; for (int64_t l = 0; l < out.layers; ++l) if (out.is_qsa[(size_t) l]) { out.qsa_interval = l + 1; break; }
    std::vector<int64_t> plv;
    if (const Json* pl = tc.get("ple_layer_ids"); pl && pl->is_array()) for (const Json& v : pl->items) if (v.is_number()) plv.push_back(v.i64() - 1);
    for (int64_t l = 0; l < out.layers; ++l) if (dir.find_raw(out.prefix + "layers." + std::to_string(l) + ".ple.key_proj.weight")) plv.push_back(l);
    std::sort(plv.begin(), plv.end()); plv.erase(std::unique(plv.begin(), plv.end()), plv.end());
    if (plv.size() > 1) { err = "qwen4exp direct .safetensors supports at most 1 PLE layer"; return false; }
    if (plv.size() == 1) out.ple_layer = plv[0];
    for (int i = 0; i < kShapeCount; ++i)
        if (kShapes[i].embd == out.hidden && kShapes[i].heads == out.heads && kShapes[i].gdn_v == out.gdn_v_heads && kShapes[i].idx_dim == out.idx_dim && kShapes[i].ff == out.moe_ff && kShapes[i].lr == out.hc_lowrank) out.shape_idx = i;
    if (!require_shipping_shape) return true;
    if (out.shape_idx < 0 || out.kv_heads != 2 || out.head_dim != 256 || out.rope_dim != 64 || out.hc != 4 || out.gdn_k_heads != 16 || out.gdn_k_dim != 128 || out.gdn_v_dim != 128 || out.gdn_conv != 4 ||
        out.idx_heads != 4 || out.idx_kv_heads != 1 || out.idx_ratio != 4 || out.qsa_interval != 4 || out.layers % 4 != 0 || out.shared_ff != out.moe_ff || out.used < 1 || out.used > 10 || out.idx_budget <= 0 || out.idx_budget % out.idx_ratio != 0) { err = "qwen4exp: config violates shipping shape / kernel contract (meta.hpp)"; return false; }
    for (int64_t l = 0; l < out.layers; ++l) if (out.is_qsa[(size_t) l] != (((l + 1) % 4) == 0)) { err = "qwen4exp: QSA must be every 4th layer"; return false; }
    if (out.ple_layer >= 0 && (out.ple_layer != 1 || out.ple_ngram != 3 || out.ple_heads_per_ngram != 8 || out.ple_conv != 4 || out.ple_embed != out.hidden || out.ple_head_dim() % 32 != 0 || out.ple_head_dim() > 160 || out.eos_token_id < 0)) { err = "qwen4exp: PLE config violates kernel contract"; return false; }
    return true;
}
bool parse_st_ple(const SafetensorsDir& dir, const Qwen4ExpSpec& sp, StPleInfo& out, std::string& err) {
    out = StPleInfo{}; const int hd = (int) sp.ple_head_dim();
    if (sp.ple_layer < 0 || hd <= 0 || hd % 32 != 0 || hd > 160) { err = "qwen4exp: invalid or absent PLE layer"; return false; }
    const std::string stem = sp.prefix + "layers." + std::to_string(sp.ple_layer) + ".ple.ple_embedding.ngram_embedding.", spfx = stem + "shard_";
    out.head_dim = hd; std::map<int, const ShardTensor*> found;
    for (const auto& [k, st] : dir.raw_tensors().items) { int i = -1; if (parse_shard_idx(k, spfx, i) && !found.emplace(i, &st).second) { err = "qwen4exp: duplicate PLE shard"; return false; } }
    const ShardTensor* single_w = found.empty() ? dir.find_raw(stem + "weight") : nullptr;
    if (found.empty() && !single_w) { err = "qwen4exp: missing PLE shards"; return false; }
    const int n_sh = found.empty() ? 0 : (found.rbegin()->first + 1);
    if (!found.empty() && (int) found.size() != n_sh) { err = "qwen4exp: PLE shard index gap"; return false; }
    StDtype want_dt = StDtype::Unknown; int64_t want_cols = hd;
    auto check_gs = [&](const std::string& k) -> bool {
        const ShardTensor* g = dir.find_raw(k);
        return dir.metadata_only() ? (g != nullptr)
            : (g && (g->dtype == StDtype::F32 || g->dtype == StDtype::BF16) && dir.read_raw_scalar_f32(k, out.global_scale, err) && std::isfinite(out.global_scale) && out.global_scale > 0.0f);
    };
    if (dir.find_raw(stem + "weight_scale_2")) {
        if (found.empty() || !check_gs(stem + "weight_scale_2")) { err = "qwen4exp: invalid NVFP4 PLE shards/scale"; return false; }
        out.kind = StPleKind::Nvfp4; out.code_row_bytes = (uint32_t) (hd / 2); out.scale_row_bytes = (uint32_t) (hd / 16);
        out.direct_row_bytes = out.code_row_bytes + out.scale_row_bytes; want_dt = StDtype::U8; want_cols = hd / 2;
    } else if (dir.find_raw(stem + "weight_scale")) {
        if (found.empty() || !check_gs(stem + "weight_scale")) { err = "qwen4exp: invalid FP8 PLE shards/scale"; return false; }
        out.kind = StPleKind::Fp8; out.code_row_bytes = out.direct_row_bytes = (uint32_t) hd; want_dt = StDtype::F8_E4M3;
    } else {
        const ShardTensor* ref = single_w ? single_w : found.at(0);
        if (!dir.metadata_only() && ref->dtype != StDtype::BF16 && ref->dtype != StDtype::F32) { err = "qwen4exp: unsupported float PLE dtype"; return false; }
        const bool is_f32 = !dir.metadata_only() && ref->dtype == StDtype::F32;
        out.kind = is_f32 ? StPleKind::F32 : StPleKind::Bf16; want_dt = is_f32 ? StDtype::F32 : StDtype::BF16;
        out.code_row_bytes = (uint32_t) hd * (is_f32 ? 4u : 2u); out.direct_row_bytes = (uint32_t) hd * 2u;
    }
    if (dir.metadata_only()) {
        for (int i = 0; i < n_sh; ++i) if (out.kind == StPleKind::Nvfp4 && !dir.find_raw(spfx + std::to_string(i) + ".weight_scale")) { err = "qwen4exp: missing NVFP4 PLE scale"; return false; }
        std::vector<uint64_t> mult, sizes, offs; compute_ple_consts(dir, sp, mult, sizes, offs);
        uint64_t sum = 0, d = sp.ple_vocab_div > 0 ? (uint64_t) sp.ple_vocab_div : 1ull; for (uint64_t s : sizes) sum += s;
        out.total_rows = (sum + d - 1ull) / d * d; return out.total_rows > 0;
    }
    std::vector<int> remap(dir.shard_paths().size(), -1);
    auto map_sh = [&](int raw_i) -> int {
        if (raw_i < 0 || (size_t) raw_i >= remap.size()) return -1;
        int& m = remap[(size_t) raw_i]; if (m < 0) { m = (int) out.shard_paths.size(); out.shard_paths.push_back(dir.shard_paths()[(size_t) raw_i]); } return m;
    };
    auto add_seg = [&](const ShardTensor* wt, const ShardTensor* st) -> bool {
        if (!wt || wt->dtype != want_dt || wt->shape.size() != 2 || wt->shape[0] == 0 || (int64_t) wt->shape[1] != want_cols || wt->nbytes != wt->shape[0] * (uint64_t) out.code_row_bytes) { err = "qwen4exp: PLE shard mismatch"; return false; }
        const int cs = map_sh(wt->shard_idx); if (cs < 0) { err = "qwen4exp: PLE shard OOB"; return false; }
        int ss = 0; uint64_t so = 0;
        if (out.kind == StPleKind::Nvfp4) {
            if (!st || st->dtype != StDtype::F8_E4M3 || st->shape.size() != 2 || st->shape[0] != wt->shape[0] || (int64_t) st->shape[1] != hd / 16 || st->nbytes != wt->shape[0] * (uint64_t) out.scale_row_bytes || (ss = map_sh(st->shard_idx)) < 0) { err = "qwen4exp: NVFP4 PLE scale mismatch"; return false; }
            so = st->data_offset;
        }
        out.segments.push_back({out.total_rows, wt->shape[0], cs, wt->data_offset, ss, so}); out.total_rows += wt->shape[0]; return true;
    };
    if (single_w) return add_seg(single_w, nullptr);
    for (int i = 0; i < n_sh; ++i) if (!add_seg(found.at(i), out.kind == StPleKind::Nvfp4 ? dir.find_raw(spfx + std::to_string(i) + ".weight_scale") : nullptr)) return false;
    return out.total_rows > 0;
}
uint64_t st_ple_table_bytes(const std::string& path) {
    if (!is_safetensors_path(path)) return 0;
    SafetensorsDir dir; std::string err; Qwen4ExpSpec sp; StPleInfo info;
    return (dir.open(path, err) && parse_qwen4exp_spec(dir.config(), dir, sp, err, false) && parse_st_ple(dir, sp, info, err)) ? info.ram_bytes() : 0;
}
std::map<std::string, HcFp8Copy> build_st_hc_fp8_entries(const Qwen4ExpSpec& sp) {
    std::map<std::string, HcFp8Copy> m; const uint32_t lr = (uint32_t) sp.hc_lowrank, d = (uint32_t) sp.hc_dim();
    for (int64_t l = 0; l < sp.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        m[p + "hc_attn_down.weight"] = {"", lr, d, 0, 0}; m[p + "hc_attn_up.weight"] = {"", d, lr, 0, 0};
        m[p + "hc_ffn_down.weight"] = {"", lr, d, 0, 0}; m[p + "hc_ffn_up.weight"] = {"", d, lr, 0, 0};
    }
    m["output_hc_down.weight"] = {"", lr, d, 0, 0}; m["output_hc_up.weight"] = {"", d, lr, 0, 0}; return m;
}
void register_safetensors_provider() { core::register_safetensors_provider(std::make_unique<Qwen4ExpLayoutProvider>()); }

}  // namespace basalt::models::qwen4exp
