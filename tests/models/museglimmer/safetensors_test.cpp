// tests/models/museglimmer/safetensors_test.cpp - strictly pure-host bit-exact parity & negative tests for museglimmer direct HF.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/safetensors_layout.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
namespace {
namespace fs = std::filesystem;
namespace mg = basalt::models::museglimmer;
namespace nvfp4p = basalt::kernels::nvfp4p;
using namespace basalt::core;
constexpr int H = 256, FF = 512, NH = 2, NKV = 1, HD = 128, V = 300, VR = 384, L = 2;
constexpr const char* kText = "model.language_model.";
constexpr const char* kSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?)"
    R"(|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }
int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_mg_st_") + tag + "_" + std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};
struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; std::vector<uint8_t> data; };
bool write_text(const fs::path& p, const std::string& s) { std::ofstream f(p, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize) s.size()); return (bool) f; }
bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts, bool trunc = false) {
    std::string hdr = "{"; uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) hdr += (j ? "," : "") + std::to_string(ts[i].shape[j]);
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].data.size()) + "]}";
        off += ts[i].data.size();
    }
    hdr += "}"; const uint64_t hlen = hdr.size(); std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8); f.write(hdr.data(), (std::streamsize) hdr.size());
    for (size_t i = 0; i < ts.size(); ++i)
        if (const size_t n = (trunc && i + 1 == ts.size() && ts[i].data.size() > 8) ? ts[i].data.size() - 8 : ts[i].data.size(); n)
            f.write(reinterpret_cast<const char*>(ts[i].data.data()), (std::streamsize) n);
    return (bool) f;
}
std::vector<uint8_t> f32_b(float v) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &v, 4); return b; }
std::string json_esc(const std::string& s) { std::string o = "\""; for (char c : s) { if (c == '\\' || c == '"') o += '\\'; o += c; } return o + "\""; }
std::string utf8_cp(uint32_t cp) { return cp < 0x80 ? std::string(1, (char) cp) : std::string{(char) (0xC0 | (cp >> 6)), (char) (0x80 | (cp & 0x3F))}; }
struct FixtureOpts { bool raw_bf16 = false, qgkv_s2_skew = false, mlp_in_skew = false, truncate = false, index_only = false; uint8_t bad_scale_byte = 0; };
bool build_fixture(const fs::path& dir, const FixtureOpts& opt) {
    std::mt19937 rng(42);
    auto rand_u8 = [&](size_t n, int lo, int hi) { std::vector<uint8_t> b(n); std::uniform_int_distribution<int> d(lo, hi); for (uint8_t& x : b) x = (uint8_t) d(rng); return b; };
    auto bf16_vec = [&](size_t n) {
        std::vector<uint8_t> b(n * 2); std::uniform_real_distribution<float> d(-0.25f, 0.25f);
        for (size_t i = 0; i < n; ++i) { const uint16_t h = f32_to_bf16_rn(d(rng)); std::memcpy(b.data() + i * 2, &h, 2); }
        return b;
    };
    std::vector<SynTensor> s0, s1;
    auto push_fp4 = [&](std::vector<SynTensor>& dst, const std::string& base, uint64_t r, uint64_t K, float s2, uint8_t bad_sc = 0) {
        if (opt.raw_bf16) { dst.push_back({base + ".weight", "BF16", {r, K}, bf16_vec((size_t) (r * K))}); return; }
        dst.push_back({base + ".weight", "U8", {r, K / 2}, rand_u8((size_t) (r * K / 2), 0, 255)});
        auto sc = rand_u8((size_t) (r * K / 16), 0x08, 0x77); if (bad_sc && !sc.empty()) sc[0] = bad_sc;
        dst.push_back({base + ".weight_scale", "F8_E4M3", {r, K / 16}, std::move(sc)});
        dst.push_back({base + ".weight_scale_2", "F32", {}, f32_b(s2)});
    };
    push_fp4(s0, std::string(kText) + "embed_tokens", V, H, 0.0025f); push_fp4(s0, "lm_head", V, H, 0.0035f);
    s0.push_back({std::string(kText) + "norm.weight", "BF16", {H}, bf16_vec(H)});
    for (int l = 0; l < L; ++l) {
        auto& dst = (l == 0) ? s0 : s1; const std::string P = std::string(kText) + "layers." + std::to_string(l) + ".";
        const float sq = 0.004f + 0.001f * (float) l, sm = 0.006f + 0.001f * (float) l, si = 0.25f + 0.1f * (float) l;
        push_fp4(dst, P + "self_attn.q_proj", NH * HD, H, sq, (l == 0) ? opt.bad_scale_byte : 0); push_fp4(dst, P + "self_attn.gate_proj", NH * HD, H, sq);
        push_fp4(dst, P + "self_attn.k_proj", NKV * HD, H, sq); push_fp4(dst, P + "self_attn.v_proj", NKV * HD, H, (opt.qgkv_s2_skew && l == 1) ? sq * 2.0f : sq);
        push_fp4(dst, P + "self_attn.o_proj", H, NH * HD, 0.005f);
        push_fp4(dst, P + "mlp.gate_proj", FF, H, sm); push_fp4(dst, P + "mlp.up_proj", FF, H, sm); push_fp4(dst, P + "mlp.down_proj", H, FF, 0.007f);
        if (!opt.raw_bf16) {
            dst.push_back({P + "mlp.gate_proj.input_scale", "F32", {}, f32_b(si)});
            dst.push_back({P + "mlp.up_proj.input_scale", "F32", {}, f32_b((opt.mlp_in_skew && l == 1) ? si * 1.5f : si)});
            dst.push_back({P + "mlp.down_proj.input_scale", "F32", {}, f32_b(0.5f)});
        }
        for (const char* nm : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"}) dst.push_back({P + nm + ".weight", "BF16", {H}, bf16_vec(H)});
    }
    std::string wm = "{\"weight_map\":{", qcfg; bool first = true;
    auto add_wm = [&](const std::vector<SynTensor>& ts, const char* fn) { for (const auto& t : ts) { if (!first) wm += ","; first = false; wm += "\"" + t.name + "\":\"" + fn + "\""; } };
    add_wm(s0, "model-00001-of-00002.safetensors"); add_wm(s1, "model-00002-of-00002.safetensors"); wm += "}}";
    if (!opt.raw_bf16) {
        qcfg = ",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"MIXED_PRECISION\",\"quantized_layers\":{"; bool qf = true;
        auto add_q = [&](const std::string& k, const char* algo) { if (!qf) qcfg += ","; qf = false; qcfg += "\"" + k + "\":{\"quant_algo\":\"" + algo + "\",\"group_size\":16}"; };
        add_q(std::string(kText) + "embed_tokens", "W4A16_NVFP4"); add_q("lm_head", "W4A16_NVFP4");
        for (int l = 0; l < L; ++l) {
            const std::string P = std::string(kText) + "layers." + std::to_string(l) + ".";
            for (const char* n : {"q_proj", "gate_proj", "k_proj", "v_proj", "o_proj"}) add_q(P + "self_attn." + n, "W4A16_NVFP4");
            for (const char* n : {"gate_proj", "up_proj", "down_proj"}) add_q(P + "mlp." + n, "NVFP4");
        }
        qcfg += "}}";
    }
    const std::string cfg = "{\"model_type\":\"muse_glimmer\",\"image_token_id\":290,\"video_token_id\":291" + qcfg +
        ",\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"num_hidden_layers\":2,\"hidden_size\":256,\"intermediate_size\":512,"
        "\"vocab_size\":300,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":128,\"sliding_window\":2048,"
        "\"layer_types\":[\"sliding_attention\",\"full_attention\"],\"layer_rope_theta\":[500000.0,0.0],"
        "\"rope_parameters\":{\"rope_type\":\"default\",\"rope_theta\":500000.0},\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,"
        "\"qk_scale_factor\":3.87,\"output_multiplier\":0.25,\"final_logit_softcapping\":20.0,\"max_position_embeddings\":4096,"
        "\"attention_bias\":false,\"hidden_activation\":\"silu\",\"tie_word_embeddings\":false}}";
    std::string vocab = "{", added = "["; uint32_t next_cp = 256;
    for (int b = 0; b < 256; ++b) { const bool pl = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255); vocab += (b ? "," : "") + json_esc(utf8_cp(pl ? (uint32_t) b : next_cp++)) + ":" + std::to_string(b); }
    vocab += ",\"ab\":256}";
    for (int i = 0; i < 20; ++i) added += (i ? "," : "") + std::string("{\"id\":") + std::to_string(280 + i) + ",\"content\":\"<|sp_" + std::to_string(i) + "|>\",\"special\":true}";
    const std::string tj = "{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab + ",\"merges\":[[\"a\",\"b\"]],\"ignore_merges\":true},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":" +
        json_esc(kSplit) + "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},\"decoder\":{\"type\":\"ByteLevel\"},\"added_tokens\":" + added + "]}";
    if (!write_text(dir / "config.json", cfg) || !write_text(dir / "model.safetensors.index.json", wm) || !write_text(dir / "tokenizer.json", tj) ||
        !write_text(dir / "chat_template.jinja", "{{ messages }}") || !write_text(dir / "tokenizer_config.json", "{\"bos_token\":\"<|sp_0|>\",\"eos_token\":\"<|sp_1|>\",\"add_bos_token\":true}")) return false;
    return opt.index_only || (write_shard(dir / "model-00001-of-00002.safetensors", s0) && write_shard(dir / "model-00002-of-00002.safetensors", s1, opt.truncate));
}

std::string find_python_with_numpy() {
    const fs::path root = to_path(BASALT_SOURCE_DIR);
    for (const std::string& cand : {from_path(root / ".venv" / "Scripts" / "python.exe"), from_path(root / ".venv" / "bin" / "python"), std::string("python3"), std::string("python")})
        if (basalt::platform::spawn_and_wait({cand, "-c", "import numpy"}) == 0) return cand;
    return {};
}

void test_positive_and_basalt_parity() {
    TempDir td("pos"); const fs::path hf = td.dir / "hf"; fs::create_directories(hf);
    check(build_fixture(hf, {}), "pos: build multi-shard muse_glimmer NVFP4 fixture");
    ModelFile mf; std::string err;
    check(mf.open(from_path(hf), err, true) && mf.source_kind() == ModelSourceKind::Safetensors && mf.register_gguf_view(err), "pos: open + register_gguf_view");
    const SafetensorsDir& st = *mf.safetensors(); const basalt::GgufFile gg(from_path(hf));
    check(mg::validate_meta(gg).empty() && mg::describe_meta(gg).n_vocab == V, "pos: validate_meta + describe_meta");
    const Json* kv = mf.meta().get("gguf_kv");
    bool all9 = kv != nullptr && kv->get("museglimmer.vision.block_count") == nullptr;
    for (const char* k : {"museglimmer.attention.layer_norm_rms_epsilon", "museglimmer.attention.sliding_window", "museglimmer.attention.sliding_window_pattern",
                          "museglimmer.attention.post_norm_epsilon", "museglimmer.attention.q_scale", "museglimmer.output_multiplier",
                          "museglimmer.final_logit_softcapping", "museglimmer.image_token_id", "tokenizer.ggml.tokens"}) if (!kv || !kv->get(k)) all9 = false;
    check(all9 && kv->get("tokenizer.ggml.tokens")->count == (uint64_t) V && kv->get("museglimmer.attention.sliding_window_pattern")->items.size() == L &&
          kv->get("museglimmer.attention.sliding_window_pattern")->items[0].b && !kv->get("museglimmer.attention.sliding_window_pattern")->items[1].b, "pos: all 9 mandatory gguf_kv keys + no vision key");
    std::vector<uint8_t> vj, mj, tj, cj;
    check(mf.read("tokenizer/vocab.json", vj, err) && mf.read("tokenizer/merges.txt", mj, err) && mf.read("tokenizer/token_type.json", tj, err) && mf.read("tokenizer/tokenizer.json", cj, err) &&
          std::string_view((const char*) cj.data(), cj.size()) == "{\"pre\": \"museglimmer\"}", "pos: lazy tokenizer/* synthesis + pre=museglimmer");
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack({(const char*) vj.data(), vj.size()}, {(const char*) tj.data(), tj.size()}, V, {281}, pv, err), "pos: grammar::vocab_from_pack");
    struct MatSpec { std::string gn; std::vector<std::string> bases; std::vector<int64_t> rows; int64_t K, R; };
    std::vector<MatSpec> mats = {{"token_embd", {std::string(kText) + "embed_tokens"}, {V}, H, VR}, {"output", {"lm_head"}, {V}, H, VR}};
    for (int l = 0; l < L; ++l) {
        const std::string P = std::string(kText) + "layers." + std::to_string(l) + ".", b = "blk." + std::to_string(l) + ".";
        mats.push_back({b + "attn_qgkv", {P + "self_attn.q_proj", P + "self_attn.gate_proj", P + "self_attn.k_proj", P + "self_attn.v_proj"}, {NH * HD, NH * HD, NKV * HD, NKV * HD}, H, 2 * NH * HD + 2 * NKV * HD});
        mats.push_back({b + "attn_output", {P + "self_attn.o_proj"}, {H}, NH * HD, H});
        mats.push_back({b + "ffn_gate", {P + "mlp.gate_proj"}, {FF}, H, FF}); mats.push_back({b + "ffn_up", {P + "mlp.up_proj"}, {FF}, H, FF}); mats.push_back({b + "ffn_down", {P + "mlp.down_proj"}, {H}, FF, H});
    }
    std::vector<std::pair<std::vector<uint8_t>, float>> built(mats.size());
    bool host_mats_ok = true;
    for (size_t mi = 0; mi < mats.size(); ++mi) {
        const auto& m = mats[mi]; auto& [got, s2] = built[mi];
        if (!mg::build_nvfp4_planes_host(st, m.bases, m.rows, m.K, m.R, got, s2, err)) { host_mats_ok = false; break; }
        float exp_s2 = 0.0f; std::vector<uint8_t> exp_c, exp_s;
        if (!st.read_raw_scalar_f32(m.bases[0] + ".weight_scale_2", exp_s2, err) || s2 != exp_s2) { host_mats_ok = false; break; }
        for (const auto& base : m.bases) {
            std::vector<uint8_t> wc, ws;
            if (!st.read_raw_bytes(base + ".weight", wc, err) || !st.read_raw_bytes(base + ".weight_scale", ws, err)) { host_mats_ok = false; break; }
            exp_c.insert(exp_c.end(), wc.begin(), wc.end()); exp_s.insert(exp_s.end(), ws.begin(), ws.end());
        }
        const size_t sc_off = nvfp4p::scale_offset(m.R, m.K), groups = (size_t) (m.K / 16), log_r = exp_s.size() / groups;
        if (!host_mats_ok || std::memcmp(got.data(), exp_c.data(), exp_c.size()) != 0) { host_mats_ok = false; break; }
        for (size_t i = exp_c.size(); i < sc_off; ++i) if (got[i] != 0) host_mats_ok = false;
        for (int64_t r = 0; r < m.R && host_mats_ok; ++r) for (size_t g = 0; g < groups; ++g)
            if (got[sc_off + nvfp4p::scale_index(r, (int64_t) g, m.K)] != ((size_t) r < log_r ? exp_s[(size_t) r * groups + g] : 0u)) host_mats_ok = false;
    }
    check(host_mats_ok, "host: all 12 NVFP4 matrices E2M1 codes, pad128 tails, 128x4 tiled scales & s2 exact");
    std::vector<std::pair<float, float>> mlp_in(L); bool mlp_ok = true;
    for (int l = 0; l < L; ++l)
        if (!mg::validate_layer_mlp_scales(st, std::string(kText) + "layers." + std::to_string(l) + ".", mlp_in[l].first, mlp_in[l].second, err) ||
            mlp_in[l].first != 0.25f + 0.1f * (float) l || mlp_in[l].second != 0.5f) mlp_ok = false;
    check(mlp_ok, "host: validate_layer_mlp_scales exact on all layers");
    std::vector<std::pair<std::string, bool>> norms = {{"output_norm.weight", false}};
    for (int l = 0; l < L; ++l) for (const char* n : {"attn_norm.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight"}) norms.push_back({"blk." + std::to_string(l) + "." + n, true});
    bool norms_ok = true;
    for (const auto& [nm, centered] : norms) {
        std::vector<uint16_t> nb; std::vector<float> nf; std::vector<uint8_t> raw;
        if (!mg::read_st_norm_bf16(st, nm, H, nb, err) || !mg::read_st_norm_f32(st, nm, H, centered, nf, err) ||
            !st.read_raw_bytes(mg::hf_norm_name(st, nm), raw, err) || raw.size() != (size_t) H * 2 || std::memcmp(nb.data(), raw.data(), raw.size()) != 0) { norms_ok = false; break; }
        for (int i = 0; i < H; ++i) if (nf[(size_t) i] != (centered ? 1.0f + bf16_bits_to_f32(nb[(size_t) i]) : bf16_bits_to_f32(nb[(size_t) i]))) norms_ok = false;
    }
    check(norms_ok, "host: all 5 norm kinds BF16 bytes & full-H FP32 1+w vs w exact");
    if (const std::string py = find_python_with_numpy(); !py.empty()) {
        const fs::path pack = td.dir / "ref.basalt";
        const std::string conv = from_path(to_path(BASALT_SOURCE_DIR) / "tools" / "convert" / "convert.py");
        check(basalt::platform::spawn_and_wait({py, conv, "--checkpoint", from_path(hf), "--out", from_path(pack)}) == 0 && fs::exists(pack), "parity: convert.py built reference .basalt");
        ModelFile ref; check(ref.open(from_path(pack), err) && ref.load_meta(err), "parity: open reference .basalt");
        const auto* gg_sec = ref.find("gguf"); const Json *rt = ref.meta().get("tensors"), *mt = mf.meta().get("tensors");
        bool meta_t_ok = rt && mt && rt->members.size() == mt->members.size();
        if (meta_t_ok) for (const auto& [k, rv] : rt->members) {
            const Json* mv = mt->get(k);
            if (!mv || mv->get("type_id")->u64() != rv.get("type_id")->u64() || mv->get("bytes")->u64() != rv.get("bytes")->u64() || mv->get("shape")->items.size() != rv.get("shape")->items.size()) { meta_t_ok = false; break; }
            for (size_t i = 0; i < rv.get("shape")->items.size(); ++i) if (mv->get("shape")->items[i].u64() != rv.get("shape")->items[i].u64()) meta_t_ok = false;
        }
        check(meta_t_ok, "parity: meta.tensors (type_id/shape/bytes) matches .basalt for plan_memory()");
        auto read_ref = [&](const std::string& name) {
            const Json* tj2 = rt->get(name); std::vector<uint8_t> b((size_t) tj2->get("bytes")->u64()); std::string e2;
            const auto* sec = (tj2->get("section") && tj2->get("section")->is_string()) ? ref.find(tj2->get("section")->s) : gg_sec;
            check(sec && read_range_at(FileRange(sec->path, sec->offset + tj2->get("offset")->u64(), b.size()), 0, b.data(), b.size(), e2), name.c_str());
            return b;
        };
        for (size_t mi = 0; mi < mats.size(); ++mi) {
            float rs2 = 0.0f; const auto rw = read_ref(mats[mi].gn + ".weight"), rs = read_ref(mats[mi].gn + ".scale"); std::memcpy(&rs2, rs.data(), 4);
            check(built[mi].first == rw && built[mi].second == rs2, ("parity: byte-exact " + mats[mi].gn).c_str());
        }
        for (int l = 0; l < L; ++l) {
            const std::string b = "blk." + std::to_string(l) + "."; float rg = 0, rd = 0;
            const auto rgi = read_ref(b + "ffn_gate.input_scale"), rdi = read_ref(b + "ffn_down.input_scale"); std::memcpy(&rg, rgi.data(), 4); std::memcpy(&rd, rdi.data(), 4);
            check(mlp_in[l].first == rg && mlp_in[l].second == rd, ("parity: MLP input_scales " + b).c_str());
        }
        bool ref_norms_ok = true;
        for (const auto& [nm, _] : norms) { std::vector<uint16_t> nb; const auto rn = read_ref(nm); if (!mg::read_st_norm_bf16(st, nm, H, nb, err) || rn.size() != nb.size() * 2 || std::memcmp(nb.data(), rn.data(), rn.size()) != 0) ref_norms_ok = false; }
        check(ref_norms_ok, "parity: all norms byte-exact vs .basalt");
        std::vector<uint8_t> rv, rm, rt2, rc; Json jgv, jrv, jgt, jrt, jgc, jrc;
        auto pj = [&](const std::vector<uint8_t>& b, Json& j) { return parse_json((const char*) b.data(), b.size(), j, err, true); };
        auto tok_eq = [&]() {
            if (!ref.read("tokenizer/vocab.json", rv, err) || !ref.read("tokenizer/merges.txt", rm, err) || !ref.read("tokenizer/token_type.json", rt2, err) || !ref.read("tokenizer/tokenizer.json", rc, err) ||
                !pj(vj, jgv) || !pj(rv, jrv) || !pj(tj, jgt) || !pj(rt2, jrt) || !pj(cj, jgc) || !pj(rc, jrc) || jgv.members.size() != jrv.members.size() || jgt.items.size() != jrt.items.size() || mj != rm) return false;
            for (const auto& [k, v] : jgv.members) if (const Json* o = jrv.get(k); !o || o->u64() != v.u64()) return false;
            for (size_t i = 0; i < jgt.items.size(); ++i) if (jgt.items[i].u64() != jrt.items[i].u64()) return false;
            return jgc.get("pre") && jrc.get("pre") && jgc.get("pre")->s == jrc.get("pre")->s;
        };
        check(tok_eq(), "parity: tokenizer vocab/merges/types/pre match .basalt");
    }
}
void test_negative_and_index_only() {
    auto open_case = [](const char* tag, const FixtureOpts& opt, SafetensorsDir& st, std::string& err) { TempDir td(tag); build_fixture(td.dir, opt); return st.open(from_path(td.dir), err); };
    auto qgkv_fail = [](const char* tag, const FixtureOpts& opt, int layer) {
        TempDir td(tag); build_fixture(td.dir, opt); SafetensorsDir st; std::string err; std::vector<uint8_t> p; float s2 = 0;
        const std::string P = std::string(kText) + "layers." + std::to_string(layer) + ".self_attn.";
        return st.open(from_path(td.dir), err) && !mg::build_nvfp4_planes_host(st, {P + "q_proj", P + "gate_proj", P + "k_proj", P + "v_proj"}, {NH * HD, NH * HD, NKV * HD, NKV * HD}, H, 2 * NH * HD + 2 * NKV * HD, p, s2, err);
    };
    { SafetensorsDir st; std::string err; check(!open_case("bf16", {.raw_bf16 = true}, st, err) && err.find("convert.py") != std::string::npos, "neg: reject raw BF16 dir"); }
    check(qgkv_fail("s2skew", {.qgkv_s2_skew = true}, 1), "neg: reject mismatched attn_qgkv weight_scale_2");
    { TempDir td("inskew"); build_fixture(td.dir, {.mlp_in_skew = true}); SafetensorsDir st; std::string err; float a = 0, b = 0;
      check(st.open(from_path(td.dir), err) && !mg::validate_layer_mlp_scales(st, std::string(kText) + "layers.1.", a, b, err), "neg: reject mismatched MLP input_scale"); }
    for (uint8_t bad : {uint8_t{0x7Fu}, uint8_t{0x80u}}) check(qgkv_fail("badsc", {.bad_scale_byte = bad}, 0), "neg: reject invalid UE4M3 scale byte 0x7F/0x80");
    { SafetensorsDir st; std::string err; check(!open_case("trunc", {.truncate = true}, st, err), "neg: reject truncated shard EOF"); }
    { SafetensorsDir st; std::string err; check(open_case("idxonly", {.index_only = true}, st, err) && st.metadata_only(), "edge: metadata_only index-only dir stays green"); }
}
}  // namespace
int main() { mg::register_safetensors_provider(); test_positive_and_basalt_parity(); test_negative_and_index_only(); std::printf("%s\n", g_fail ? "FAILED" : "all passed"); return g_fail ? 1 : 0; }
