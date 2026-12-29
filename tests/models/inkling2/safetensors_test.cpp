// tests/models/inkling2/safetensors_test.cpp - strictly pure-host parity & negative tests for inkling2 direct HF.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "models/inkling2/safetensors_layout.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <tuple>
#include <vector>
namespace {
namespace fs = std::filesystem;
namespace ik = basalt::models::inkling2;
using namespace basalt::core;
constexpr int H = 128, NH = 2, NKV = 1, HD = 32, DREL = 16, FF = 128, NE = 4, L = 3, CONV = 4, VOCAB = 32, UNPADDED = 24;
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
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_ik2_st_") + tag + "_" +
              std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};
struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; std::vector<uint8_t> data; };
bool write_text(const fs::path& p, const std::string& s) { std::ofstream f(p, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize) s.size()); return (bool) f; }
bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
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
    for (const auto& t : ts) if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}
std::string json_esc(const std::string& s) { std::string o = "\""; for (char c : s) { if (c == '\\' || c == '"') o += '\\'; o += c; } return o + "\""; }

struct Opts { bool omit_qcfg = false, mx_comp = false, e8m0_scales = false, text_root = false; };
bool build_fixture(const fs::path& dir, const Opts& opt) {
    std::mt19937 rng(17);
    auto u8v = [&](size_t n, int lo, int hi) { std::vector<uint8_t> b(n); std::uniform_int_distribution<int> d(lo, hi); for (uint8_t& x : b) x = (uint8_t) d(rng); return b; };
    auto e4v = [&](size_t n) { auto b = u8v(n, 0, 255); for (uint8_t& x : b) if ((x & 0x7Fu) == 0x7Fu) x &= 0xFEu; return b; };
    auto bfv = [&](size_t n) {
        std::vector<uint8_t> b(n * 2); std::uniform_real_distribution<float> d(-0.5f, 0.5f);
        for (size_t i = 0; i < n; ++i) { const uint16_t h = f32_to_bf16_rn(d(rng)); std::memcpy(b.data() + i * 2, &h, 2); }
        return b;
    };
    auto f32v = [&](size_t n, float lo, float hi) {
        std::vector<uint8_t> b(n * 4); std::uniform_real_distribution<float> d(lo, hi);
        for (size_t i = 0; i < n; ++i) { const float v = d(rng); std::memcpy(b.data() + i * 4, &v, 4); }
        return b;
    };
    std::vector<SynTensor> ts;
    const std::string P = "model.llm.";
    ts.push_back({P + "embed.weight", "BF16", {VOCAB, H}, bfv(VOCAB * H)});
    ts.push_back({P + "unembed.weight", "BF16", {VOCAB, H}, bfv(VOCAB * H)});
    for (const char* n : {"embed_norm.weight", "norm.weight"}) ts.push_back({P + n, "BF16", {H}, bfv(H)});
    ts.push_back({P + "attn_res.output_query", "F32", {H}, f32v(H, -1.0f, 1.0f)});
    ts.push_back({P + "attn_res.attn_queries.0", "F32", {3, H}, f32v(3 * H, -1.0f, 1.0f)});
    ts.push_back({P + "attn_res.attn_queries.1", "F32", {H}, f32v(H, -1.0f, 1.0f)});
    for (int l = 0; l < L; ++l) ts.push_back({P + "attn_res.mlp_queries." + std::to_string(l), "F32", {H}, f32v(H, -1.0f, 1.0f)});
    ts.push_back({P + "middle_cycle_cross_pass_queries", "F32", {2, H}, f32v(2 * H, -1.0f, 1.0f)});
    ts.push_back({P + "middle_cycle_cross_pass_kv_queries", "F32", {2, H}, f32v(2 * H, -1.0f, 1.0f)});
    for (int l = 0; l < L; ++l) {
        const std::string lp = P + "layers." + std::to_string(l) + ".";
        for (const auto& [n, r, c] : std::initializer_list<std::tuple<const char*, uint64_t, uint64_t>>{
                 {"attn.wq_du.weight", NH * HD, H}, {"attn.wk_dv.weight", NKV * HD, H}, {"attn.wv_dv.weight", NKV * HD, H},
                 {"attn.wr_du.weight", NH * DREL, H}, {"attn.gate_attn.weight", NH * HD, H}, {"attn.attn_sink_proj.weight", NH, H},
                 {"attn.wo_ud.weight", H, NH * HD}, {"attn.q_l2_clip.scale", NH, HD}, {"attn.rel_l2_clip.scale", NH, DREL},
                 {"attn.rel_logits_proj.proj", DREL, 1024}}) ts.push_back({lp + n, "BF16", {r, c}, bfv((size_t) (r * c))});
        if (l != 1) {
            ts.push_back({lp + "attn_norm.weight", "BF16", {H}, bfv(H)});
            for (const char* n : {"k_sconv", "v_sconv"}) ts.push_back({lp + "attn." + n + ".weight", "BF16", {NKV * HD, 1, CONV}, bfv(NKV * HD * CONV)});
        } else {
            for (const char* n : {"q_input_norm", "k_input_norm", "v_input_norm"}) ts.push_back({lp + n + ".weight", "BF16", {H}, bfv(H)});
            for (const char* n : {"k_sconv", "v_sconv"}) {
                ts.push_back({lp + "attn." + n + ".static_w", "BF16", {CONV, NKV * HD}, bfv(CONV * NKV * HD)});
                ts.push_back({lp + "attn." + n + ".weight_proj", "BF16", {NKV * CONV, H}, bfv(NKV * CONV * H)});
            }
            for (const char* s : {"attn", "k", "v", "mlp"}) {
                ts.push_back({lp + "controllers." + s + ".down_weight", "BF16", {64, 2 * H}, bfv(64 * 2 * H)});
                ts.push_back({lp + "controllers." + s + ".gain_weight", "BF16", {H, 64}, bfv(H * 64)});
                ts.push_back({lp + "controllers." + s + ".forget_weight", "BF16", {H, 64}, bfv(H * 64)});
            }
        }
        ts.push_back({lp + "attn_sconv.weight", "BF16", {H, 1, CONV}, bfv(H * CONV)});
        ts.push_back({lp + "mlp_sconv.weight", "BF16", {H, 1, CONV}, bfv(H * CONV)});
        ts.push_back({lp + "mlp_norm.weight", "BF16", {H}, bfv(H)});
        ts.push_back({lp + "mlp.gate.weight", "BF16", {NE, H}, bfv(NE * H)});
        ts.push_back({lp + "mlp.gate.bias", "F32", {NE}, f32v(NE, -0.5f, 0.5f)});
        const std::string ep = lp + "mlp.experts.";
        if (l < 2) {
            ts.push_back({ep + "w13_weight", "U8", {NE, 2 * FF, H / 2}, u8v(NE * 2 * FF * (H / 2), 0, 255)});
            ts.push_back({ep + "w13_weight_scale", "F8_E4M3", {NE, 2 * FF, H / 16}, u8v(NE * 2 * FF * (H / 16), 0x08, 0x76)});
            ts.push_back({ep + "w13_weight_amax", "F32", {NE}, f32v(NE, 0.5f, 2.0f)});
            ts.push_back({ep + "w13_weight_outer_scale_denominator", "F32", {1}, f32v(1, 2000.0f, 3000.0f)});
            ts.push_back({ep + "w2_weight", "U8", {NE, H, FF / 2}, u8v(NE * H * (FF / 2), 0, 255)});
            ts.push_back({ep + "w2_weight_scale", "F8_E4M3", {NE, H, FF / 16}, u8v(NE * H * (FF / 16), 0x08, 0x76)});
            ts.push_back({ep + "w2_weight_amax", "F32", {NE}, f32v(NE, 0.5f, 2.0f)});
            ts.push_back({ep + "w2_weight_outer_scale_denominator", "F32", {1}, f32v(1, 2000.0f, 3000.0f)});
        } else {
            const char* sdt = opt.e8m0_scales ? "F8_E8M0" : "U8";
            ts.push_back({ep + "w13_weight", "F8_E4M3", {NE, 2 * FF, H}, e4v(NE * 2 * FF * H)});
            ts.push_back({ep + "w13_weight_scale", sdt, {NE, 2 * FF, H / 32}, u8v(NE * 2 * FF * (H / 32), 110, 140)});
            ts.push_back({ep + "w2_weight", "F8_E4M3", {NE, H, FF}, e4v(NE * H * FF)});
            ts.push_back({ep + "w2_weight_scale", sdt, {NE, H, FF / 32}, u8v(NE * H * (FF / 32), 110, 140)});
            if (opt.mx_comp) ts.push_back({ep + "w13_weight_amax", "F32", {NE}, f32v(NE, 1.0f, 2.0f)});
        }
    }
    const std::string text_cfg =
        "{\"model_type\":\"inkling2_loop_text\",\"model_max_length\":65536,\"hidden_size\":128,\"num_hidden_layers\":3,"
        "\"vocab_size\":32,\"unpadded_vocab_size\":24,\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":32,"
        "\"d_rel\":16,\"rel_extent\":1024,\"q_bias\":false,\"o_bias\":false,\"log_scaling_n_floor\":8192,\"log_scaling_alpha\":0.1,"
        "\"rms_norm_eps\":1e-6,\"use_value_norm_no_gamma\":true,\"qk_l2_clip_threshold\":22.6,\"rel_l2_clip_threshold\":8.0,"
        "\"local_layer_ids\":[0,2],\"sconv_kernel_size\":4,\"final_logit_softcapping\":30.0,\"sliding_window_size\":1024,"
        "\"n_layers_per_attn_res_block\":1,\"attn_res_normalize_values\":true,\"n_routed_experts\":4,\"num_experts_per_tok\":2,"
        "\"n_shared_experts\":0,\"intermediate_size\":128,\"mlp_gate_softcap\":4.0,\"mlp_up_softcap\":25.0,\"route_scale\":8.0,"
        "\"use_gate_bias\":true,\"loop_config\":{\"core_start\":1,\"core_end\":2,\"num_passes\":2,\"gate_rank\":64,\"is_varloop\":false}}";
    const std::string cfg = opt.text_root ? text_cfg
        : ("{\"model_type\":\"inkling2_loop\",\"text_config\":" + text_cfg + "}");
    const std::string qcfg =
        "{\"model\":{\"parameter_groups\":[{\"weight_transform\":\"nvfp4_nearest\",\"weight_scale_format\":\"amax_denominator\","
        "\"tensors\":[\"model.llm.layers.0.mlp.experts.w13_weight\",\"model.llm.layers.0.mlp.experts.w2_weight\","
        "\"model.llm.layers.1.mlp.experts.w13_weight\",\"model.llm.layers.1.mlp.experts.w2_weight\"]},"
        "{\"weight_transform\":\"mxfp8_nearest\",\"tensors\":[\"model.llm.layers.2.mlp.experts.w13_weight\",\"model.llm.layers.2.mlp.experts.w2_weight\"]}]}}";
    std::string vocab = "{", added = "[";
    for (int i = 0; i < 16; ++i) vocab += (i ? "," : "") + std::string("\"") + (char) ('a' + i) + "\":" + std::to_string(i);
    const char* sp_toks[8] = {"<|endoftext|>", "<|message_user|>", "<|message_model|>", "<|content_text|>",
                              "<|end_message|>", "<|content_model_end_sampling|>", "<|unused_200054|>", "<|extra|>"};
    for (int i = 0; i < 8; ++i) added += (i ? "," : "") + std::string("{\"id\":") + std::to_string(16 + i) + ",\"content\":\"" + sp_toks[i] + "\",\"special\":true}";
    const std::string tj = "{\"model\":{\"type\":\"BPE\",\"vocab\":" + vocab + "},\"merges\":[],\"ignore_merges\":true},"
        "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":" + json_esc(kSplit) +
        "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},"
        "\"added_tokens\":" + added + "]}";
    std::vector<SynTensor> mtp = {{"fuse_weight", "BF16", {2, 2}, bfv(4)}};
    bool ok = write_text(dir / "config.json", cfg) && write_text(dir / "tokenizer.json", tj) && write_text(dir / "tokenizer_config.json", "{\"eos_token\":\"<|endoftext|>\"}") &&
              write_shard(dir / "model-00001-of-00001.safetensors", ts) && write_shard(dir / "mtp.safetensors", mtp);
    if (!opt.omit_qcfg) ok = ok && write_text(dir / "hf_quant_config.json", qcfg);
    return ok;
}
std::string find_python_with_numpy() {
    const fs::path root = to_path(BASALT_SOURCE_DIR);
    for (const std::string& c : {from_path(root / ".venv" / "Scripts" / "python.exe"), from_path(root / ".venv" / "bin" / "python"), std::string("python3"), std::string("python")})
        if (basalt::platform::spawn_and_wait({c, "-c", "import numpy"}) == 0) return c;
    return {};
}
void test_inline_fixture(bool e8m0, bool text_root, const char* tag) {
    TempDir td(tag); const fs::path hf = td.dir / "hf"; fs::create_directories(hf);
    check(build_fixture(hf, {.e8m0_scales = e8m0, .text_root = text_root}), tag);
    ModelFile mf; std::string err;
    check(mf.open(from_path(hf), err, true) && mf.source_kind() == ModelSourceKind::Safetensors && mf.register_gguf_view(err), "open + register_gguf_view");
    const SafetensorsDir& st = *mf.safetensors();
    const Json* kv = mf.meta().get("gguf_kv");
    check(kv && kv->get("tokenizer.ggml.tokens")->count == UNPADDED && mf.find("experts.layout") != nullptr, "meta unpadded_vocab + held experts.layout");
    std::vector<uint8_t> vj, tj, cj;
    check(mf.read("tokenizer/vocab.json", vj, err) && mf.read("tokenizer/token_type.json", tj, err) && mf.read("tokenizer/tokenizer.json", cj, err) &&
          std::string_view((const char*) cj.data(), cj.size()) == "{\"pre\": \"inkling2\"}", "tokenizer pre=inkling2");
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack({(const char*) vj.data(), vj.size()}, {(const char*) tj.data(), tj.size()}, UNPADDED, {16}, pv, err), "grammar::vocab_from_pack");
    // Verify BF16->F32 small, conv, flip, stack transforms against raw HF bytes.
    const std::vector<bool> swa = {true, false, true};
    std::vector<float> f32_conv(NKV * HD * CONV), f32_flip(NKV * HD * CONV), f32_stack(4 * H), f32_norm(H);
    check(ik::read_st_f32_tensor(st, swa, 1, 2, H, CONV, "blk.0.attn_norm.weight", H, f32_norm.data(), err) &&
          ik::read_st_f32_tensor(st, swa, 1, 2, H, CONV, "blk.0.attn_k_conv.weight", f32_conv.size(), f32_conv.data(), err) &&
          ik::read_st_f32_tensor(st, swa, 1, 2, H, CONV, "blk.1.attn_k_conv.weight", f32_flip.size(), f32_flip.data(), err) &&
          ik::read_st_f32_tensor(st, swa, 1, 2, H, CONV, "blk.1.loop_msg_query.weight", f32_stack.size(), f32_stack.data(), err), "read_st_f32_tensor small/conv/flip/stack");
    std::vector<uint8_t> raw_flip, raw_q, raw_kv;
    check(st.read_raw_bytes("model.llm.layers.1.attn.k_sconv.static_w", raw_flip, err) &&
          st.read_raw_bytes("model.llm.middle_cycle_cross_pass_queries", raw_q, err) &&
          st.read_raw_bytes("model.llm.middle_cycle_cross_pass_kv_queries", raw_kv, err), "read raw flip/stack");
    bool flip_ok = true;
    for (int c = 0; c < NKV * HD; ++c) for (int k = 0; k < CONV; ++k) {
        uint16_t b = 0; std::memcpy(&b, raw_flip.data() + ((size_t) (CONV - 1 - k) * (NKV * HD) + c) * 2, 2);
        if (f32_flip[(size_t) c * CONV + k] != bf16_bits_to_f32(b)) flip_ok = false;
    }
    check(flip_ok && std::memcmp(f32_stack.data(), raw_q.data(), H * 4) == 0 &&
          std::memcmp(f32_stack.data() + H, raw_kv.data(), 2 * H * 4) == 0 &&
          std::memcmp(f32_stack.data() + 3 * H, raw_q.data() + H * 4, H * 4) == 0, "flip & stack values exact");
    std::vector<std::vector<RepackExpertSpec>> specs;
    check(ik::build_st_expert_specs(st, L, NE, H, FF, specs, err) && specs.size() == L && specs[0].size() == NE &&
          specs[0][0].repack.mode == RepackMode::Nvfp4Type40FusedEvenOdd && specs[2][0].repack.mode == RepackMode::Mxfp8Type46FusedEvenOdd, "build_st_expert_specs");
    bool rep_ok = true;
    for (int l = 0; l < L && rep_ok; ++l) for (int e = 0; e < NE && rep_ok; ++e) {
        const auto& sp = specs[(size_t) l][(size_t) e];
        std::vector<uint8_t> raw((size_t) sp.raw_bytes), out((size_t) sp.blob_bytes);
        for (uint8_t si = 0; si < sp.n_slices; ++si) {
            const auto& sl = sp.slices[si];
            if (!read_range_at(FileRange(st.shard_paths()[(size_t) sl.shard_idx], sl.file_offset, sl.bytes), 0, raw.data() + sl.raw_offset, sl.bytes, err)) rep_ok = false;
        }
        if (!repack_expert_blob(sp.repack, raw.data(), raw.size(), out.data(), err)) rep_ok = false;
    }
    check(rep_ok, "repack_expert_blob succeeds for all NVFP4 & MXFP8 experts");
}

void test_convert_py_parity() {
    const std::string py = find_python_with_numpy();
    if (py.empty()) return;
    TempDir td("pypar"); const fs::path hf = td.dir / "hf", pack = td.dir / "ref.basalt"; fs::create_directories(hf);
    const std::string tools = from_path(to_path(BASALT_SOURCE_DIR) / "tools" / "convert");
    const std::string mk = "import sys, pathlib; sys.path.insert(0, r'" + tools + "'); import test_checkpoint_inkling2 as T; T.Fixture(pathlib.Path(r'" + from_path(hf) + "'))";
    check(basalt::platform::spawn_and_wait({py, "-c", mk}) == 0 &&
          basalt::platform::spawn_and_wait({py, tools + "/convert.py", "--checkpoint", from_path(hf), "--trunk", "bf16", "--out", from_path(pack)}) == 0, "parity: Fixture + convert.py --trunk bf16");
    ModelFile mf, ref; std::string err;
    check(mf.open(from_path(hf), err, true) && ref.open(from_path(pack), err) && ref.load_meta(err), "parity: open HF dir & ref .basalt");
    std::vector<uint8_t> hf_lay, ref_lay;
    check(mf.read("experts.layout", hf_lay, err) && ref.read("experts.layout", ref_lay, err), "parity: read experts.layout");
    std::vector<std::vector<RepackExpertSpec>> specs;
    const SafetensorsDir& st = *mf.safetensors();
    check(ik::build_st_expert_specs(st, L, NE, H, FF, specs, err), "parity: build_st_expert_specs");
    const auto* exp_sec = ref.find("experts");
    uint64_t off = 0; bool exp_eq = exp_sec != nullptr;
    for (int l = 0; l < L && exp_eq; ++l) for (int e = 0; e < NE && exp_eq; ++e) {
        const auto& sp = specs[(size_t) l][(size_t) e];
        std::vector<uint8_t> raw((size_t) sp.raw_bytes), got((size_t) sp.blob_bytes), want((size_t) sp.blob_bytes);
        for (uint8_t si = 0; si < sp.n_slices; ++si) {
            const auto& sl = sp.slices[si];
            if (!read_range_at(FileRange(st.shard_paths()[(size_t) sl.shard_idx], sl.file_offset, sl.bytes), 0, raw.data() + sl.raw_offset, sl.bytes, err)) exp_eq = false;
        }
        if (!repack_expert_blob(sp.repack, raw.data(), raw.size(), got.data(), err) ||
            !read_range_at(FileRange(exp_sec->path, exp_sec->offset + off, want.size()), 0, want.data(), want.size(), err) || got != want) exp_eq = false;
        off += sp.blob_bytes;
    }
    check(exp_eq, "parity: all NVFP4 & MXFP8 expert blobs byte-exact vs convert.py .basalt");
    const auto* gg_sec = ref.find("gguf"); const Json* rt = ref.meta().get("tensors");
    const std::vector<bool> swa = {true, false, true};
    bool f32_eq = gg_sec && rt;
    for (const std::string& nm : {"blk.0.attn_norm.weight", "blk.0.attn_k_conv.weight", "blk.1.attn_k_conv.weight",
                                  "blk.1.loop_msg_query.weight", "blk.1.ffn_gate_inp.weight"}) {
        const Json* ti = rt->get(nm); std::vector<uint8_t> want((size_t) ti->get("bytes")->u64()), got(want.size());
        if (!read_range_at(FileRange(gg_sec->path, gg_sec->offset + ti->get("offset")->u64(), want.size()), 0, want.data(), want.size(), err) ||
            !ik::read_st_f32_tensor(st, swa, 1, 2, H, CONV, nm, want.size() / 4, reinterpret_cast<float*>(got.data()), err) || got != want) f32_eq = false;
    }
    check(f32_eq, "parity: small/conv/flip/stack F32 tensors byte-exact vs convert.py .basalt");
}

void test_negatives() {
    auto try_open = [](const char* tag, const Opts& opt, std::string& err) {
        TempDir td(tag); build_fixture(td.dir, opt); SafetensorsDir st; return st.open(from_path(td.dir), err);
    };
    std::string err;
    check(!try_open("noqcfg", {.omit_qcfg = true}, err) && err.find("hf_quant_config.json") != std::string::npos, "neg: reject missing hf_quant_config.json");
    check(!try_open("mxcomp", {.mx_comp = true}, err), "neg: reject MXFP8 layer with NVFP4 companions");
}
}  // namespace

int main() {
    ik::register_safetensors_provider();
    test_inline_fixture(false, false, "u8_loop"); test_inline_fixture(true, true, "e8m0_text");
    test_convert_py_parity(); test_negatives();
    std::printf("%s\n", g_fail ? "FAILED" : "safetensors_inkling2_test: ok");
    return g_fail ? 1 : 0;
}
