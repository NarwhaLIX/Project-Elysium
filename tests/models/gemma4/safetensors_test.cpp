// tests/models/gemma4/safetensors_test.cpp - strictly pure-host Option-C parity & negative tests for gemma4 direct HF.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "models/gemma4/safetensors_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
namespace g4 = basalt::models::gemma4;
namespace nvfp4p = basalt::kernels::nvfp4p;
using namespace basalt::core;
fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }
int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_g4_st_") + tag + "_" +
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
std::vector<uint8_t> f32_b(float v) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &v, 4); return b; }

struct G4Opts { bool moe = false, unified = false, mlp_nv4 = false, tied = true, raw_bf16 = false, bf16_exp = false, extra_head = false; };
bool build_g4_fixture(const fs::path& dir, const G4Opts& opt) {
    std::mt19937 rng(31);
    auto u8v = [&](size_t n, int lo, int hi) { std::vector<uint8_t> b(n); std::uniform_int_distribution<int> d(lo, hi); for (uint8_t& x : b) x = (uint8_t) d(rng); return b; };
    auto e4v = [&](size_t n) { auto b = u8v(n, 0, 255); for (uint8_t& x : b) if ((x & 0x7Fu) == 0x7Fu) x &= 0xFEu; return b; };
    auto bfv = [&](size_t n) {
        std::vector<uint8_t> b(n * 2); std::uniform_real_distribution<float> d(-1.5f, 1.5f);
        for (size_t i = 0; i < n; ++i) { const uint16_t h = f32_to_bf16_rn(d(rng)); std::memcpy(b.data() + i * 2, &h, 2); }
        return b;
    };
    const int H = opt.mlp_nv4 ? 256 : 128, FF = opt.mlp_nv4 ? 256 : 192, V = 32, L = opt.moe ? 4 : 2, NE = 2, FFE = 64;
    const std::string P = opt.unified ? "model.language_model." : "model.";
    std::vector<SynTensor> ts;
    auto push_fp8 = [&](const std::string& b, uint64_t r, uint64_t c, float sc) {
        if (opt.raw_bf16) { ts.push_back({b + ".weight", "BF16", {r, c}, bfv((size_t) (r * c))}); return; }
        ts.push_back({b + ".weight", "F8_E4M3", {r, c}, e4v((size_t) (r * c))});
        ts.push_back({b + ".weight_scale", "F32", {1}, f32_b(sc)});
    };
    auto push_nv4 = [&](const std::string& b, uint64_t r, uint64_t c, float gs, bool global_inv) {
        ts.push_back({b + ".weight", "U8", {r, c / 2}, u8v((size_t) (r * c / 2), 0, 255)});
        ts.push_back({b + ".weight_scale", "F8_E4M3", {r, c / 16}, u8v((size_t) (r * c / 16), 0x08, 0x76)});
        ts.push_back({b + (global_inv ? ".weight_global_scale" : ".weight_scale_2"), "F32", {}, f32_b(gs)});
    };
    ts.push_back({P + "embed_tokens.weight", "BF16", {(uint64_t) V, (uint64_t) H}, bfv((size_t) V * H)});
    ts.push_back({P + "norm.weight", "BF16", {(uint64_t) H}, bfv((size_t) H)});
    if (!opt.tied || opt.extra_head) push_fp8("lm_head", V, H, 0.01f);
    for (int l = 0; l < L; ++l) {
        const std::string lp = P + "layers." + std::to_string(l) + ".";
        const bool full = (l == 1);
        const uint64_t hd = full ? 64 : 32, nkv = full ? 1 : 2, qd = 2 * hd, kd = nkv * hd;
        push_fp8(lp + "self_attn.q_proj", qd, H, 0.02f); push_fp8(lp + "self_attn.k_proj", kd, H, 0.02f);
        if (!full) push_fp8(lp + "self_attn.v_proj", kd, H, 0.02f);
        push_fp8(lp + "self_attn.o_proj", H, qd, 0.02f);
        if (opt.mlp_nv4 && !opt.raw_bf16) {
            push_nv4(lp + "mlp.gate_proj", FF, H, 4.0f, true); push_nv4(lp + "mlp.up_proj", FF, H, 4.0f, true);
            push_nv4(lp + "mlp.down_proj", H, FF, 0.25f, false);
        } else {
            push_fp8(lp + "mlp.gate_proj", FF, H, 0.03f); push_fp8(lp + "mlp.up_proj", FF, H, 0.03f); push_fp8(lp + "mlp.down_proj", H, FF, 0.03f);
        }
        for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
            ts.push_back({lp + n + ".weight", "BF16", {(uint64_t) H}, bfv((size_t) H)});
        ts.push_back({lp + "self_attn.q_norm.weight", "BF16", {hd}, bfv((size_t) hd)});
        ts.push_back({lp + "self_attn.k_norm.weight", "BF16", {hd}, bfv((size_t) hd)});
        ts.push_back({lp + "layer_scalar", "BF16", {1}, bfv(1)});
        if (opt.moe) {
            for (const char* n : {"post_feedforward_layernorm_1", "post_feedforward_layernorm_2", "pre_feedforward_layernorm_2"})
                ts.push_back({lp + n + ".weight", "BF16", {(uint64_t) H}, bfv((size_t) H)});
            ts.push_back({lp + "router.proj.weight", "BF16", {(uint64_t) NE, (uint64_t) H}, bfv((size_t) NE * H)});
            ts.push_back({lp + "router.scale", "BF16", {(uint64_t) H}, bfv((size_t) H)});
            const float pes[2] = {l == 3 ? 2.0f : 1.375f, l == 3 ? 0.5f : 0.75f};
            std::vector<uint8_t> pb(8); std::memcpy(pb.data(), pes, 8);
            ts.push_back({lp + "router.per_expert_scale", "F32", {2}, std::move(pb)});
            const std::string ep = lp + "experts.";
            if (opt.bf16_exp) {
                ts.push_back({ep + "gate_up_proj", "BF16", {(uint64_t) NE, (uint64_t) (2 * FFE), (uint64_t) H}, bfv((size_t) NE * 2 * FFE * H)});
                ts.push_back({ep + "down_proj", "BF16", {(uint64_t) NE, (uint64_t) H, (uint64_t) FFE}, bfv((size_t) NE * H * FFE)});
            } else if (l == 0) {
                ts.push_back({ep + "gate_up_proj", "U8", {(uint64_t) NE, (uint64_t) (2 * FFE), (uint64_t) (H / 2)}, u8v((size_t) NE * 2 * FFE * (H / 2), 0, 255)});
                ts.push_back({ep + "gate_up_proj_scale", "F8_E4M3", {(uint64_t) NE, (uint64_t) (2 * FFE), (uint64_t) (H / 16)}, u8v((size_t) NE * 2 * FFE * (H / 16), 0x08, 0x76)});
                ts.push_back({ep + "gate_up_proj_scale_2", "F32", {1}, f32_b(0.05f)});
                ts.push_back({ep + "down_proj", "U8", {(uint64_t) NE, (uint64_t) H, (uint64_t) (FFE / 2)}, u8v((size_t) NE * H * (FFE / 2), 0, 255)});
                ts.push_back({ep + "down_proj_scale", "F8_E4M3", {(uint64_t) NE, (uint64_t) H, (uint64_t) (FFE / 16)}, u8v((size_t) NE * H * (FFE / 16), 0x08, 0x76)});
                ts.push_back({ep + "down_proj_scale_2", "F32", {1}, f32_b(0.04f)});
            } else if (l == 1) {
                for (int e = 0; e < NE; ++e) {
                    const std::string eb = ep + std::to_string(e) + ".";
                    push_nv4(eb + "gate_proj", FFE, H, 20.0f, true); push_nv4(eb + "up_proj", FFE, H, 25.0f, true);
                    push_nv4(eb + "down_proj", H, FFE, 0.08f, false);
                }
            } else if (l == 2) {
                ts.push_back({ep + "gate_up_proj", "F8_E4M3", {(uint64_t) NE, (uint64_t) (2 * FFE), (uint64_t) H}, e4v((size_t) NE * 2 * FFE * H)});
                ts.push_back({ep + "gate_up_proj_scale", "U8", {(uint64_t) NE, (uint64_t) (2 * FFE), (uint64_t) (H / 32)}, u8v((size_t) NE * 2 * FFE * (H / 32), 115, 135)});
                ts.push_back({ep + "down_proj", "F8_E4M3", {(uint64_t) NE, (uint64_t) H, (uint64_t) FFE}, e4v((size_t) NE * H * FFE)});
                ts.push_back({ep + "down_proj_scale", "U8", {(uint64_t) NE, (uint64_t) H, (uint64_t) (FFE / 32)}, u8v((size_t) NE * H * (FFE / 32), 115, 135)});
            } else {
                for (int e = 0; e < NE; ++e) {
                    const std::string eb = ep + std::to_string(e) + ".";
                    for (const char* r : {"gate_proj", "up_proj"}) {
                        ts.push_back({eb + r + ".weight", "F8_E4M3", {(uint64_t) FFE, (uint64_t) H}, e4v((size_t) FFE * H)});
                        ts.push_back({eb + r + ".weight_scale", "F8_E8M0", {(uint64_t) FFE, (uint64_t) (H / 32)}, u8v((size_t) FFE * (H / 32), 115, 135)});
                    }
                    ts.push_back({eb + "down_proj.weight", "F8_E4M3", {(uint64_t) H, (uint64_t) FFE}, e4v((size_t) H * FFE)});
                    ts.push_back({eb + "down_proj.weight_scale", "F8_E8M0", {(uint64_t) H, (uint64_t) (FFE / 32)}, u8v((size_t) H * (FFE / 32), 115, 135)});
                }
            }
        }
    }
    const std::string lt = opt.moe ? "[\"sliding_attention\",\"full_attention\",\"sliding_attention\",\"sliding_attention\"]"
                                   : "[\"sliding_attention\",\"full_attention\"]";
    const std::string plc = opt.unified ? ",\"per_layer_config\":{\"1\":{\"head_dim\":64,\"num_key_value_heads\":1}}"
                                        : ",\"global_head_dim\":64,\"num_global_key_value_heads\":1";
    const std::string moe_s = opt.moe ? ",\"enable_moe_block\":true,\"num_experts\":2,\"top_k_experts\":1,\"moe_intermediate_size\":64" : ",\"enable_moe_block\":false";
    const std::string tc = "{\"model_type\":\"" + std::string(opt.unified ? "gemma4_unified_text" : "gemma4_text") + "\",\"num_hidden_layers\":" +
        std::to_string(L) + ",\"hidden_size\":" + std::to_string(H) + ",\"intermediate_size\":" + std::to_string(FF) + ",\"vocab_size\":32,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":32,\"attention_k_eq_v\":true,\"sliding_window\":512,"
        "\"max_position_embeddings\":4096,\"rms_norm_eps\":1e-6,\"final_logit_softcapping\":30.0,\"tie_word_embeddings\":" +
        (opt.tied ? "true" : "false") + ",\"layer_types\":" + lt + plc + moe_s +
        ",\"rope_parameters\":{\"sliding_attention\":{\"rope_type\":\"default\",\"rope_theta\":10000.0},\"full_attention\":{\"rope_type\":\"proportional\",\"rope_theta\":1000000.0,\"partial_rotary_factor\":0.25}}}";
    const std::string cfg = opt.unified ? ("{\"model_type\":\"gemma4_unified\",\"image_token_id\":22,\"text_config\":" + tc + "}")
                                        : ("{\"model_type\":\"gemma4\",\"image_token_id\":22,\"text_config\":" + tc + "}");
    // SentencePiece BPE tokenizer with ▁ (U+2581), UTF-8, <0x0A>, special <eos>/<turn|>, and non-special <|"|>/<|image|>/<|video|>/<|tool_call>
    const std::string sp_u = "\xE2\x96\x81";
    const std::string tj = "{\"normalizer\":{\"type\":\"Replace\",\"pattern\":{\"String\":\" \"},\"content\":\"" + sp_u + "\"},"
        "\"model\":{\"type\":\"BPE\",\"byte_fallback\":true,\"vocab\":{\"a\":0,\"b\":1,\"h\":2,\"i\":3,\"" + sp_u + "h\":4,\"" + sp_u + "hi\":5,"
        "\"<0x00>\":6,\"<0x0A>\":7,\"<0xFF>\":8,\"\\u00e9\":9},\"merges\":[[\"" + sp_u + "h\",\"i\"]]},"
        "\"added_tokens\":[{\"id\":16,\"content\":\"<eos>\",\"special\":true},{\"id\":17,\"content\":\"<turn|>\",\"special\":true},"
        "{\"id\":18,\"content\":\"<|\\\"|>\",\"special\":false},{\"id\":19,\"content\":\"<|tool_call>\",\"special\":false},"
        "{\"id\":22,\"content\":\"<|image|>\",\"special\":false},{\"id\":23,\"content\":\"<|video|>\",\"special\":false}]}";
    return write_text(dir / "config.json", cfg) && write_text(dir / "tokenizer.json", tj) &&
           write_text(dir / "tokenizer_config.json", "{\"eos_token\":\"<eos>\"}") &&
           write_shard(dir / "model-00001-of-00001.safetensors", ts);
}

void test_dense_unified() {
    TempDir td("dense"); const fs::path hf = td.dir / "hf"; fs::create_directories(hf);
    check(build_g4_fixture(hf, {.moe = false, .unified = true, .mlp_nv4 = true, .tied = false}), "dense: build gemma4_unified NVFP4 MLP fixture");
    ModelFile mf; std::string err;
    check(mf.open(from_path(hf), err, true) && mf.source_kind() == ModelSourceKind::Safetensors && mf.register_gguf_view(err), "dense: open + register_gguf_view");
    const Json* kv = mf.meta().get("gguf_kv");
    check(kv && kv->get("gemma4.attention.key_length_full")->u64() == 64 && kv->get("gemma4.attention.head_count_kv_full")->u64() == 1 &&
          mf.find("experts.layout") == nullptr, "dense: per_layer_config resolved & no experts.layout");
    const SafetensorsDir& st = *mf.safetensors();
    std::vector<uint8_t> tiled((size_t) (nvfp4p::bytes(256, 256) - nvfp4p::scale_offset(256, 256))); float s2 = 0.0f;
    check(g4::tile_st_nvfp4_scales(st, "model.language_model.layers.0.mlp.gate_proj", 256, 256, tiled.data(), s2, err) && s2 == 0.25f, "dense: tile_st_nvfp4_scales reciprocal global_scale");
    std::vector<float> ls(1);
    check(g4::read_st_f32_tensor(st, "model.language_model.layers.0.layer_scalar", 1, ls.data(), err) && std::isfinite(ls[0]), "dense: BF16->F32 layer_scalar");
}

void test_moe_option_c_and_sentencepiece() {
    TempDir td("moe"); const fs::path hf = td.dir / "hf"; fs::create_directories(hf);
    check(build_g4_fixture(hf, {.moe = true, .unified = false, .mlp_nv4 = false, .tied = true}), "moe: build 4-layer mixed NVFP4/MXFP8 Option-C fixture");
    ModelFile mf; std::string err;
    check(mf.open(from_path(hf), err, true) && mf.register_gguf_view(err) && mf.find("experts.layout") != nullptr, "moe: open + held experts.layout");
    const SafetensorsDir& st = *mf.safetensors();
    // 1. FP8 padding (192 -> 256)
    std::vector<uint8_t> pad_r(256 * 128, 0xFF), pad_c(128 * 256, 0xFF), raw_g, raw_d;
    check(g4::read_st_fp8_padded(st, "model.layers.0.mlp.gate_proj.weight", 192, 128, 256, 128, pad_r.data(), err) &&
          g4::read_st_fp8_padded(st, "model.layers.0.mlp.down_proj.weight", 128, 192, 128, 256, pad_c.data(), err) &&
          st.read_raw_bytes("model.layers.0.mlp.gate_proj.weight", raw_g, err) &&
          st.read_raw_bytes("model.layers.0.mlp.down_proj.weight", raw_d, err), "moe: read_st_fp8_padded");
    bool pad_ok = std::memcmp(pad_r.data(), raw_g.data(), raw_g.size()) == 0;
    for (size_t i = raw_g.size(); i < pad_r.size(); ++i) if (pad_r[i] != 0) pad_ok = false;
    for (int r = 0; r < 128 && pad_ok; ++r) {
        if (std::memcmp(pad_c.data() + r * 256, raw_d.data() + r * 192, 192) != 0) pad_ok = false;
        for (int c = 192; c < 256; ++c) if (pad_c[(size_t) r * 256 + c] != 0) pad_ok = false;
    }
    check(pad_ok, "moe: FP8 pad128 zero-padding exact on rows & cols");
    // 2. Exact FP64 router scaling
    std::vector<float> rtr(2 * 128), rp(2 * 128), rs(128);
    check(g4::read_st_router_f32(st, 0, 2, 128, rtr.data(), err) &&
          g4::read_st_f32_tensor(st, "model.layers.0.router.proj.weight", 256, rp.data(), err) &&
          g4::read_st_f32_tensor(st, "model.layers.0.router.scale", 128, rs.data(), err), "moe: read_st_router_f32");
    bool rtr_ok = true; const double inv_sq = 1.0 / std::sqrt(128.0);
    for (int e = 0; e < 2; ++e) for (int c = 0; c < 128; ++c)
        if (rtr[(size_t) e * 128 + c] != (float) ((double) rp[(size_t) e * 128 + c] * (double) rs[(size_t) c] * inv_sq)) rtr_ok = false;
    check(rtr_ok, "moe: FP64 router proj*scale/sqrt(H) -> F32 bit-exact");
    // 3. Tied BF16 -> FP8 head (bit-exact vs FP64 ref + 1-thread == 8-thread deterministic + NaN reject)
    std::vector<uint8_t> emb_raw; check(st.read_raw_bytes("model.embed_tokens.weight", emb_raw, err), "moe: read embed_tokens");
    const auto* emb16 = reinterpret_cast<const uint16_t*>(emb_raw.data());
    std::vector<uint8_t> c1(32 * 128), c8(32 * 128); std::vector<float> s1(32), s8(32);
    check(g4::quantize_tied_bf16_to_fp8_head(emb16, 32, 128, c1.data(), s1.data(), err, 1) &&
          g4::quantize_tied_bf16_to_fp8_head(emb16, 32, 128, c8.data(), s8.data(), err, 8) && c1 == c8 && s1 == s8,
          "moe: tied BF16->FP8 head 1-thread == 8-thread deterministic");
    bool hd_ok = true;
    for (int r = 0; r < 32 && hd_ok; ++r) {
        double am = 0.0; for (int c = 0; c < 128; ++c) am = std::max(am, std::fabs((double) bf16_bits_to_f32(emb16[(size_t) r * 128 + c])));
        const double sc = am > 0.0 ? am / 448.0 : 1.0;
        if (s1[(size_t) r] != (float) sc) hd_ok = false;
        for (int c = 0; c < 128; ++c) if (c1[(size_t) r * 128 + c] != f64_to_f8_e4m3_rn((double) bf16_bits_to_f32(emb16[(size_t) r * 128 + c]) / sc)) hd_ok = false;
    }
    check(hd_ok, "moe: tied BF16->FP8 head FP64 bit-exact");
    uint16_t bad_bf[4] = {0x3F80u, 0x7FC0u, 0, 0}; uint8_t bc[4]{}; float bs[1]{};
    check(!g4::quantize_tied_bf16_to_fp8_head(bad_bf, 1, 4, bc, bs, err, 1), "moe: tied head rejects NaN BF16");
    // 4. All 4 expert variants (Nv4_3D, Nv4_2D, Mx8_3D, Mx8_2D)
    std::vector<std::vector<RepackExpertSpec>> specs;
    check(g4::build_st_expert_specs(st, 4, 2, 128, 64, specs, err) &&
          specs[0][0].repack.mode == RepackMode::Nvfp4Type40 && specs[0][0].repack.fused_gu && specs[0][0].repack.ws2[2] == (float) (0.04 * 1.375) &&
          specs[1][0].repack.mode == RepackMode::Nvfp4Type40 && !specs[1][0].repack.fused_gu && specs[1][0].repack.ws2[0] == (float) (1.0 / 20.0) &&
          specs[2][0].repack.mode == RepackMode::Mxfp8Type46 && specs[2][0].repack.fused_gu && specs[2][0].repack.per_expert_scale == 1.375f &&
          specs[3][0].repack.mode == RepackMode::Mxfp8Type46 && !specs[3][0].repack.fused_gu && specs[3][0].repack.per_expert_scale == 2.0f,
          "moe: build_st_expert_specs all 4 variants & per_expert_scale");
    bool rep_ok = true;
    for (int l = 0; l < 4 && rep_ok; ++l) for (int e = 0; e < 2 && rep_ok; ++e) {
        const auto& sp = specs[(size_t) l][(size_t) e]; std::vector<uint8_t> raw((size_t) sp.raw_bytes), out((size_t) sp.blob_bytes);
        for (uint8_t si = 0; si < sp.n_slices; ++si) {
            const auto& sl = sp.slices[si];
            if (!read_range_at(FileRange(st.shard_paths()[(size_t) sl.shard_idx], sl.file_offset, sl.bytes), 0, raw.data() + sl.raw_offset, sl.bytes, err)) rep_ok = false;
        }
        if (!repack_expert_blob(sp.repack, raw.data(), raw.size(), out.data(), err)) rep_ok = false;
    }
    check(rep_ok, "moe: repack_expert_blob succeeds on all 4 expert variants");
    std::vector<uint8_t> vj, mj, tj, cj; Json jv, jt;
    check(mf.read("tokenizer/vocab.json", vj, err) && mf.read("tokenizer/merges.txt", mj, err) &&
          mf.read("tokenizer/token_type.json", tj, err) && mf.read("tokenizer/tokenizer.json", cj, err) &&
          std::string_view((const char*) cj.data(), cj.size()) == "{\"pre\": \"gemma4\"}" &&
          parse_json((const char*) vj.data(), vj.size(), jv, err, true) && parse_json((const char*) tj.data(), tj.size(), jt, err, true), "tok: SentencePiece synthesis");
    const std::string g_sp = "\xC4\xA0", merges_s((const char*) mj.data(), mj.size());
    check(jv.get(g_sp + "h") && jv.get(g_sp + "h")->u64() == 4 && jv.get(g_sp + "hi")->u64() == 5 && merges_s == (g_sp + "h i") &&
          jt.items[6].u64() == 6 && jt.items[7].u64() == 6 && jt.items[8].u64() == 6 && jt.items[16].u64() == 3 && jt.items[17].u64() == 3 &&
          jt.items[18].u64() == 4 && jt.items[19].u64() == 4 && jt.items[22].u64() == 4 && jt.items[23].u64() == 4,
          "tok: U+2581->Ġ, remapped merge, <0xNN>=6, special=3, non-special <|*|> kept 4");
    basalt::program::grammar::PackVocab pv;
    check(basalt::program::grammar::vocab_from_pack({(const char*) vj.data(), vj.size()}, {(const char*) tj.data(), tj.size()}, 32, {16, 17}, pv, err),
          "tok: grammar::vocab_from_pack accepts SentencePiece vocab");
}
void test_batched_2d_ws2_multishard() {
    auto b16 = [](uint16_t u) { std::vector<uint8_t> b(2); std::memcpy(b.data(), &u, 2); return b; };
    struct D { const char* n; uint64_t r, c; };
    auto run = [&](bool bad_zero, bool bad_nan, std::string& err) {
        TempDir td(bad_zero ? "ws2_zero" : bad_nan ? "ws2_nan" : "ws2_ok");
        const std::string p = "model.", lp = p + "layers.0.", ep = lp + "experts.";
        const float pes[2] = {1.5f, 0.5f}; std::vector<uint8_t> pb(8); std::memcpy(pb.data(), pes, 8);
        std::vector<SynTensor> s0 = {{p + "embed_tokens.weight", "BF16", {32, 128}, std::vector<uint8_t>(32 * 128 * 2, 0)}, {lp + "router.per_expert_scale", "F32", {2}, pb}}, s1;
        for (const D& d : std::initializer_list<D>{{"self_attn.q_proj", 64, 128}, {"self_attn.k_proj", 64, 128}, {"self_attn.v_proj", 64, 128}, {"self_attn.o_proj", 128, 64}, {"mlp.gate_proj", 192, 128}, {"mlp.up_proj", 192, 128}, {"mlp.down_proj", 128, 192}}) {
            s0.push_back({lp + d.n + ".weight", "F8_E4M3", {d.r, d.c}, std::vector<uint8_t>((size_t) (d.r * d.c), 0)});
            s0.push_back({lp + d.n + ".weight_scale", "F32", {1}, f32_b(0.1f)});
        }
        for (int e = 0; e < 2; ++e) for (const D& d : std::initializer_list<D>{{"gate_proj", 64, 128}, {"up_proj", 64, 128}, {"down_proj", 128, 64}}) {
            auto& dst = e == 0 ? s1 : s0; const std::string b = ep + std::to_string(e) + "." + d.n;
            dst.push_back({b + ".weight", "U8", {d.r, d.c / 2}, std::vector<uint8_t>((size_t) (d.r * d.c / 2), 0)});
            dst.push_back({b + ".weight_scale", "F8_E4M3", {d.r, d.c / 16}, std::vector<uint8_t>((size_t) (d.r * d.c / 16), 0x38)});
        }
        s1.push_back({ep + "0.gate_proj.weight_scale_2", "F32", {}, f32_b(bad_zero ? 0.0f : 0.25f)}); s1.push_back({ep + "0.up_proj.weight_scale_2", "BF16", {1}, b16(f32_to_bf16_rn(0.5f))}); s1.push_back({ep + "0.down_proj.weight_global_scale", "F16", {1}, b16(bad_nan ? 0x7E00u : 0x4400u)});
        s0.push_back({ep + "1.gate_proj.weight_global_scale", "F16", {}, b16(0x3800u)}); s0.push_back({ep + "1.up_proj.weight_scale_2", "F16", {1}, b16(0x0001u)}); s0.push_back({ep + "1.down_proj.weight_scale_2", "BF16", {}, b16(f32_to_bf16_rn(4.0f))});
        const std::string cfg = R"({"model_type":"gemma4","text_config":{"model_type":"gemma4_text","num_hidden_layers":1,"hidden_size":128,"intermediate_size":192,"vocab_size":32,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32,"global_head_dim":64,"num_global_key_value_heads":1,"attention_k_eq_v":true,"sliding_window":512,"max_position_embeddings":4096,"rms_norm_eps":1e-6,"final_logit_softcapping":30.0,"tie_word_embeddings":true,"enable_moe_block":true,"num_experts":2,"top_k_experts":1,"moe_intermediate_size":64,"layer_types":["sliding_attention"],"rope_parameters":{"sliding_attention":{"rope_type":"default","rope_theta":10000.0},"full_attention":{"rope_type":"proportional","rope_theta":1000000.0,"partial_rotary_factor":0.25}}}})";
        std::string idx = "{\"weight_map\":{"; bool first = true;
        for (const auto& t : s0) { idx += (first ? "" : ",") + std::string("\"") + t.name + "\":\"s0.safetensors\""; first = false; }
        for (const auto& t : s1) { idx += (first ? "" : ",") + std::string("\"") + t.name + "\":\"s1.safetensors\""; first = false; }
        SafetensorsDir st; std::vector<std::vector<RepackExpertSpec>> sp;
        if (!write_text(td.dir / "config.json", cfg) || !write_text(td.dir / "model.safetensors.index.json", idx + "}}") || !write_shard(td.dir / "s0.safetensors", s0) || !write_shard(td.dir / "s1.safetensors", s1) || !st.open(from_path(td.dir), err) || !g4::build_st_expert_specs(st, 1, 2, 128, 64, sp, err)) return false;
        return sp[0][0].repack.ws2[0] == 0.25f && sp[0][0].repack.ws2[1] == 0.5f && sp[0][0].repack.ws2[2] == 0.25f * 1.5f && sp[0][1].repack.ws2[0] == 2.0f && sp[0][1].repack.ws2[1] == std::ldexp(1.0f, -24) && sp[0][1].repack.ws2[2] == 4.0f * 0.5f;
    };
    std::string err;
    check(run(false, false, err), "SD2-04: multi-shard batched 2D ws2 (F32/BF16/F16 + subnormal + global_scale + pes)");
    check(!run(true, false, err) && !run(false, true, err), "SD2-04: rejects zero & NaN F16 2D ws2 scales");
}
void test_negatives() {
    auto try_open = [](const char* tag, const G4Opts& opt, std::string& err) {
        TempDir td(tag); build_g4_fixture(td.dir, opt); SafetensorsDir st; return st.open(from_path(td.dir), err);
    };
    std::string err;
    check(!try_open("raw_dense", {.moe = false, .raw_bf16 = true}, err) && err.find("convert.py") != std::string::npos, "neg: reject raw BF16 dense dir");
    check(!try_open("raw_moe", {.moe = true, .bf16_exp = true}, err) && err.find("convert.py") != std::string::npos, "neg: reject raw BF16 MoE experts");
    check(!try_open("tied_head", {.moe = false, .tied = true, .extra_head = true}, err), "neg: reject tied dir with extra lm_head");
}
}  // namespace
int main() {
    g4::register_safetensors_provider(); test_dense_unified(); test_moe_option_c_and_sentencepiece(); test_batched_2d_ws2_multishard(); test_negatives();
    std::printf("%s\n", g_fail ? "FAILED" : "safetensors_gemma4_test: ok"); return g_fail ? 1 : 0;
}
