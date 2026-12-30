// tests/core/safetensors_type45_test.cpp - pure-host tests for qwen35 Direct-HF Type-45 (NVFP4_PLANES)
// layout/tiling, pre-permute bounds/UE4M3 fail-closed checks, direct_shard_slice(), and ShardFdCache.
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"
#include "models/qwen35/safetensors_layout.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace basalt::core;
namespace nvfp4p = basalt::kernels::nvfp4p;

fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }

struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; std::vector<uint8_t> data; };
struct TempDir {
    fs::path dir;
    explicit TempDir(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = to_path(basalt::platform::temp_dir()) / ("basalt_t45_" + tag + "_" + std::to_string((unsigned long long) ns));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc); f.write(s.data(), (std::streamsize) s.size()); return (bool) f;
}
bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
    std::string hdr = "{"; uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) { if (j) hdr += ","; hdr += std::to_string(ts[i].shape[j]); }
        const uint64_t end = off + (uint64_t) ts[i].data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    const uint64_t hlen = (uint64_t) hdr.size();
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8); f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& t : ts) if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}
std::vector<uint8_t> f32_raw(float v) { std::vector<uint8_t> b(4); std::memcpy(b.data(), &v, 4); return b; }
std::vector<uint8_t> gen_codes(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) ((i * 131u + seed * 17u + 7u) & 0xFFu);
    return v;
}
std::vector<uint8_t> gen_ue4m3(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) ((i * 29u + seed * 13u + 1u) % 0x7Fu);
    return v;
}
void add_nvfp4(std::vector<SynTensor>& dst, const std::string& base, uint64_t r, uint64_t c,
               std::vector<uint8_t> codes, std::vector<uint8_t> scales, float s2, bool global_scale = false) {
    dst.push_back({base + ".weight", "U8", {r, c / 2}, std::move(codes)});
    dst.push_back({base + ".weight_scale", "F8_E4M3", {r, c / 16}, std::move(scales)});
    dst.push_back({base + (global_scale ? ".weight_global_scale" : ".weight_scale_2"), "F32", {1}, f32_raw(s2)});
}
std::vector<uint8_t> make_expected_type45(const std::vector<uint8_t>& codes_in, const std::vector<uint8_t>& scales_in,
                                          int64_t rows, int64_t cols, StTransform tr, int k_heads, int v_heads, int hd) {
    std::vector<uint8_t> c = codes_in, s = scales_in;
    auto perm = [&](std::vector<uint8_t>& buf, size_t rb, size_t hcb) {
        if (tr == StTransform::Identity) return;
        std::vector<uint8_t> tmp(buf.size());
        if (tr == StTransform::GdnVRows) permute_gdn_rows(buf.data(), tmp.data(), rows, rb, 2ll * k_heads * hd, v_heads, k_heads, hd);
        else if (tr == StTransform::GdnZRows) permute_gdn_rows(buf.data(), tmp.data(), rows, rb, 0, v_heads, k_heads, hd);
        else if (tr == StTransform::GdnVCols) permute_gdn_cols(buf.data(), tmp.data(), rows, rb, hcb, v_heads, k_heads);
        buf.swap(tmp);
    };
    perm(c, (size_t) cols / 2, (size_t) hd / 2); perm(s, (size_t) cols / 16, (size_t) hd / 16);
    std::vector<uint8_t> out(c.size() + s.size(), 0);
    std::memcpy(out.data(), c.data(), c.size());
    const int64_t groups = cols / 16;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < groups; ++g)
            out[c.size() + (size_t) nvfp4p::scale_index(r, g, cols)] = s[(size_t) r * (size_t) groups + (size_t) g];
    return out;
}

void test_layout_and_tiling_parity() {
    TempDir td("parity");
    // Layer 0 = linear_attention (k=2, v=4, hd=64 -> C=512, VD=256), Layer 1 = full_attention.
    const std::string cfg =
        "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":2,\"hidden_size\":256,\"vocab_size\":128,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":64,\"num_experts\":4,\"num_experts_per_tok\":2,"
        "\"moe_intermediate_size\":128,\"shared_expert_intermediate_size\":256,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"linear_key_head_dim\":64,\"linear_conv_kernel_dim\":4,"
        "\"layer_types\":[\"linear_attention\",\"full_attention\"]}";
    check(write_text(td.dir / "config.json", cfg), "t45: write parity config.json");

    const auto c_qkv = gen_codes(512 * 128, 1), s_qkv = gen_ue4m3(512 * 16, 1);
    const auto c_z = gen_codes(256 * 128, 2), s_z = gen_ue4m3(256 * 16, 2);
    const auto c_out = gen_codes(256 * 128, 3), s_out = gen_ue4m3(256 * 16, 3);
    const auto c_id = gen_codes(128 * 128, 4), s_id = gen_ue4m3(128 * 16, 4);
    const auto c_r64 = gen_codes(64 * 128, 5), s_r64 = gen_ue4m3(64 * 16, 5);
    const auto c_c128 = gen_codes(128 * 64, 6), s_c128 = gen_ue4m3(128 * 8, 6);
    std::vector<SynTensor> s0 = {
        {"model.embed_tokens.weight", "BF16", {128, 256}, gen_codes(128 * 256 * 2, 10)},
        {"lm_head.weight", "BF16", {128, 256}, gen_codes(128 * 256 * 2, 11)},
        {"model.layers.0.input_layernorm.weight", "BF16", {256}, gen_codes(256 * 2, 12)},
        {"model.layers.0.linear_attn.norm.weight", "F32", {64}, gen_codes(64 * 4, 13)},
        {"model.layers.0.linear_attn.in_proj_a.weight", "BF16", {4, 256}, gen_codes(4 * 256 * 2, 14)},
        {"model.layers.0.mlp.gate.weight", "BF16", {4, 256}, gen_codes(4 * 256 * 2, 15)},
        {"model.layers.0.linear_attn.dt_bias", "BF16", {4}, gen_codes(4 * 2, 16)},
    };
    add_nvfp4(s0, "model.layers.0.linear_attn.in_proj_qkv", 512, 256, c_qkv, s_qkv, 0.5f);
    add_nvfp4(s0, "model.layers.0.linear_attn.in_proj_z", 256, 256, c_z, s_z, 4.0f, true);
    add_nvfp4(s0, "model.layers.0.linear_attn.out_proj", 256, 256, c_out, s_out, 0.25f);
    std::vector<SynTensor> s1 = {
        {"model.layers.1.mlp.shared_expert.gate_proj.weight", "F8_E4M3", {128, 256}, gen_codes(128 * 256, 20)},
        {"model.layers.1.mlp.shared_expert.gate_proj.weight_scale", "F32", {1}, f32_raw(1.0f)},
        {"model.layers.1.mlp.shared_expert.up_proj.weight", "F8_E4M3", {128, 256}, gen_codes(128 * 256, 21)},
        {"model.layers.1.mlp.shared_expert.up_proj.weight_scale", "F32", {128, 1}, std::vector<uint8_t>(128 * 4, 0)},
    };
    add_nvfp4(s1, "model.layers.1.self_attn.k_proj", 128, 256, c_id, s_id, 0.125f);
    add_nvfp4(s1, "model.layers.1.self_attn.v_proj", 64, 256, c_r64, s_r64, 0.5f);
    add_nvfp4(s1, "model.layers.1.self_attn.o_proj", 128, 128, c_c128, s_c128, 0.5f);
    check(write_shard(td.dir / "model-00001-of-00002.safetensors", s0) &&
          write_shard(td.dir / "model-00002-of-00002.safetensors", s1), "t45: write 2-shard fixture");

    SafetensorsDir st; std::string err;
    check(st.open(from_path(td.dir), err), "t45: open 2-shard fixture");
    const auto *mqkv = st.find_mapped("blk.0.attn_qkv.weight"), *mz = st.find_mapped("blk.0.attn_gate.weight");
    const auto *mout = st.find_mapped("blk.0.ssm_out.weight"), *mk = st.find_mapped("blk.1.attn_k.weight");
    const auto *mv = st.find_mapped("blk.1.attn_v.weight"), *mo = st.find_mapped("blk.1.attn_output.weight");
    check(mqkv && mqkv->ggml_type == 45 && mz && mz->ggml_type == 45 && mz->scale_2_reciprocal &&
          mout && mout->ggml_type == 45 && mk && mk->ggml_type == 45,
          "t45: 128x256-aligned NVFP4 dense tensors map to Type 45 (NVFP4_PLANES)");
    check(mv && mv->ggml_type == 47 && mo && mo->ggml_type == 47,
          "t45: 64x256 (rows%128!=0) and 128x128 (cols%256!=0) stay on Type 47 (NVFP4_SPLIT)");

    std::vector<uint8_t> got;
    check(st.read_mapped_tensor(*mk, got, err) && got == make_expected_type45(c_id, s_id, 128, 256, StTransform::Identity, 2, 4, 64),
          "t45: 128x256 Identity bit-exact vs nvfp4p::scale_index");
    check(st.read_mapped_tensor(*mqkv, got, err) && got == make_expected_type45(c_qkv, s_qkv, 512, 256, StTransform::GdnVRows, 2, 4, 64),
          "t45: 512x256 GdnVRows permute-before-tile bit-exact");
    check(st.read_mapped_tensor(*mz, got, err) && got == make_expected_type45(c_z, s_z, 256, 256, StTransform::GdnZRows, 2, 4, 64),
          "t45: 256x256 GdnZRows permute-before-tile bit-exact");
    check(st.read_mapped_tensor(*mout, got, err) && got == make_expected_type45(c_out, s_out, 256, 256, StTransform::GdnVCols, 2, 4, 64),
          "t45: 256x256 GdnVCols permute-before-tile bit-exact");
    check(st.read_mapped_tensor(*mv, got, err) && got.size() == c_r64.size() + s_r64.size() &&
          std::memcmp(got.data(), c_r64.data(), c_r64.size()) == 0 && std::memcmp(got.data() + c_r64.size(), s_r64.data(), s_r64.size()) == 0,
          "t45: Type-47 fallback leaves scales untiled");

    int sidx = -1; uint64_t soff = 0;
    const auto *mte = st.find_mapped("token_embd.weight"), *mhd = st.find_mapped("output.weight");
    const auto *mrt = st.find_mapped("blk.0.ffn_gate_inp.weight"), *msn = st.find_mapped("blk.0.ssm_norm.weight");
    const auto *mf8 = st.find_mapped("blk.1.ffn_gate_shexp.weight"), *mup = st.find_mapped("blk.1.ffn_up_shexp.weight");
    const auto *mnrm = st.find_mapped("blk.0.attn_norm.weight"), *ma = st.find_mapped("blk.0.ssm_alpha.weight");
    const auto *msc = st.find_mapped("blk.0.attn_gate.scale");
    MappedTensor m_dt_mismatch = *msn; m_dt_mismatch.hf_weight = "model.layers.0.linear_attn.dt_bias";
    check(mte && st.direct_shard_slice(*mte, 128 * 256 * 2, sidx, soff) && sidx == 0 && soff == st.find_raw(mte->hf_weight)->data_offset &&
          mhd && st.direct_shard_slice(*mhd, 128 * 256 * 2, sidx, soff) && sidx == 0 &&
          mrt && st.direct_shard_slice(*mrt, 4 * 256 * 2, sidx, soff) && sidx == 0 &&
          msn && st.direct_shard_slice(*msn, 64 * 4, sidx, soff) && sidx == 0 &&
          mf8 && st.direct_shard_slice(*mf8, 128 * 256, sidx, soff) && sidx == 1,
          "t45: direct_shard_slice true for unmodified BF16/F32/F8 identity tensors");
    check(!st.direct_shard_slice(*mte, 0, sidx, soff) && !st.direct_shard_slice(*mte, 128 * 256 * 2 - 2, sidx, soff) &&
          !st.direct_shard_slice(m_dt_mismatch, 8, sidx, soff) &&
          mnrm && !st.direct_shard_slice(*mnrm, 256 * 4, sidx, soff) && ma && !st.direct_shard_slice(*ma, 4 * 256 * 2, sidx, soff) &&
          mup && !st.direct_shard_slice(*mup, 128 * 256 * 2, sidx, soff) &&
          !st.direct_shard_slice(*mk, nvfp4p::bytes(128, 256), sidx, soff) && !st.direct_shard_slice(*mv, 64 * 128 + 64 * 16, sidx, soff) &&
          msc && !st.direct_shard_slice(*msc, 4, sidx, soff),
          "t45: direct_shard_slice false for NormOnePlus, GdnHeads, unpack_fp8, Type45/47, .scale, dtype/size mismatch");

    ShardFdCache cache(st.shard_paths());
    std::vector<uint8_t> a, b; bool cache_ok = true;
    for (const MappedTensor* mt : {msc, mqkv, mte, mup, mk})
        cache_ok = cache_ok && st.read_mapped_tensor(*mt, a, err) && st.read_mapped_tensor(*mt, b, err, &cache) && a == b;
    check(cache_ok && cache.open_count() == 2, "t45: ShardFdCache bit-exact across 2 shards & all 4 read sites");
    uint8_t dummy[4]{};
    check(!cache.pread(-1, dummy, 4, 0, err) && !cache.pread(2, dummy, 4, 0, err), "t45: ShardFdCache rejects out-of-range shard_idx");
    cache.close(); cache.close();
    check(cache.open_count() == 0, "t45: ShardFdCache::close() leaves 0 open FDs (idempotent)");
}

void test_fail_closed_guards() {
    TempDir td("neg");
    const std::string cfg =
        "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":1,\"hidden_size\":256,\"vocab_size\":128,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":64,\"intermediate_size\":256,"
        "\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,\"linear_key_head_dim\":64,\"linear_conv_kernel_dim\":4,"
        "\"layer_types\":[\"linear_attention\"]}";
    auto s_sign = gen_ue4m3(128 * 16, 7); s_sign[37] = 0x80u;
    auto s_nan = gen_ue4m3(128 * 16, 8); s_nan[91] = 0x7Fu;
    std::vector<SynTensor> ts;
    add_nvfp4(ts, "model.layers.0.mlp.gate_proj", 128, 256, gen_codes(128 * 128, 1), s_sign, 1.0f);
    add_nvfp4(ts, "model.layers.0.mlp.up_proj", 128, 256, gen_codes(128 * 128, 2), s_nan, 1.0f);
    add_nvfp4(ts, "model.layers.0.linear_attn.in_proj_qkv", 512, 256, gen_codes(512 * 128, 3), gen_ue4m3(512 * 8, 3), 1.0f);
    add_nvfp4(ts, "model.layers.0.linear_attn.out_proj", 256, 256, gen_codes(100, 4), gen_ue4m3(256 * 16, 4), 1.0f);
    add_nvfp4(ts, "model.layers.0.linear_attn.in_proj_z", 128, 256, gen_codes(128 * 128, 5), gen_ue4m3(128 * 16, 5), 1.0f);
    check(write_text(td.dir / "config.json", cfg) && write_shard(td.dir / "model.safetensors", ts), "t45: write neg fixture");
    SafetensorsDir st; std::string err;
    check(st.open(from_path(td.dir), err), "t45: open neg fixture");
    std::vector<uint8_t> out;
    check(!st.read_mapped_tensor(*st.find_mapped("blk.0.ffn_gate.weight"), out, err) && out.empty(), "t45: UE4M3 0x80 rejected");
    check(!st.read_mapped_tensor(*st.find_mapped("blk.0.ffn_up.weight"), out, err) && out.empty(), "t45: UE4M3 0x7F rejected");
    check(!st.read_mapped_tensor(*st.find_mapped("blk.0.attn_qkv.weight"), out, err), "t45: truncated scales on GdnVRows rejected");
    check(!st.read_mapped_tensor(*st.find_mapped("blk.0.ssm_out.weight"), out, err), "t45: truncated codes on GdnVCols rejected");
    check(!st.read_mapped_tensor(*st.find_mapped("blk.0.attn_gate.weight"), out, err), "t45: GdnZRows head mismatch rejected");
    MappedTensor t47_bad = *st.find_mapped("blk.0.ssm_out.weight"); t47_bad.ggml_type = 47;
    check(!st.read_mapped_tensor(t47_bad, out, err), "t45: Type-47 truncated codes rejected before apply_perm");
}
}  // namespace

int main() {
    basalt::models::qwen35::register_safetensors_provider();
    test_layout_and_tiling_parity();
    test_fail_closed_guards();
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
