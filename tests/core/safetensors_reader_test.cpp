// tests/core/safetensors_reader_test.cpp - CPU tests for multi-shard HF safetensors reader,
// unbounded JSON quant manifests, exact FP64 host transforms, SafetensorsExpertSource, C-20a masking,
// lossless default flags, and optional real cached HF snapshot verification + dump for Python cross-check.
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"

#ifdef BASALT_HAS_QWEN35
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/meta.hpp"
#include "models/qwen35/safetensors_layout.hpp"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace basalt::core;
fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

uint16_t f32_to_bf16_exact_fp64(double d) {
    const float f = (float) d;
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void test_json_unbounded() {
    std::string js = "{\"items\":[";
    for (int i = 0; i < 200; ++i) js += (i ? "," : "") + std::string("\"m.") + std::to_string(i) + "\"";
    js += "]}";
    Json j_cap, j_all;
    std::string err;
    check(parse_json(js.data(), js.size(), j_cap, err, false), "parse_json default succeeds");
    check(j_cap.get("items")->items.size() == Json::kJsonArrayKeep && j_cap.get("items")->count == 200,
          "parse_json default caps at 64 while recording count=200");
    check(parse_json(js.data(), js.size(), j_all, err, true), "parse_json keep_all_arrays=true succeeds");
    check(j_all.get("items")->items.size() == 200 && j_all.get("items")->items[199].s == "m.199",
          "parse_json keep_all_arrays=true drops 0 of 200 items");
}

void test_fp64_conversions() {
    // 1. All 256 E4M3FN codes -> BF16 (0-ULP vs FP64) + NaN 0x7F/0xFF -> 0.0f
    std::vector<uint8_t> codes(256);
    for (int i = 0; i < 256; ++i) codes[(size_t) i] = (uint8_t) i;
    const float sc1 = 1.0f;
    std::vector<uint16_t> bf_out(256);
    unpack_f8_e4m3_to_bf16(codes.data(), 1, 256, &sc1, 0, 1, 1, bf_out.data());
    bool exact_all = true;
    for (int c = 0; c < 256; ++c) {
        const uint32_t sign = (uint32_t) (c >> 7), exp = (uint32_t) ((c >> 3) & 15), man = (uint32_t) (c & 7);
        double ref = (exp == 15 && man == 7) ? 0.0
                   : (exp == 0 ? std::ldexp((double) man, -9) : std::ldexp(1.0 + (double) man / 8.0, (int) exp - 7));
        if (sign && !(exp == 15 && man == 7)) ref = -ref;
        const uint16_t want = f32_to_bf16_exact_fp64(ref);
        if (bf_out[(size_t) c] != want) exact_all = false;
    }
    check(exact_all, "F8E4M3ToBf16 unit scale 0-ULP vs FP64 across all 256 codes (incl 0x7F/0xFF->0)");

    // 2. Per-row & 2D blockwise FP8 unpack (0-ULP vs FP64)
    const uint64_t R = 8, C = 8;
    std::vector<uint8_t> q(R * C);
    for (uint64_t i = 0; i < R * C; ++i) q[(size_t) i] = (uint8_t) ((i * 37 + 13) & 0xFF);
    const float block_sc[4] = {0.125f, -0.75f, 2.25f, 0.03125f};
    std::vector<uint16_t> b2d(R * C);
    unpack_f8_e4m3_to_bf16(q.data(), R, C, block_sc, 2, 4, 4, b2d.data());
    bool exact_2d = true;
    for (uint64_t r = 0; r < R; ++r)
        for (uint64_t c = 0; c < C; ++c) {
            const double v = (double) f8_e4m3_to_f32(q[(size_t) (r * C + c)]) * (double) block_sc[(r / 4) * 2 + (c / 4)];
            if (b2d[(size_t) (r * C + c)] != f32_to_bf16_exact_fp64(v)) exact_2d = false;
        }
    check(exact_2d, "unpack_f8_e4m3_to_bf16 2D blockwise 0-ULP vs FP64");

    // 3. 0-centered BF16 norm (1 + w) and -exp(double(A_log))
    const float norm_in_f[4] = {-0.5f, 0.0f, 0.25f, 1.5f};
    uint16_t norm_in[4];
    for (int i = 0; i < 4; ++i) norm_in[i] = f32_to_bf16_rn(norm_in_f[i]);
    float norm_out[4] = {}, alog_out[4] = {};
    apply_norm_one_plus_bf16_to_f32(norm_in, 4, norm_out);
    apply_neg_exp_alog_bf16_to_f32(norm_in, 4, alog_out);
    bool norm_ok = true, alog_ok = true;
    for (int i = 0; i < 4; ++i) {
        if (norm_out[i] != bf16_bits_to_f32(norm_in[i]) + 1.0f) norm_ok = false;
        const float want_a = (float) (-std::exp((double) bf16_bits_to_f32(norm_in[i])));
        if (std::memcmp(&alog_out[i], &want_a, 4) != 0) alog_ok = false;
    }
    check(norm_ok, "apply_norm_one_plus_bf16_to_f32 exact (1 + w)");
    check(alog_ok, "apply_neg_exp_alog_bf16_to_f32 exact FP64->FP32 (-exp(A_log))");

    // 4. GDN value-head permutation for h_v=32 (k=16) and h_v=64 (k=16)
    const auto m32 = gdn_vhead_source_map(32, 16);
    const auto m64 = gdn_vhead_source_map(64, 16);
    check(m32[0] == 0 && m32[1] == 2 && m32[16] == 1 && m32[31] == 31, "GDN head map h_v=32, k=16 matches checkpoint_qwen35");
    check(m64[0] == 0 && m64[1] == 4 && m64[16] == 1 && m64[63] == 63, "GDN head map h_v=64, k=16 matches checkpoint_qwen35");

    // 5. C-20a variable-E_l logit masking
    float logits[2 * 8] = {};
    mask_variable_expert_logits(logits, 8, 2, 8, 5);
    check(std::isfinite(logits[4]) && std::isinf(logits[5]) && logits[5] < 0.0f && std::isinf(logits[15]) && logits[15] < 0.0f,
          "C-20a mask_variable_expert_logits writes -inf for e >= E_l");

    // 6. Lossless prefill defaults OFF
    basalt::program::CommonOptions co;
    basalt::model::LoadRequest lr;
    basalt::dense::Options dop;
    check(!co.lossy_fp8_prefill && !co.lossy_fp4_prefill && !co.lossy_gdn_tc &&
          !lr.lossy_fp8_prefill && !lr.lossy_fp4_prefill && !lr.lossy_gdn_tc &&
          !dop.lossy_fp8_prefill && !dop.lossy_fp4_prefill && !dop.lossy_gdn_tc,
          "All --lossy-{fp8-prefill,fp4-prefill,gdn-tc} flags are OFF by default");
    check(conv_out_bytes(Conv::F8E4M3ToBf16, 16) == 32 && conv_out_bytes(Conv::Bf16NormOnePlus, 16) == 32 &&
          conv_out_bytes(Conv::Bf16NegExpALog, 16) == 32, "Loader Conv output sizes exact");
}

#ifdef BASALT_HAS_QWEN35
void test_snapshot(const std::string& label, const std::string& path, size_t expect_min_excl_or_ql,
                   bool expect_mixed, bool check_experts, const std::string& dump_dir) {
    if (!fs::exists(to_path(path))) {
        std::printf("skip %s (not present: %s)\n", label.c_str(), path.c_str());
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    ModelFile mf;
    std::string err;
    const bool ok_open = mf.open(path, err);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("info %s open=%.2f ms shards=%zu raw_tensors=%zu\n", label.c_str(), ms,
                mf.safetensors() ? mf.safetensors()->shard_paths().size() : 0,
                mf.safetensors() ? mf.safetensors()->raw_tensors().size() : 0);
    check(ok_open && mf.source_kind() == ModelSourceKind::Safetensors && mf.safetensors() != nullptr,
          (label + ": ModelFile::open safetensors").c_str());
    if (!ok_open) { std::printf("     err=%s\n", err.c_str()); return; }
    check(ms < 500.0, (label + ": fast header open (cold)").c_str());
    ModelFile mf_warm;
    const auto tw0 = std::chrono::steady_clock::now();
    const bool ok_warm = mf_warm.open(path, err);
    const double ms_warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    std::printf("info %s warm_open=%.2f ms\n", label.c_str(), ms_warm);
    check(ok_warm && ms_warm < 150.0, (label + ": fast header open (warm)").c_str());

    const SafetensorsDir& st = *mf.safetensors();
    const QuantManifest& q = st.quant();
    const size_t manifest_n = q.is_mixed_precision ? q.quantized_layers.size() : q.exclude_modules.size();
    std::printf("info %s algo=%s mixed=%d excl=%zu ql=%zu (fp8=%zu nvfp4=%zu)\n", label.c_str(),
                q.quant_algo.c_str(), (int) q.is_mixed_precision, q.exclude_modules.size(),
                q.quantized_layers.size(), q.fp8_layer_count, q.nvfp4_layer_count);
    check(q.is_mixed_precision == expect_mixed, (label + ": mixed precision detection").c_str());
    check(manifest_n >= expect_min_excl_or_ql, (label + ": 0 dropped manifest items").c_str());

    check(mf.register_gguf_view(err), (label + ": register_gguf_view").c_str());
#ifdef BASALT_HAS_QWEN35
    if (st.arch() == "qwen35moe" || st.arch() == "qwen35") {
        const basalt::GgufFile gg(path);
        const std::string v_err = basalt::models::qwen35::validate_meta(gg);
        check(v_err.empty(), (label + ": qwen35::validate_meta").c_str());
        if (!v_err.empty()) std::printf("     validate_meta err=%s\n", v_err.c_str());
        std::string g_err;
        const auto geo = basalt::models::qwen35::geometry(gg, g_err);
        check(g_err.empty(), (label + ": qwen35::geometry & Geometry::check()").c_str());
        if (!g_err.empty()) std::printf("     geometry err=%s\n", g_err.c_str());
        // Verify --gpu-plan dry-run memory planner (0 B CUDA allocation!)
        basalt::model::MemoryAsk ask;
        ask.reads = std::make_shared<basalt::model::PackReads>();
        ask.file = &mf;
        ask.req.paths = {path};
        ask.req.max_context = 8192;
        ask.req.sessions = 1;
        ask.kv = "fp16";
        ask.context = 8192;
        ask.host_available = 64ull << 30;
        ask.cards = {{0, 0, 32ull << 30, 32ull << 30}};
        basalt::model::MemoryPlan plan;
        basalt::models::qwen35::plan_memory(ask, plan);
        check(plan.reason.empty() && plan.cards.size() == 1 && plan.cards[0].weights > 0,
              (label + ": --gpu-plan dry-run on raw HF safetensors dir (0 B CUDA alloc)").c_str());
        if (label == "cado35") {
            size_t n_t45 = 0, n_t47 = 0;
            for (const auto& [nm, mt] : st.mapped_tensors()) {
                if (mt.ggml_type == 45) ++n_t45; else if (mt.ggml_type == 47) ++n_t47;
            }
            check(n_t45 == 250 && n_t47 == 0, "cado35: all 250 NVFP4 dense tensors map to Type-45 NVFP4_PLANES (0 Type-47)");
        }
        (void) geo;
    }
#endif

    if (check_experts) {
        SafetensorsExpertSource es;
        std::string eerr;
        check(es.open(st, eerr), (label + ": SafetensorsExpertSource::open").c_str());
        if (!eerr.empty()) std::printf("     expert_source err=%s\n", eerr.c_str());
        check(es.layer_expert_count(0) == st.n_experts(), (label + ": layer 0 expert count matches config").c_str());
        if (st.has_mtp()) {
            const auto* mm = es.layer_meta(st.n_layers());
            check(mm != nullptr && mm->is_mtp && mm->n_experts == st.n_experts(),
                  (label + ": MTP experts indexed (2D or 3D-fused BF16)").c_str());
            if (mm) std::printf("info %s mtp_kind=%d mtp_experts=%d blob=%llu\n", label.c_str(),
                                (int) mm->kind, mm->n_experts, (unsigned long long) mm->blob_bytes);
        }
        if (!st.metadata_only()) {
            std::vector<uint8_t> blob((size_t) es.blob_bytes(0));
            check(es.read_expert_blob(0, 0, blob.data(), eerr), (label + ": read_expert_blob(0,0)").c_str());
            const auto* meta0 = es.layer_meta(0);
            float tail[4] = {};
            std::memcpy(tail, blob.data() + meta0->tail_offset, 16);
            check(std::isfinite(tail[0]) && tail[0] > 0.0f && std::isfinite(tail[1]) && tail[1] > 0.0f &&
                  std::isfinite(tail[2]) && tail[2] > 0.0f && tail[3] == 0.0f,
                  (label + ": expert(0,0) ws2 tail finite & positive").c_str());
        }
    }

    if (!dump_dir.empty() && !st.metadata_only()) {
        fs::create_directories(to_path(dump_dir));
        const char* names[] = {
            "output_norm.weight", "blk.0.attn_norm.weight", "blk.0.post_attention_norm.weight",
            "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight", "blk.0.ssm_conv1d.weight",
            "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight", "blk.0.attn_qkv.weight",
            "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
            "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight",
            "mtp.norm.weight", "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight"
        };
        for (const char* nm : names) {
            if (!st.find_mapped(nm)) continue;
            std::vector<uint8_t> bytes;
            if (!st.read_tensor_bytes(nm, bytes, err)) {
                check(false, (label + ": read_tensor_bytes " + nm).c_str());
                continue;
            }
            std::ofstream ofs(to_path(dump_dir) / (std::string(nm) + ".bin"), std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
        }
    }
}
#endif

struct SyntheticTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = to_path(basalt::platform::temp_dir()) /
              ("basalt_st_test_" + tag + "_" + std::to_string((unsigned long long) ns));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), (std::streamsize) s.size());
    return (bool) f;
}

bool write_shard(const fs::path& p, const std::vector<SyntheticTensor>& tensors) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(t.shape[j]);
        }
        const uint64_t end = off + (uint64_t) t.data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    const uint64_t hlen = (uint64_t) hdr.size();
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& t : tensors) {
        if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    }
    return (bool) f;
}

#ifdef BASALT_HAS_QWEN35
std::vector<uint8_t> f32_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<uint8_t> bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(vals[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

std::vector<uint8_t> f16_bytes_raw(const std::vector<uint16_t>& bits) {
    std::vector<uint8_t> out(bits.size() * 2);
    std::memcpy(out.data(), bits.data(), out.size());
    return out;
}

void test_fix1b_fp8_hardening() {
    // 1. Main suite: FP8 [1,1] normal linear + token_embd [1,1] + [B_r,1] + [1,cols] w/ weight_block_size
    //    + 192x192 weight_block_size key-level fallback + mismatch + transposed + invalid 1D + U8 scale dtype
    {
        TempDirGuard td("fp8_main");
        const std::string cfg =
            "{"
            "\"model_type\":\"qwen3_5\","
            "\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]},"
            "\"text_config\":{"
            "  \"model_type\":\"qwen3_5_text\","
            "  \"num_hidden_layers\":2,\"hidden_size\":8,\"vocab_size\":8,"
            "  \"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":8,"
            "  \"intermediate_size\":8,\"layer_types\":[\"full_attention\",\"full_attention\"],"
            "  \"quantization_config\":{\"quant_method\":\"fp8\"}"
            "}}";
        check(write_text(td.dir / "config.json", cfg), "fix1b: write main config.json");

        std::vector<uint8_t> f8_64(64, 0x38u);  // 0x38 = 1.0f in E4M3FN
        std::vector<uint8_t> f8_32(32, 0x38u);
        std::vector<uint8_t> f8_192(192 * 192, 0x38u);
        std::vector<uint8_t> f8_128(128 * 128, 0x38u);
        std::vector<SyntheticTensor> ts = {
            // [1,1] scalar on normal linear -> native kGgmlF8 + .scale {1}
            {"model.layers.0.self_attn.k_proj.weight", "F8_E4M3", {8, 8}, f8_64},
            {"model.layers.0.self_attn.k_proj.weight_scale", "F32", {1, 1}, f32_bytes({0.25f})},
            // [1,1] scalar on token_embd -> kGgmlBf16 unpacked (never kGgmlF8)
            {"model.embed_tokens.weight", "F8_E4M3", {8, 8}, f8_64},
            {"model.embed_tokens.weight_scale", "F32", {1, 1}, f32_bytes({0.5f})},
            // [1, cols] per-column with declared weight_block_size -> passes!
            {"model.layers.0.self_attn.o_proj.weight", "F8_E4M3", {8, 4}, f8_32},
            {"model.layers.0.self_attn.o_proj.weight_scale", "F32", {1, 4}, f32_bytes({0.25f, 0.5f, 1.0f, 2.0f})},
            // 192x192 with [2,2] scale & key-level fallback weight_block_size=[128,128] -> (100,100) uses block (0,0)
            {"model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {192, 192}, f8_192},
            {"model.layers.0.mlp.gate_proj.weight_scale", "F32", {2, 2}, f32_bytes({1.0f, 2.0f, 3.0f, 4.0f})},
            // Declared weight_block_size=[128,128] mismatch on divisible 128x128 with [2,2] scale -> MUST error
            {"model.layers.0.mlp.up_proj.weight", "F8_E4M3", {128, 128}, f8_128},
            {"model.layers.0.mlp.up_proj.weight_scale", "F32", {2, 2}, f32_bytes({1.0f, 1.0f, 1.0f, 1.0f})},
            // Transposed [4,8] on [8,4] -> error
            {"model.layers.0.self_attn.q_proj.weight", "F8_E4M3", {8, 4}, f8_32},
            {"model.layers.0.self_attn.q_proj.weight_scale", "F32", {4, 8}, f32_bytes(std::vector<float>(32, 1.0f))},
            // Invalid 1D [3] on [8,4] -> error
            {"model.layers.0.self_attn.v_proj.weight", "F8_E4M3", {8, 4}, f8_32},
            {"model.layers.0.self_attn.v_proj.weight_scale", "F32", {3}, f32_bytes({1.0f, 1.0f, 1.0f})},
            // U8 scale dtype -> error (both unpacked and scalar scale tensor)
            {"model.layers.0.mlp.down_proj.weight", "F8_E4M3", {8, 4}, f8_32},
            {"model.layers.0.mlp.down_proj.weight_scale", "U8", {8, 1}, std::vector<uint8_t>(8, 1)},
            {"model.layers.1.self_attn.q_proj.weight", "F8_E4M3", {8, 8}, f8_64},
            {"model.layers.1.self_attn.q_proj.weight_scale", "U8", {1, 1}, std::vector<uint8_t>(1, 1)},
        };
        check(write_shard(td.dir / "model.safetensors", ts), "fix1b: write main shard");

        SafetensorsDir st;
        std::string err;
        check(st.open(from_path(td.dir), err), "fix1b: open main fixture");
        const MappedTensor* mk = st.find_mapped("blk.0.attn_k.weight");
        const MappedTensor* mks = st.find_mapped("blk.0.attn_k.scale");
        check(mk && mk->ggml_type == 44 && !mk->unpack_fp8_to_bf16 && mks && mks->gguf_shape.size() == 1 && mks->gguf_shape[0] == 1,
              "fix1b: FP8 [1,1] on normal linear -> native kGgmlF8 + .scale {1}");
        std::vector<uint8_t> bytes;
        float sc_v = 0.0f;
        check(st.read_tensor_bytes("blk.0.attn_k.scale", bytes, err) && bytes.size() == 4, "fix1b: read [1,1] .scale");
        if (bytes.size() == 4) std::memcpy(&sc_v, bytes.data(), 4);
        check(sc_v == 0.25f, "fix1b: [1,1] .scale value exact");

        const MappedTensor* mte = st.find_mapped("token_embd.weight");
        check(mte && mte->ggml_type == 30 && mte->unpack_fp8_to_bf16 && st.find_mapped("token_embd.scale") == nullptr,
              "fix1b: FP8 [1,1] on token_embd -> kGgmlBf16 unpacked");
        check(st.read_tensor_bytes("token_embd.weight", bytes, err) && bytes.size() == 128, "fix1b: unpack token_embd [1,1]");
        if (bytes.size() == 128) {
            uint16_t b0 = 0;
            std::memcpy(&b0, bytes.data(), 2);
            check(bf16_bits_to_f32(b0) == 0.5f, "fix1b: token_embd [1,1] value == 0.5f");
        }

        check(st.read_tensor_bytes("blk.0.attn_output.weight", bytes, err) && bytes.size() == 64,
              "fix1b: FP8 [1,cols] per-column with declared weight_block_size passes");
        if (bytes.size() == 64) {
            uint16_t b0 = 0, b3 = 0;
            std::memcpy(&b0, bytes.data() + (5 * 4 + 0) * 2, 2);
            std::memcpy(&b3, bytes.data() + (5 * 4 + 3) * 2, 2);
            check(bf16_bits_to_f32(b0) == 0.25f && bf16_bits_to_f32(b3) == 2.0f, "fix1b: FP8 [1,cols] per-col values exact");
        }

        check(st.read_tensor_bytes("blk.0.ffn_gate.weight", bytes, err) && bytes.size() == 192 * 192 * 2,
              "fix1b: FP8 192x192 weight_block_size key-level fallback from text_config to root");
        if (bytes.size() == 192 * 192 * 2) {
            uint16_t b_100 = 0, b_130 = 0;
            std::memcpy(&b_100, bytes.data() + (100 * 192 + 100) * 2, 2);
            std::memcpy(&b_130, bytes.data() + (130 * 192 + 130) * 2, 2);
            check(bf16_bits_to_f32(b_100) == 1.0f && bf16_bits_to_f32(b_130) == 4.0f,
                  "fix1b: 192x192 (100,100) uses block (0,0) and (130,130) uses block (1,1)");
        }

        err.clear();
        check(!st.read_tensor_bytes("blk.0.ffn_up.weight", bytes, err) && !err.empty(),
              "fix1b: declared weight_block_size mismatch on divisible shape errors");
        err.clear();
        check(!st.read_tensor_bytes("blk.0.attn_q.weight", bytes, err) && !err.empty(),
              "fix1b: transposed [4,8] on [8,4] errors");
        err.clear();
        check(!st.read_tensor_bytes("blk.0.attn_v.weight", bytes, err) && !err.empty(),
              "fix1b: invalid 1D [3] scale errors");
        err.clear();
        check(!st.read_tensor_bytes("blk.0.ffn_down.weight", bytes, err) && !err.empty(),
              "fix1b: U8 scale dtype on unpacked FP8 errors");
        err.clear();
        check(!st.read_tensor_bytes("blk.1.attn_q.scale", bytes, err) && !err.empty(),
              "fix1b: U8 scale dtype on scalar .scale errors");
    }

    // 2. Unscaled FP8 token_embd + [B_r, 1] divisible + non-divisible 129x129 without weight_block_size
    {
        TempDirGuard td("fp8_nowbs");
        const std::string cfg =
            "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":1,\"hidden_size\":8,\"vocab_size\":8,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":8,\"intermediate_size\":8,"
            "\"layer_types\":[\"full_attention\"]}";
        check(write_text(td.dir / "config.json", cfg), "fix1b: write no-wbs config.json");
        std::vector<SyntheticTensor> ts = {
            {"model.embed_tokens.weight", "F8_E4M3", {8, 8}, std::vector<uint8_t>(64, 0x40u)},  // 0x40 = 2.0f
            {"model.layers.0.self_attn.v_proj.weight", "F8_E4M3", {8, 4}, std::vector<uint8_t>(32, 0x38u)},
            {"model.layers.0.self_attn.v_proj.weight_scale", "F32", {2, 1}, f32_bytes({0.5f, 3.0f})},
            {"model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {129, 129}, std::vector<uint8_t>(129 * 129, 0x38u)},
            {"model.layers.0.mlp.gate_proj.weight_scale", "F32", {2, 2}, f32_bytes({1.0f, 2.0f, 3.0f, 4.0f})},
        };
        check(write_shard(td.dir / "model.safetensors", ts), "fix1b: write no-wbs shard");
        SafetensorsDir st;
        std::string err;
        check(st.open(from_path(td.dir), err), "fix1b: open no-wbs fixture");
        std::vector<uint8_t> bytes;
        const MappedTensor* mte = st.find_mapped("token_embd.weight");
        check(mte && mte->ggml_type == 30 && mte->unpack_fp8_to_bf16, "fix1b: unscaled FP8 token_embd -> kGgmlBf16");
        check(st.read_tensor_bytes("token_embd.weight", bytes, err) && bytes.size() == 128, "fix1b: unpack unscaled token_embd");
        if (bytes.size() == 128) {
            uint16_t b0 = 0;
            std::memcpy(&b0, bytes.data(), 2);
            check(bf16_bits_to_f32(b0) == 2.0f, "fix1b: unscaled token_embd implicit unit scale == 2.0f");
        }
        check(st.read_tensor_bytes("blk.0.attn_v.weight", bytes, err) && bytes.size() == 64, "fix1b: FP8 [B_r,1] divisible passes");
        if (bytes.size() == 64) {
            uint16_t r0 = 0, r5 = 0;
            std::memcpy(&r0, bytes.data(), 2);
            std::memcpy(&r5, bytes.data() + (5 * 4) * 2, 2);
            check(bf16_bits_to_f32(r0) == 0.5f && bf16_bits_to_f32(r5) == 3.0f, "fix1b: FP8 [B_r,1] values exact");
        }
        err.clear();
        check(!st.read_tensor_bytes("blk.0.ffn_gate.weight", bytes, err) && !err.empty(),
              "fix1b: non-divisible 129x129 without weight_block_size errors");
    }

    // 3. text_config.quantization_config.weight_block_size direct lookup (no root quantization_config)
    {
        TempDirGuard td("fp8_tc_wbs");
        const std::string cfg =
            "{\"model_type\":\"qwen3_5\",\"text_config\":{\"model_type\":\"qwen3_5_text\","
            "\"num_hidden_layers\":1,\"hidden_size\":8,\"vocab_size\":8,\"num_attention_heads\":1,"
            "\"num_key_value_heads\":1,\"head_dim\":8,\"intermediate_size\":8,\"layer_types\":[\"full_attention\"],"
            "\"quantization_config\":{\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}}}";
        check(write_text(td.dir / "config.json", cfg), "fix1b: write tc_wbs config.json");
        std::vector<SyntheticTensor> ts = {
            {"model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {192, 192}, std::vector<uint8_t>(192 * 192, 0x38u)},
            {"model.layers.0.mlp.gate_proj.weight_scale", "F32", {2, 2}, f32_bytes({1.0f, 2.0f, 3.0f, 4.0f})},
        };
        check(write_shard(td.dir / "model.safetensors", ts), "fix1b: write tc_wbs shard");
        SafetensorsDir st;
        std::string err;
        std::vector<uint8_t> bytes;
        check(st.open(from_path(td.dir), err) && st.quant().quant_method == "fp8",
              "fix1b: text_config quantization_config ingested");
        check(st.read_tensor_bytes("blk.0.ffn_gate.weight", bytes, err) && bytes.size() == 192 * 192 * 2,
              "fix1b: text_config weight_block_size=[128,128] resolves 192x192");
        if (bytes.size() == 192 * 192 * 2) {
            uint16_t b_100 = 0;
            std::memcpy(&b_100, bytes.data() + (100 * 192 + 100) * 2, 2);
            check(bf16_bits_to_f32(b_100) == 1.0f, "fix1b: text_config 192x192 (100,100) uses block (0,0)");
        }
    }
}

void test_fix1a_expert_source() {
    const uint64_t H = 64, F = 64;
    const size_t pc = (size_t) (H * F / 2), ps = (size_t) (H * F / 16);
    auto push_nvfp4_expert = [&](std::vector<SyntheticTensor>& shard, const std::string& ep,
                                 bool use_gs, const std::string& dt, const std::vector<uint8_t>& s0,
                                 const std::vector<uint8_t>& s1, const std::vector<uint8_t>& s2) {
        const char* roles[3] = {"gate_proj", "up_proj", "down_proj"};
        const std::vector<uint8_t>* sbs[3] = {&s0, &s1, &s2};
        for (int m = 0; m < 3; ++m) {
            const std::string base = ep + roles[m];
            shard.push_back({base + ".weight", "U8", {F, H / 2}, std::vector<uint8_t>(pc, (uint8_t) (m + 1))});
            shard.push_back({base + ".weight_scale", "F8_E4M3", {F, H / 16}, std::vector<uint8_t>(ps, 0x38u)});
            shard.push_back({base + (use_gs ? ".weight_global_scale" : ".weight_scale_2"), dt, {1}, *sbs[m]});
        }
    };

    // 1. Multi-shard NVFP4 with mixed weight_scale_2 (F32/BF16/F16) + reciprocal weight_global_scale + C-20a (E0=3, E1=2)
    //    + optional MTP scale failure rollback!
    {
        TempDirGuard td("exp_multi");
        const std::string cfg =
            "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":2,\"hidden_size\":64,\"vocab_size\":64,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,\"num_experts\":3,"
            "\"num_experts_per_tok\":1,\"moe_intermediate_size\":64,\"layer_types\":[\"full_attention\",\"full_attention\"]}";
        check(write_text(td.dir / "config.json", cfg), "fix1a: write multi-shard config");
        std::vector<SyntheticTensor> sh0, sh1;
        // Layer 0: 3 experts across shard 0 and shard 1
        push_nvfp4_expert(sh0, "model.layers.0.mlp.experts.0.", false, "F32", f32_bytes({0.25f}), f32_bytes({0.5f}), f32_bytes({1.25f}));
        push_nvfp4_expert(sh1, "model.layers.0.mlp.experts.1.", true, "F32", f32_bytes({4.0f}), f32_bytes({2.0f}), f32_bytes({-0.0f}));
        push_nvfp4_expert(sh0, "model.layers.0.mlp.experts.2.", false, "BF16", bf16_bytes({0.75f}), bf16_bytes({1.5f}), bf16_bytes({2.0f}));
        // Layer 1: C-20a variable count E_1 = 2 < max_experts (3), F16 scales (0x3C00=1.0, 0x3800=0.5, 0x0001=2^-24 subnormal)
        push_nvfp4_expert(sh1, "model.layers.1.mlp.experts.0.", false, "F16", f16_bytes_raw({0x3C00u}), f16_bytes_raw({0x3800u}), f16_bytes_raw({0x0001u}));
        push_nvfp4_expert(sh0, "model.layers.1.mlp.experts.1.", true, "BF16", bf16_bytes({8.0f}), bf16_bytes({4.0f}), bf16_bytes({2.0f}));
        // Optional MTP layer with corrupted U8 weight_scale_2 -> must roll back MTP while main layers succeed!
        sh1.push_back({"mtp.fc.weight", "BF16", {H, 2 * H}, std::vector<uint8_t>((size_t) (H * 2 * H * 2), 0)});
        push_nvfp4_expert(sh1, "mtp.layers.0.mlp.experts.0.", false, "U8", {1}, {1}, {1});

        check(write_shard(td.dir / "model-00001-of-00002.safetensors", sh0), "fix1a: write shard 0");
        check(write_shard(td.dir / "model-00002-of-00002.safetensors", sh1), "fix1a: write shard 1");

        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && st.has_mtp(), "fix1a: open multi-shard SafetensorsDir");
        check(es.open(st, err), "fix1a: SafetensorsExpertSource::open succeeds despite bad optional MTP scale");
        check(es.layer_expert_count(0) == 3 && es.layer_expert_count(1) == 2,
              "fix1a: C-20a variable expert counts E_0=3 != E_1=2");
        check(!es.has_mtp_experts() && es.layer_meta(2) == nullptr,
              "fix1a: optional MTP scale failure rolled back cleanly");

        std::vector<uint8_t> blob((size_t) es.blob_bytes(0));
        auto check_tail = [&](int l, int e, float w0, float w1, float w2, const char* msg) {
            std::string rerr;
            const bool ok = es.read_expert_blob(l, e, blob.data(), rerr);
            float t[4] = {};
            std::memcpy(t, blob.data() + es.layer_meta(l)->tail_offset, 16);
            uint32_t b2 = 0, w2b = 0;
            std::memcpy(&b2, &t[2], 4);
            std::memcpy(&w2b, &w2, 4);
            check(ok && t[0] == w0 && t[1] == w1 && b2 == w2b && t[3] == 0.0f, msg);
        };
        check_tail(0, 0, 0.25f, 0.5f, 1.25f, "fix1a: shard0 F32 weight_scale_2 exact");
        check_tail(0, 1, 0.25f, 0.5f, 0.0f, "fix1a: shard1 F32 reciprocal weight_global_scale + -0.0->+0.0 exact");
        check_tail(0, 2, 0.75f, 1.5f, 2.0f, "fix1a: shard0 BF16 weight_scale_2 exact");
        check_tail(1, 0, 1.0f, 0.5f, std::ldexp(1.0f, -24), "fix1a: shard1 F16 incl subnormal weight_scale_2 exact");
        check_tail(1, 1, 0.125f, 0.25f, 0.5f, "fix1a: shard0 BF16 reciprocal weight_global_scale exact");
    }

    // 2. metadata_only MTP preservation
    {
        TempDirGuard td("exp_meta_mtp");
        const std::string cfg =
            "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":1,\"hidden_size\":64,\"vocab_size\":64,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,\"num_experts\":1,"
            "\"num_experts_per_tok\":1,\"moe_intermediate_size\":64,\"layer_types\":[\"full_attention\"]}";
        const std::string idx =
            "{\"weight_map\":{"
            "\"model.layers.0.mlp.experts.0.gate_proj.weight\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.up_proj.weight\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.down_proj.weight\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.gate_proj.weight_scale\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.up_proj.weight_scale\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.down_proj.weight_scale\":\"s.safetensors\","
            "\"model.layers.0.mlp.experts.0.gate_proj.weight_scale_2\":\"s.safetensors\","
            "\"mtp.fc.weight\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.gate_proj.weight\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.up_proj.weight\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.down_proj.weight\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.gate_proj.weight_scale\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.up_proj.weight_scale\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.down_proj.weight_scale\":\"s.safetensors\","
            "\"mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_2\":\"s.safetensors\""
            "}}";
        check(write_text(td.dir / "config.json", cfg) && write_text(td.dir / "model.safetensors.index.json", idx),
              "fix1a: write metadata_only MTP fixture");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && st.metadata_only() && es.open(st, err) && es.has_mtp_experts(),
              "fix1a: metadata_only preserves MTP experts");
    }

    // 3. Failed open() (early dim failure & bad-scale failure) -> queue_tier_experts() returns false
    {
        TempDirGuard td("exp_fail");
        const std::string cfg_nodim =
            "{\"model_type\":\"qwen3_5\",\"num_hidden_layers\":1,\"hidden_size\":64,\"vocab_size\":64,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,\"intermediate_size\":64}";
        check(write_text(td.dir / "config.json", cfg_nodim), "fix1a: write nodim config");
        check(write_shard(td.dir / "model.safetensors", {{"model.embed_tokens.weight", "BF16", {64, 64}, std::vector<uint8_t>(64 * 64 * 2, 0)}}),
              "fix1a: write nodim shard");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        LoadPlan plan;
        auto noop = [](int, int, uint8_t*&, uint8_t*&, int&) {};
        check(st.open(from_path(td.dir), err) && !es.open(st, err), "fix1a: early dim failure returns false");
        err.clear();
        check(!es.queue_tier_experts(1, 1, noop, plan, err) && !err.empty(),
              "fix1a: queue_tier_experts returns false after early dim open() failure");

        TempDirGuard td2("exp_badsc");
        const std::string cfg_bad =
            "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":1,\"hidden_size\":64,\"vocab_size\":64,"
            "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,\"num_experts\":1,"
            "\"num_experts_per_tok\":1,\"moe_intermediate_size\":64,\"layer_types\":[\"full_attention\"]}";
        std::vector<SyntheticTensor> sh_bad;
        push_nvfp4_expert(sh_bad, "model.layers.0.mlp.experts.0.", false, "U8", {1}, {1}, {1});
        check(write_text(td2.dir / "config.json", cfg_bad) && write_shard(td2.dir / "model.safetensors", sh_bad),
              "fix1a: write bad-scale fixture");
        SafetensorsDir st2;
        SafetensorsExpertSource es2;
        check(st2.open(from_path(td2.dir), err) && !es2.open(st2, err), "fix1a: bad main-layer scale fails open()");
        err.clear();
        check(!es2.queue_tier_experts(1, 1, noop, plan, err) && !err.empty() && es2.layer_meta(0) == nullptr,
              "fix1a: queue_tier_experts returns false & state reset after bad-scale open() failure");
    }
}

void test_d11_header_and_slice_bounds() {
    const std::string cfg_moe =
        "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":1,\"hidden_size\":64,\"vocab_size\":64,"
        "\"num_attention_heads\":1,\"num_key_value_heads\":1,\"head_dim\":64,\"num_experts\":1,"
        "\"num_experts_per_tok\":1,\"moe_intermediate_size\":64,\"layer_types\":[\"full_attention\"]}";
    auto write_raw_shard = [](const fs::path& p, const std::string& hdr, size_t payload_bytes) {
        const uint64_t hlen = (uint64_t) hdr.size();
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize) hdr.size());
        if (payload_bytes > 0) {
            std::vector<uint8_t> z(payload_bytes, 0);
            f.write(reinterpret_cast<const char*>(z.data()), (std::streamsize) z.size());
        }
        return (bool) f;
    };

    // 1. Decimal u64 overflow in data_offsets rejected
    {
        TempDirGuard td("d11_u64_ovf");
        const std::string hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],"
                                "\"data_offsets\":[0,18446744073709551616]}}";
        check(write_text(td.dir / "config.json", cfg_moe) && write_raw_shard(td.dir / "model.safetensors", hdr, 16),
              "d11: write u64 overflow shard");
        SafetensorsDir st;
        std::string err;
        check(!st.open(from_path(td.dir), err), "d11: decimal u64 overflow in data_offsets rejected");
    }
    // 2. data_base + b0 overflow rejected
    {
        TempDirGuard td("d11_base_ovf");
        const std::string hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[1],"
                                "\"data_offsets\":[18446744073709551610,18446744073709551615]}}";
        check(write_text(td.dir / "config.json", cfg_moe) && write_raw_shard(td.dir / "model.safetensors", hdr, 16),
              "d11: write data_base+b0 overflow shard");
        SafetensorsDir st;
        std::string err;
        check(!st.open(from_path(td.dir), err), "d11: b0 > UINT64_MAX - data_base rejected");
    }
    // 3. b1 > shard_size - data_base rejected (truncated shard)
    {
        TempDirGuard td("d11_trunc_shard");
        const std::string hdr = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],"
                                "\"data_offsets\":[0,8192]}}";
        check(write_text(td.dir / "config.json", cfg_moe) && write_raw_shard(td.dir / "model.safetensors", hdr, 32),
              "d11: write truncated shard");
        SafetensorsDir st;
        std::string err;
        check(!st.open(from_path(td.dir), err), "d11: b1 > shard_size - data_base rejected");
    }
    // 4. Bad sl->nbytes rejected for Nvfp4Split6
    {
        TempDirGuard td("d11_nvfp4_bad_nbytes");
        const size_t pc = 64u * 64u / 2u, ps = 64u * 64u / 16u;
        const std::vector<uint8_t> f32_one = {0, 0, 0x80, 0x3f};
        std::vector<SyntheticTensor> ts = {
            {"model.layers.0.mlp.experts.0.gate_proj.weight", "U8", {64, 32}, std::vector<uint8_t>(pc, 0)},
            {"model.layers.0.mlp.experts.0.up_proj.weight", "U8", {64, 32}, std::vector<uint8_t>(pc, 0)},
            {"model.layers.0.mlp.experts.0.down_proj.weight", "U8", {64, 32}, std::vector<uint8_t>(pc - 16, 0)},
            {"model.layers.0.mlp.experts.0.gate_proj.weight_scale", "U8", {64, 4}, std::vector<uint8_t>(ps, 0)},
            {"model.layers.0.mlp.experts.0.up_proj.weight_scale", "U8", {64, 4}, std::vector<uint8_t>(ps, 0)},
            {"model.layers.0.mlp.experts.0.down_proj.weight_scale", "U8", {64, 4}, std::vector<uint8_t>(ps, 0)},
            {"model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", "F32", {1}, f32_one},
            {"model.layers.0.mlp.experts.0.up_proj.weight_scale_2", "F32", {1}, f32_one},
            {"model.layers.0.mlp.experts.0.down_proj.weight_scale_2", "F32", {1}, f32_one},
        };
        check(write_text(td.dir / "config.json", cfg_moe) && write_shard(td.dir / "model.safetensors", ts),
              "d11: write bad Nvfp4Split6 slice fixture");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && !es.open(st, err), "d11: bad Nvfp4Split6 nbytes rejected");
    }
    // 5. Bad sl->nbytes rejected for Bf16Split3
    {
        TempDirGuard td("d11_bf16_bad_nbytes");
        const size_t mat = 64u * 64u * 2u;
        std::vector<SyntheticTensor> ts = {
            {"model.layers.0.mlp.experts.0.gate_proj.weight", "BF16", {64, 64}, std::vector<uint8_t>(mat, 0)},
            {"model.layers.0.mlp.experts.0.up_proj.weight", "BF16", {64, 64}, std::vector<uint8_t>(mat - 64, 0)},
            {"model.layers.0.mlp.experts.0.down_proj.weight", "BF16", {64, 64}, std::vector<uint8_t>(mat, 0)},
        };
        check(write_text(td.dir / "config.json", cfg_moe) && write_shard(td.dir / "model.safetensors", ts),
              "d11: write bad Bf16Split3 slice fixture");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && !es.open(st, err), "d11: bad Bf16Split3 nbytes rejected");
    }
    // 6. Bad sl->nbytes rejected for Bf16Fused2, while metadata_only Bf16Fused2 still passes
    {
        TempDirGuard td("d11_fused2_bad_nbytes");
        const size_t dn = 64u * 64u * 2u;
        std::vector<SyntheticTensor> ts = {
            {"model.layers.0.mlp.experts.gate_up_proj", "BF16", {1, 128, 64}, std::vector<uint8_t>(2u * dn - 64, 0)},
            {"model.layers.0.mlp.experts.down_proj", "BF16", {1, 64, 64}, std::vector<uint8_t>(dn, 0)},
        };
        check(write_text(td.dir / "config.json", cfg_moe) && write_shard(td.dir / "model.safetensors", ts),
              "d11: write bad Bf16Fused2 fixture");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && !es.open(st, err), "d11: bad Bf16Fused2 nbytes rejected");
    }
    {
        TempDirGuard td("d11_fused2_meta_ok");
        const std::string idx = "{\"weight_map\":{"
                                "\"model.layers.0.mlp.experts.gate_up_proj\":\"s.safetensors\","
                                "\"model.layers.0.mlp.experts.down_proj\":\"s.safetensors\"}}";
        check(write_text(td.dir / "config.json", cfg_moe) && write_text(td.dir / "model.safetensors.index.json", idx),
              "d11: write metadata_only Bf16Fused2 fixture");
        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && st.metadata_only() && es.open(st, err),
              "d11: metadata_only Bf16Fused2 passes with nbytes==0");
    }
}
#endif

class TestLayoutProvider final : public SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "mock_st_arch"; }
    Match match_config(const Json& cfg, const SafetensorsDir&, std::string& err) const override {
        const Json* mt = cfg.get("model_type"); if (!mt || !mt->is_string()) return Match::No;
        if (mt->s == "mock_st_reject") { err = "mock_st_arch: explicit reject"; return Match::Reject; }
        return mt->s == "mock_st_arch" ? Match::Yes : Match::No;
    }
    bool populate_dir(const SafetensorsDir&, const Json& cfg, DirSummary& out, std::string&) const override {
        out.arch = "mock_st_arch"; out.n_layers = 1; out.n_embd = 16; out.n_vocab = cfg.get("vocab_size") ? cfg.get("vocab_size")->i64() : 32; return true;
    }
    bool build_pack_meta(const SafetensorsDir& dir, const Json&, Json& m, std::vector<ModelFile::Section>& secs, std::string&) const override {
        m = Json{}; m.type = Json::Type::Object; Json a; a.type = Json::Type::String; a.s = "mock_st_arch"; m.members["arch"] = std::move(a);
        auto held = std::make_shared<std::vector<uint8_t>>(std::vector<uint8_t>{'H', 'E', 'L', 'D'});
        secs.push_back(ModelFile::Section{"mock.held", 0, held->size(), dir.root(), std::move(held)}); return true;
    }
    bool build_virtual_gguf(const SafetensorsDir&, const Json&, basalt::VirtualGguf& v, std::string&) const override { v.no_mmap = true; return true; }
    TokenizerLayoutOptions tokenizer_options(const SafetensorsDir&, const Json&) const override { TokenizerLayoutOptions o; o.pre = "mock_st_arch"; return o; }
};
void test_provider_registry_and_mock() {
    register_safetensors_provider(std::make_unique<TestLayoutProvider>()); register_safetensors_provider(std::make_unique<TestLayoutProvider>());
    { TempDirGuard td("mock_pos");
      const std::vector<SyntheticTensor> ts = {{"scale_e8m0", "F8_E8M0", {4}, {127, 128, 129, 130}}, {"exc_u32", "U32", {2}, {1, 0, 0, 0, 2, 0, 0, 0}}};
      check(write_text(td.dir / "config.json", "{\"model_type\":\"mock_st_arch\",\"vocab_size\":32}") && write_shard(td.dir / "model.safetensors", ts) &&
            write_shard(td.dir / "mtp.safetensors", {{"mtp.sidecar", "BF16", {2}, {0, 0, 0, 0}}}), "mock: write fixture");
      ModelFile mf; std::string err; std::vector<uint8_t> sec_bytes;
      check(mf.open(from_path(td.dir), err, true) && mf.safetensors() != nullptr, "mock: open succeeds");
      const SafetensorsDir& st = *mf.safetensors(); const ShardTensor *se = st.find_raw("scale_e8m0"), *su = st.find_raw("exc_u32");
      check(st.arch() == "mock_st_arch" && st.shard_paths().size() == 1 && st.find_raw("mtp.sidecar") == nullptr &&
            se && se->dtype == StDtype::F8_E8M0 && su && su->dtype == StDtype::U32 &&
            mf.read("mock.held", sec_bytes, err) && sec_bytes.size() == 4 && sec_bytes[0] == 'H', "mock: sidecar skip + F8_E8M0/U32 + Section::held"); }
    { TempDirGuard td("mock_neg"); SafetensorsDir st; std::string err;
      check(write_text(td.dir / "config.json", "{\"model_type\":\"mock_st_reject\"}") && write_shard(td.dir / "m.safetensors", {{"w", "U8", {4}, {0, 0, 0, 0}}}), "mock: neg");
      check(!st.open(from_path(td.dir), err) && err.find("explicit reject") != std::string::npos, "mock: Match::Reject");
      check(write_text(td.dir / "config.json", "{\"model_type\":\"unknown_arch_xyz\"}"), "mock: unknown");
      err.clear(); check(!st.open(from_path(td.dir), err) && err.find("unsupported") != std::string::npos, "mock: unknown arch rejected");
      check(write_text(td.dir / "config.json", "{\"model_type\":\"mock_st_arch\"}") &&
            write_text(td.dir / "model.safetensors.index.json", "{\"weight_map\":{\"a\":\"m.safetensors\",\"b\":\"missing.safetensors\"}}"), "mock: partial idx");
      err.clear(); check(!st.open(from_path(td.dir), err) && err.find("missing.safetensors") != std::string::npos, "mock: partial-missing index rejected"); }
}

void test_conversation_store_hash_dir() {
    TempDirGuard td_a("conv_hash_a"), td_b("conv_hash_b"), td_c("conv_hash_c"), td_empty("conv_hash_empty");
    const std::string cfg1 = "{\"model_type\":\"qwen3_5_moe\",\"vocab_size\":64}";
    const std::string cfg2 = "{\"model_type\":\"qwen3_5_moe\",\"vocab_size\":128}";
    std::vector<uint8_t> w1(128, 0x11), w2(128, 0x22);
    const std::vector<SyntheticTensor> ts1 = {{"w", "BF16", {8, 8}, w1}};
    const std::vector<SyntheticTensor> ts2 = {{"w", "BF16", {8, 8}, w2}};
    check(write_text(td_a.dir / "config.json", cfg1) &&
          write_shard(td_a.dir / "model-00001-of-00001.safetensors", ts1) &&
          write_text(td_b.dir / "config.json", cfg2) &&
          write_shard(td_b.dir / "model-00001-of-00001.safetensors", ts1) &&
          write_text(td_c.dir / "config.json", cfg1) &&
          write_shard(td_c.dir / "model-00001-of-00001.safetensors", ts2),
          "conv_hash: write HF directory fixtures");
    const uint64_t seed = 0x123456789abcdef0ull;
    const uint64_t ha1 = conversation_store_hash_file(from_path(td_a.dir), seed);
    const uint64_t ha2 = conversation_store_hash_file(from_path(td_a.dir), seed);
    const uint64_t hb = conversation_store_hash_file(from_path(td_b.dir), seed);
    const uint64_t hc = conversation_store_hash_file(from_path(td_c.dir), seed);
    const uint64_t he = conversation_store_hash_file(from_path(td_empty.dir), seed);
    check(ha1 == ha2, "conv_hash: HF directory hash is deterministic");
    check(ha1 != hb, "conv_hash: distinct config.json yields distinct directory identity");
    check(ha1 != hc, "conv_hash: identical-size shard byte change yields distinct directory identity");
    check(ha1 != he, "conv_hash: populated HF directory differs from empty directory");
    // SD3-02: tensors/ subdirectory shards and root hf_quant_config.json must contribute to directory identity
    TempDirGuard td_t1("conv_hash_t1"), td_t2("conv_hash_t2"), td_q1("conv_hash_q1"), td_q2("conv_hash_q2");
    fs::create_directories(td_t1.dir / "tensors");
    fs::create_directories(td_t2.dir / "tensors");
    check(write_text(td_t1.dir / "config.json", cfg1) &&
          write_shard(td_t1.dir / "tensors" / "model-00001.safetensors", ts1) &&
          write_text(td_t2.dir / "config.json", cfg1) &&
          write_shard(td_t2.dir / "tensors" / "model-00001.safetensors", ts2) &&
          write_text(td_q1.dir / "config.json", cfg1) && write_text(td_q1.dir / "hf_quant_config.json", "{\"q\":1}") &&
          write_shard(td_q1.dir / "model-00001-of-00001.safetensors", ts1) &&
          write_text(td_q2.dir / "config.json", cfg1) && write_text(td_q2.dir / "hf_quant_config.json", "{\"q\":2}") &&
          write_shard(td_q2.dir / "model-00001-of-00001.safetensors", ts1),
          "conv_hash: write tensors/ and hf_quant_config.json fixtures");
    const uint64_t ht1 = conversation_store_hash_file(from_path(td_t1.dir), seed);
    const uint64_t ht2 = conversation_store_hash_file(from_path(td_t2.dir), seed);
    const uint64_t hq1 = conversation_store_hash_file(from_path(td_q1.dir), seed);
    const uint64_t hq2 = conversation_store_hash_file(from_path(td_q2.dir), seed);
    check(ht1 != ht2 && ht1 != ha1, "conv_hash: byte flip in tensors/*.safetensors changes identity");
    check(hq1 != hq2 && hq1 != ha1, "conv_hash: hf_quant_config.json change alters identity");
    const char* env_home = std::getenv("USERPROFILE");
    if (!env_home || !env_home[0]) env_home = std::getenv("HOME");
    if (env_home && env_home[0]) {
        const std::string home(env_home);
        const fs::path snap = to_path(home) / ".cache" / "huggingface" / "hub" /
                              "models--Cadododoom--Qwen3.6-35B-A3B-TextOnly-FP4" / "snapshots" /
                              "d5a133031b08a21f59c8c57478c1ef1134e66e64";
        if (fs::exists(snap)) {
            const uint64_t hs = conversation_store_hash_file(from_path(snap), seed);
            check(hs != he && hs != ha1, "conv_hash: live symlinked Qwen3.6-35B snapshot hashes real shard bytes");
        }
    }
}

void test_weight_table_load_layout_only() {
    const std::string idx =
        "# dense index v3\n"
        "# align 256 pool 1024 tensors 3\n"
        "a.weight 0 2 0 512 0 512 128 0 0 0 0 0 0 0 0 0 0 0\n"
        "skip.weight 0 4 512 256 512 256 128 0 0 0 0 0 0 0 0 0 0 0\n"
        "b.weight 0 4 768 256 768 256 16 8 0 0 0 0 0 0 0 0 0 0\n";
    PackFiles pf;
    pf.index.path = "virtual_dense.index";
    pf.index.held = std::make_shared<std::vector<uint8_t>>(idx.begin(), idx.end());
    pf.index.bytes = pf.index.held->size();
    std::vector<uint8_t> arena(1024, 0xA5);
    WeightTable wt; std::string err;
    const std::set<std::string> skip = {"skip.weight"};
    check(wt.load_layout_only(pf, arena.data(), arena.size(), err, &skip), "load_layout_only: succeeds with empty pack.files");
    const WeightRef *ra = wt.find("a.weight"), *rs = wt.find("skip.weight"), *rb = wt.find("b.weight");
    check(ra && rs && rb && wt.report().arena_bytes == 768 && ra->data == arena.data() && ra->bytes == 512 &&
          rs->data == nullptr && !rs->resident && rb->data == arena.data() + 512 && rb->ne0 == 16 && rb->ne1 == 8,
          "load_layout_only: compacted arena pointers, skipped row, and arena_bytes exact");
    check(!wt.load_layout_only(pf, arena.data(), 512, err, &skip), "load_layout_only: rejects undersized arena");
}

}  // namespace

int main(int argc, char** argv) {
    test_json_unbounded();
    test_fp64_conversions();
    test_provider_registry_and_mock();
    test_conversation_store_hash_dir();
    test_weight_table_load_layout_only();

#ifdef BASALT_HAS_QWEN35
    basalt::models::qwen35::register_safetensors_provider();
    test_fix1b_fp8_hardening();
    test_fix1a_expert_source();
    test_d11_header_and_slice_bounds();

    std::string dump_root;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--dump") == 0) dump_root = argv[i + 1];

    const char* env_home = std::getenv("USERPROFILE");
    if (!env_home || !env_home[0]) env_home = std::getenv("HOME");
    if (env_home && env_home[0]) {
        const std::string home(env_home);
        const fs::path hub = to_path(home) / ".cache" / "huggingface" / "hub";
        test_snapshot("cado35", from_path(hub / "models--Cadododoom--Qwen3.6-35B-A3B-TextOnly-FP4" / "snapshots" / "d5a133031b08a21f59c8c57478c1ef1134e66e64"),
                      173, false, true, dump_root.empty() ? "" : from_path(to_path(dump_root) / "cado35"));
        test_snapshot("nv122", from_path(hub / "models--nvidia--Qwen3.5-122B-A10B-NVFP4" / "snapshots" / "98915d837c4e7c87ac8296d02e89de19b3207e6d"),
                      148, false, true, dump_root.empty() ? "" : from_path(to_path(dump_root) / "nv122"));
        test_snapshot("nv35_meta", from_path(hub / "models--nvidia--Qwen3.6-35B-A3B-NVFP4" / "snapshots" / "1355db6a052410cfd62085d94b58866fd0f2c3c5"),
                      291, true, true, "");
        const fs::path nv235 = hub / "models--NVFP4--Qwen3-235B-A22B-Instruct-2507-FP4" / "snapshots" / "0dae47bfe7b9519f5a81e2bb8439853ebaa58049";
        if (fs::exists(nv235)) {
            ModelFile mf_u; std::string uerr;
            check(!mf_u.open(from_path(nv235), uerr) && uerr.find("unsupported") != std::string::npos,
                  "nv235: unregistered qwen3_moe rejected cleanly");
        }
    }
#else
    (void) argc; (void) argv;
#endif
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
