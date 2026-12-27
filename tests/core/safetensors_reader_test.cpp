// tests/core/safetensors_reader_test.cpp - CPU tests for multi-shard HF safetensors reader,
// unbounded JSON quant manifests, exact FP64 host transforms, SafetensorsExpertSource, C-20a masking,
// lossless default flags, and optional real cached HF snapshot verification + dump for Python cross-check.
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

#ifdef BASALT_HAS_QWEN35
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/meta.hpp"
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

}  // namespace

int main(int argc, char** argv) {
    test_json_unbounded();
    test_fp64_conversions();

    std::string dump_root;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--dump") == 0) dump_root = argv[i + 1];

    // Check explicit --model <label> <path> args or default local HF cache paths if present.
    std::string home;
    if (const char* up = std::getenv("USERPROFILE")) home = up;
    else if (const char* hm = std::getenv("HOME")) home = hm;
    if (!home.empty()) {
        const fs::path hub = to_path(home) / ".cache" / "huggingface" / "hub";
        test_snapshot("cado35", from_path(hub / "models--Cadododoom--Qwen3.6-35B-A3B-TextOnly-FP4" / "snapshots" / "d5a133031b08a21f59c8c57478c1ef1134e66e64"),
                      173, false, true, dump_root.empty() ? "" : from_path(to_path(dump_root) / "cado35"));
        test_snapshot("nv122", from_path(hub / "models--nvidia--Qwen3.5-122B-A10B-NVFP4" / "snapshots" / "98915d837c4e7c87ac8296d02e89de19b3207e6d"),
                      148, false, true, dump_root.empty() ? "" : from_path(to_path(dump_root) / "nv122"));
        test_snapshot("nv35_meta", from_path(hub / "models--nvidia--Qwen3.6-35B-A3B-NVFP4" / "snapshots" / "1355db6a052410cfd62085d94b58866fd0f2c3c5"),
                      291, true, true, "");
        test_snapshot("nv235", from_path(hub / "models--NVFP4--Qwen3-235B-A22B-Instruct-2507-FP4" / "snapshots" / "0dae47bfe7b9519f5a81e2bb8439853ebaa58049"),
                      95, false, false, "");
    }
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
