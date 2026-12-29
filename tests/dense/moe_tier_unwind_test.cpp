// tests/dense/moe_tier_unwind_test.cpp - GPU-linked unwind RAII & dry-run planner tests:
// (a) D-10(c) TierDecodeReadsGuard unwind after real ExpertTier lookup+fetch_rows+start_cpu_rows+quarantine;
// (b) D-06(a) residual qwen35::plan_memory() on synthetic BF16-MTP safetensors fixture verifying p.host.pageable & host_left.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/spec/leaf_shedding.hpp"
#include "dense/moe_tier.hpp"
#include "models/qwen35/loaded.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace basalt;

int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "PASS" : "FAIL", msg); if (!ok) ++g_fail; }
fs::path to_path(const std::string& s) { return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size())); }
std::string from_path(const fs::path& p) { const auto u = p.u8string(); return std::string(reinterpret_cast<const char*>(u.data()), u.size()); }

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = to_path(platform::temp_dir()) / ("basalt_moe_unwind_" + tag + "_" + std::to_string((unsigned long long) ns));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDirGuard() { std::error_code ec; fs::remove_all(dir, ec); }
};

struct SynTensor { std::string name, dtype; std::vector<uint64_t> shape; uint64_t nbytes; };

bool write_zero_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
    std::string hdr = "{"; uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) { if (j) hdr += ","; hdr += std::to_string(ts[i].shape[j]); }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ts[i].nbytes) + "]}";
        off += ts[i].nbytes;
    }
    hdr += "}"; const uint64_t hlen = (uint64_t) hdr.size();
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8); f.write(hdr.data(), (std::streamsize) hdr.size());
    std::vector<uint8_t> z(65536, 0);
    for (uint64_t rem = off; rem > 0;) {
        const size_t n = (size_t) std::min<uint64_t>(rem, z.size());
        f.write(reinterpret_cast<const char*>(z.data()), (std::streamsize) n); rem -= n;
    }
    return (bool) f;
}

void test_tier_decode_reads_guard_unwind() {
    auto run_case = [&](int ram_slots, bool expect_fetch, bool expect_read) {
        TempDirGuard td(expect_fetch ? "fetch" : "read");
        constexpr int kH = 256, kF = 128, kE = 8, kK = 4;
        const uint64_t blob_b = kernels::moe::blob_bytes(kernels::moe::kTypeNvfp4Split, kH, kF);
        const std::string path = from_path(td.dir / "experts.bin");
        { std::vector<uint8_t> raw((size_t) kE * (size_t) blob_b, 0); std::ofstream f(td.dir / "experts.bin", std::ios::binary); f.write((const char*) raw.data(), (std::streamsize) raw.size()); }
        const int fd = platform::open_fd_utf8(path);
        core::ExpertTierSpec sp;
        sp.area = "basalt unwind"; sp.name = "unwind"; sp.n_layers = 1; sp.n_expert = kE; sp.top_k = kK;
        sp.n_embd = kH; sp.n_ff = kF; sp.path = path; sp.fd = fd; sp.range = core::FileRange(path, 0, (uint64_t) kE * blob_b);
        sp.layers.push_back({kernels::moe::kTypeNvfp4Split, kernels::moe::kTypeNvfp4Split, 0, blob_b, 0.0f});
        sp.keep_homes = true; sp.fetch_scratch = 2; sp.diag_tier_vram = 1; sp.diag_tier_ram = ram_slots; sp.preload_mode = 1;
        core::ExpertTier tier(std::move(sp)); core::LoadPlan lp; core::ExpertTier::Reserve res; std::string err;
        if (!tier.open(res, nullptr, lp, err) || !(core::Loader{}.run(lp, err)) || !tier.attach(err)) {
            if (fd >= 0) platform::close_fd(fd);
            return false;
        }
        cudaStream_t stream = nullptr; (void) cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        std::vector<float> hx((size_t) kH, 0.1f), hy((size_t) kK * kH, 0.0f);
        const int32_t ids[kK] = {1, 2, 3, 6}; const int start[kK + 1] = {0, 1, 2, 3, 4}, tok[kK] = {0, 0, 0, 0}, row[kK] = {0, 1, 2, 3};
        spec::SpecQuarantineRing qr; bool caught = false, had_read = false; int fetched1 = 0;
        try {
            tier.begin_token(1); core::ExpertTier::Lookup lk;
            if (!tier.lookup(0, ids, kK, lk, err)) throw std::runtime_error(err);
            dense::TierDecodeReadsGuard guard{tier, stream, &qr};
            for (int i = 0; i < kK; ++i) had_read = had_read || lk.reading[i];
            qr.stage(0, 6, 1, 1u << 1); fetched1 = tier.fetch_rows(0, lk, start);
            tier.start_cpu_rows(0, hx.data(), lk, start, tok, row, hy.data(), false);
            throw std::runtime_error("injected mid-window unwind");
        } catch (const std::runtime_error&) { caught = true; }
        bool next_ok = false; int fetched2 = 0;
        tier.begin_token(1); core::ExpertTier::Lookup lk2;
        if (tier.lookup(0, ids, kK, lk2, err)) {
            fetched2 = tier.fetch_rows(0, lk2, start);
            tier.start_cpu_rows(0, hx.data(), lk2, start, tok, row, hy.data(), false);
            if (fetched2 > 0) { (void) tier.await_fetch(stream, err); tier.release_fetch(stream); }
            tier.finish_cpu(); next_ok = tier.run_reading_cpu(0, hx.data(), lk2, start, tok, row, hy.data(), err);
        }
        (void) cudaStreamSynchronize(stream); (void) cudaStreamDestroy(stream); if (fd >= 0) platform::close_fd(fd);
        return caught && qr.size() == 0 && next_ok && (!expect_fetch || fetched1 > 0) && (!expect_read || had_read);
    };
    check(run_case(7, true, false) && run_case(5, false, true),
          "D-10(c) TierDecodeReadsGuard unwind releases fetch_rows/CPU/file-reads & clears quarantine cleanly");
}

void test_plan_memory_cpu_mtp_pageable_ram() {
    constexpr int kH = 256, kV = 5120, kNKV = 2, kHD = 256, kF = 1024;
    const std::string cfg =
        "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":4,\"hidden_size\":256,\"vocab_size\":5120,"
        "\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"num_experts_per_tok\":2,"
        "\"moe_intermediate_size\":1024,\"shared_expert_intermediate_size\":256,\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,"
        "\"partial_rotary_factor\":0.25,\"max_position_embeddings\":4096,\"full_attention_interval\":1,"
        "\"linear_key_head_dim\":128,\"linear_value_head_dim\":128,\"linear_num_key_heads\":2,\"linear_num_value_heads\":4,"
        "\"linear_conv_kernel_dim\":4,\"layer_types\":[\"full_attention\",\"full_attention\",\"full_attention\",\"full_attention\"]}";
    auto run_plan = [&](bool with_mtp, uint64_t host_avail, model::MemoryPlan& plan) {
        TempDirGuard td(with_mtp ? "mtp" : "nomtp");
        std::vector<SynTensor> ts = {
            {"model.embed_tokens.weight", "BF16", {kV, kH}, (uint64_t) kV * kH * 2},
            {"lm_head.weight", "BF16", {kV, kH}, (uint64_t) kV * kH * 2},
            {"model.norm.weight", "BF16", {kH}, (uint64_t) kH * 2},
        };
        if (with_mtp) {
            ts.push_back({"mtp.fc.weight", "BF16", {kH, 2 * kH}, (uint64_t) kH * 2 * kH * 2});
            ts.push_back({"mtp.layers.0.mlp.experts.0.gate_proj.weight", "BF16", {kF, kH}, (uint64_t) kF * kH * 2});
        }
        { std::ofstream f(td.dir / "config.json", std::ios::binary | std::ios::trunc); f.write(cfg.data(), (std::streamsize) cfg.size()); if (!f) return false; }
        if (!write_zero_shard(td.dir / "model.safetensors", ts)) return false;
        core::ModelFile mf; std::string err; const std::string pstr = from_path(td.dir);
        if (!mf.open(pstr, err) || !mf.register_gguf_view(err)) return false;
        model::MemoryAsk ask; ask.reads = std::make_shared<model::PackReads>(); ask.file = &mf; ask.req.paths = {pstr};
        ask.req.max_context = 4096; ask.req.sessions = 2; ask.req.draft = true; ask.req.diag_tier_vram = 0; ask.req.vram_reserve_mib = 64;
        ask.kv = "fp16"; ask.context = 4096; ask.host_available = host_avail; ask.cards = {{0, 0, 1200ull << 20, 1200ull << 20}};
        models::qwen35::plan_memory(ask, plan); return plan.reason.empty() && plan.why.empty() && plan.cards.size() == 1;
    };
    const uint64_t exp_p = 2ull * 4096ull * ((uint64_t) (2 * kNKV * kHD + kH) * 4ull + 20ull) +
                           (uint64_t) (kV - 4096) * ((uint64_t) kH + (uint64_t) ((kH + 63) / 64) * 4ull);
    model::MemoryPlan p0, p1, pt;
    const bool ok0 = run_plan(false, 2ull << 30, p0), ok1 = run_plan(true, 2ull << 30, p1);
    const uint64_t tight = p0.host.pinned + exp_p - 65536ull;
    const bool ok2 = run_plan(true, tight, pt);
    check(ok0 && ok1 && ok2 && p0.host.pageable == 0 && p1.host.pageable == exp_p && p1.host.pinned == p0.host.pinned &&
              pt.host.pinned + pt.host.pageable == tight && pt.host.pinned == p1.host.pinned - 65536ull,
          "D-06(a) residual: CpuMtpDrafter heap accounted in p.host.pageable (never p.host.pinned) & deducted from host_left");
}
}  // namespace

namespace basalt::models::qwen35 { void register_safetensors_provider(); }

int main() {
    basalt::models::qwen35::register_safetensors_provider();
    int nd = 0; if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= 0) return 77;
    std::printf("moe_tier_unwind_test\n");
    test_tier_decode_reads_guard_unwind();
    test_plan_memory_cpu_mtp_pageable_ram();
    std::printf(g_fail ? "moe_tier_unwind_test: %d FAILED\n" : "moe_tier_unwind_test: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
