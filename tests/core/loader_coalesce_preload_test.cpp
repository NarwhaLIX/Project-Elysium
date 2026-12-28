// tests/core/loader_coalesce_preload_test.cpp - unit & GPU parity tests for:
//   1. core::Loader small-gap (<= 256 KiB) span coalescing (host + device 0-ULP identity & abort teardown)
//   2. --preload-mode and --lossy-cpu-act-quant CLI option parsing & purity quarantine
//   3. Generic run_layer_outer_prefill (VRAM tape == pinned-RAM spill == Chunk-Outer 0-ULP across T and row_bytes)
//   4. platform::pci_device_numa_node & platform::bind_numa_memory defensive smoke checks
#include "arguments.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/layer_outer_prefill.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

bool has_cuda_device() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

struct TempDataFile {
    std::string path;
    std::vector<uint8_t> bytes;

    explicit TempDataFile(size_t size) : bytes(size) {
        std::mt19937_64 rng(0xE2A3C0A1E5C3ULL);
        for (size_t i = 0; i + 8 <= size; i += 8) {
            const uint64_t v = rng();
            std::memcpy(bytes.data() + i, &v, 8);
        }
        for (size_t i = (size & ~size_t(7)); i < size; ++i) bytes[i] = (uint8_t) (i * 131 + 17);
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = (std::filesystem::temp_directory_path() /
                ("basalt_loader_coalesce_" + std::to_string((long long) stamp) + ".bin"))
                   .string();
        std::FILE* fp = basalt::platform::open_file_utf8(path, "wb");
        check(fp != nullptr, "temp file open");
        if (fp) {
            const size_t wrote = std::fwrite(bytes.data(), 1, bytes.size(), fp);
            check(wrote == bytes.size(), "temp file write");
            std::fclose(fp);
        }
    }

    ~TempDataFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void test_loader_coalescing(bool gpu) {
    using namespace basalt::core;
    constexpr size_t kFileSize = 44ull << 20;
    TempDataFile f(kFileSize);

    struct Slice {
        uint64_t off;
        uint64_t len;
    };

    // Host slices:
    //   - Group A: 5 slices separated by <= 256 KiB gaps (including unaligned offsets & exact 256 KiB gap) -> 1 span
    //   - Group B: 1 slice after a (256 KiB + 1) gap -> stays unmerged
    //   - Group C: 5 slices of 8 MiB separated by 64 KiB gaps (> 32 MiB combined) -> splits cleanly into 2 spans
    std::vector<Slice> host_slices;
    uint64_t cur = 4099;
    const uint64_t gaps_a[4] = {0, 4096, 65536, Loader::kCoalesceMaxGap};
    for (int i = 0; i < 5; ++i) {
        const uint64_t len = (1ull << 20) + 333 * (uint64_t) i;
        host_slices.push_back({cur, len});
        cur += len + (i < 4 ? gaps_a[i] : 0);
    }
    cur += Loader::kCoalesceMaxGap + 1;
    host_slices.push_back({cur, 128ull << 10});   // unmerged (gap > 256 KiB)
    cur += (128ull << 10) + (512ull << 10);
    // Group C starts at cur (~6 MiB) and spans 5 * 8 MiB + 4 * 64 KiB = 40.25 MiB (wait: make 5 * 6 MiB = 30.25 MiB
    // vs 6 * 6 MiB = 36.3 MiB so all slices fit comfortably inside kFileSize = 44 MiB!)
    for (int i = 0; i < 6; ++i) {
        const uint64_t len = 6ull << 20;
        host_slices.push_back({cur, len});
        cur += len + (64ull << 10);
    }
    check(cur <= kFileSize, "host slices fit inside temp file");

    // Device slices (reusing file offsets in another region; queued out of offset order):
    //   - 5 slices separated by <= 256 KiB gaps -> 1 coalesced device span
    //   - 1 slice after (256 KiB + 8) gap -> unmerged device slice
    std::vector<Slice> dev_slices;
    uint64_t dcur = (1ull << 20) + 777;
    const uint64_t dev_gaps[4] = {17, 131072, Loader::kCoalesceMaxGap, 0};
    for (int i = 0; i < 5; ++i) {
        const uint64_t len = (768ull << 10) + 19 * (uint64_t) i;
        dev_slices.push_back({dcur, len});
        dcur += len + (i < 4 ? dev_gaps[i] : 0);
    }
    dcur += Loader::kCoalesceMaxGap + 8;
    dev_slices.push_back({dcur, 256ull << 10});
    check(dcur + (256ull << 10) <= kFileSize, "device slices fit inside temp file");

    auto run_once = [&](bool coalesce, std::vector<std::vector<uint8_t>>& host_out,
                        std::vector<std::vector<uint8_t>>& dev_out, uint64_t& spans_out) {
        host_out.clear();
        dev_out.clear();
        for (const Slice& s : host_slices) host_out.emplace_back(s.len + 16, (uint8_t) 0xCD);

        std::vector<void*> d_ptrs;
        if (gpu) {
            for (const Slice& s : dev_slices) {
                void* p = nullptr;
                check(cudaMalloc(&p, (size_t) s.len) == cudaSuccess, "loader test cudaMalloc");
                d_ptrs.push_back(p);
            }
        }

        LoadPlan plan;
        const int fid = plan.file(f.path);
        // Queue early-RAM host slices (Group A) in scrambled order before device slices, then device slices
        // in scrambled order, then remaining host slices (Group B + Group C).
        const int order_a[5] = {3, 0, 4, 1, 2};
        for (int idx : order_a) {
            LoadItem it;
            it.file = fid;
            it.off = host_slices[(size_t) idx].off;
            it.bytes = host_slices[(size_t) idx].len;
            it.host = host_out[(size_t) idx].data();
            plan.add(it);
        }
        if (gpu) {
            const int order_d[6] = {2, 5, 0, 4, 1, 3};
            for (int idx : order_d) {
                LoadItem it;
                it.file = fid;
                it.off = dev_slices[(size_t) idx].off;
                it.bytes = dev_slices[(size_t) idx].len;
                it.dev = d_ptrs[(size_t) idx];
                it.device = 0;
                plan.add(it);
            }
        }
        for (size_t i = 5; i < host_slices.size(); ++i) {
            LoadItem it;
            it.file = fid;
            it.off = host_slices[i].off;
            it.bytes = host_slices[i].len;
            it.host = host_out[i].data();
            plan.add(it);
        }

        Loader loader(4);
        check(loader.coalesce_spans() == true, "loader default coalesce_spans is true");
        loader.set_coalesce_spans(coalesce);
        check(loader.coalesce_spans() == coalesce, "loader set_coalesce_spans reflected");
        std::string err;
        check(loader.run(plan, err), coalesce ? "loader coalesced run" : "loader uncoalesced run");
        spans_out = loader.last_coalesced_spans();

        if (gpu) {
            for (size_t i = 0; i < dev_slices.size(); ++i) {
                dev_out.emplace_back((size_t) dev_slices[i].len, (uint8_t) 0xAB);
                check(cudaMemcpy(dev_out[i].data(), d_ptrs[i], (size_t) dev_slices[i].len,
                                 cudaMemcpyDeviceToHost) == cudaSuccess,
                      "loader test cudaMemcpy D2H");
                (void) cudaFree(d_ptrs[i]);
            }
        }
    };

    std::vector<std::vector<uint8_t>> host_coal, host_raw, dev_coal, dev_raw;
    uint64_t spans_coal = 0, spans_raw = 0;
    run_once(true, host_coal, dev_coal, spans_coal);
    run_once(false, host_raw, dev_raw, spans_raw);

    // Group A (1 span) + Group C (5x6MiB=30.25MiB -> 1 span of 5 items, 6th stays single, or check exact count):
    // Wait: 5 * 6 MiB + 4 * 64 KiB = 30.25 MiB <= 32 MiB; 6 * 6 MiB + 5 * 64 KiB = 36.3125 MiB > 32 MiB -> 1 span of 5 items.
    // So expected spans: Group A (1) + Group C (1) + Device Group (1 if gpu else 0).
    const uint64_t expected_spans = gpu ? 3ull : 2ull;
    check(spans_coal == expected_spans, "loader coalesced span count matches gap/32MiB rules");
    check(spans_raw == 0, "loader uncoalesced span count is 0");

    for (size_t i = 0; i < host_slices.size(); ++i) {
        const Slice& s = host_slices[i];
        check(std::memcmp(host_coal[i].data(), host_raw[i].data(), (size_t) s.len) == 0,
              "loader host coalesced == uncoalesced 0-ULP");
        check(std::memcmp(host_coal[i].data(), f.bytes.data() + s.off, (size_t) s.len) == 0,
              "loader host coalesced == file reference");
        check(host_coal[i][(size_t) s.len] == 0xCD, "loader host canary untouched");
    }
    if (gpu) {
        for (size_t i = 0; i < dev_slices.size(); ++i) {
            const Slice& s = dev_slices[i];
            check(std::memcmp(dev_coal[i].data(), dev_raw[i].data(), (size_t) s.len) == 0,
                  "loader device coalesced == uncoalesced 0-ULP");
            check(std::memcmp(dev_coal[i].data(), f.bytes.data() + s.off, (size_t) s.len) == 0,
                  "loader device coalesced == file reference");
        }
    }

    // Abort teardown test: coalesced span whose last item runs past EOF must fail cleanly,
    // release_staging() must succeed cleanly, and a subsequent valid coalesced run must pass.
    {
        Loader loader(2);
        std::vector<uint8_t> b0(65536, 0), b1(65536, 0);
        LoadPlan bad;
        const int fid = bad.file(f.path);
        LoadItem i0;
        i0.file = fid;
        i0.off = kFileSize - 131072;
        i0.bytes = 65536;
        i0.host = b0.data();
        bad.add(i0);
        LoadItem i1;
        i1.file = fid;
        i1.off = kFileSize - 32;   // gap <= 256 KiB from i0 -> coalesces into short-read span
        i1.bytes = 65536;
        i1.host = b1.data();
        bad.add(i1);
        std::string err;
        check(!loader.run(bad, err) && !err.empty(), "loader coalesced short read fails cleanly");
        check(loader.last_coalesced_spans() == 1, "short-read test actually exercised coalesced span");
        loader.release_staging();

        // Subsequent valid coalesced run on the same Loader
        std::vector<uint8_t> g0(4096, 0), g1(4096, 0);
        LoadPlan good;
        const int gfid = good.file(f.path);
        LoadItem gi0;
        gi0.file = gfid;
        gi0.off = 4096;
        gi0.bytes = 4096;
        gi0.host = g0.data();
        good.add(gi0);
        LoadItem gi1;
        gi1.file = gfid;
        gi1.off = 4096 + 4096 + 8192;
        gi1.bytes = 4096;
        gi1.host = g1.data();
        good.add(gi1);
        err.clear();
        check(loader.run(good, err) && loader.last_coalesced_spans() == 1,
              "loader subsequent valid coalesced run succeeds after abort + release_staging");
        check(std::memcmp(g0.data(), f.bytes.data() + gi0.off, 4096) == 0 &&
                  std::memcmp(g1.data(), f.bytes.data() + gi1.off, 4096) == 0,
              "loader post-abort valid bytes match");
    }
}

void test_cli_flags() {
    using basalt::program::CommonOptions;
    using basalt::program::PreloadMode;
    using basalt::program::cli::parse_options;

    struct StubAdapter final : basalt::model::ModelAdapter {
        const char* name;
        explicit StubAdapter(const char* n) : name(n) {}
        const char* arch() const override { return name; }
        std::string validate(const basalt::GgufFile&) const override { return {}; }
        basalt::model::ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
        basalt::model::TokenizerSpec tokenizer_spec() const override { return {}; }
        int max_slots() const override { return 1; }
        basalt::program::GpuModes gpu_modes() const override { return {1, 1, 1}; }
        basalt::model::TokenNames token_names() const override { return {}; }
        PreTokenizer pretokenizer() const override { return {}; }
        basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    };
    const StubAdapter qwen35moe("qwen35moe"), gemma4("gemma4"), hy4flash("hy4flash");
    const StubAdapter deepseek41("deepseek41"), ernie55("ernie55"), glm5next("glm5next"), mistral5("mistral5");

    auto parse_for = [](std::vector<std::string> words, CommonOptions& o, const basalt::model::ModelAdapter* ad) -> std::optional<int> {
        std::vector<std::string> buf;
        buf.push_back("basalt");
        for (auto& w : words) buf.push_back(std::move(w));
        std::vector<char*> argv;
        argv.reserve(buf.size());
        for (auto& s : buf) argv.push_back(s.data());
        return parse_options((int) argv.size(), argv.data(), o, ad);
    };
    auto parse = [&](std::vector<std::string> words, CommonOptions& o) { return parse_for(std::move(words), o, &qwen35moe); };

    {
        CommonOptions o;
        check(!parse({}, o).has_value(), "default flags parse ok");
        check(o.preload_mode == PreloadMode::Auto, "default preload_mode is Auto");
        check(!o.lossy_cpu_act_quant && o.lossy.empty(), "default lossy_cpu_act_quant off and lossy empty");
    }
    {
        CommonOptions o;
        check(!parse({"--lossy-cpu-act-quant", "f32"}, o).has_value(), "--lossy-cpu-act-quant f32 parses ok");
        check(!o.lossy_cpu_act_quant && o.lossy.empty(), "--lossy-cpu-act-quant f32 keeps lossy empty");
    }
    {
        CommonOptions o;
        check(!parse({"--lossy-cpu-act-quant", "q8"}, o).has_value(), "--lossy-cpu-act-quant q8 parses ok");
        check(o.lossy_cpu_act_quant && o.lossy.size() == 1 && o.lossy[0].flag == "--lossy-cpu-act-quant",
              "--lossy-cpu-act-quant q8 sets bool and populates lossy");
    }
    {
        CommonOptions o;
        check(!parse({"--lossy-cpu-act-quant", "q8", "--lossy-cpu-act-quant", "q8"}, o).has_value(),
              "duplicate --lossy-cpu-act-quant q8 parses ok");
        check(o.lossy_cpu_act_quant && o.lossy.size() == 1, "duplicate q8 does not duplicate lossy entry");
    }
    {
        CommonOptions o;
        check(!parse({"--lossy-cpu-act-quant", "q8", "--lossy-cpu-act-quant", "f32"}, o).has_value(),
              "q8 then f32 parses ok");
        check(!o.lossy_cpu_act_quant && o.lossy.empty(), "q8 overridden to f32 clears lossy");
    }
    {
        CommonOptions o;
        const auto rc = parse({"--lossy-cpu-act-quant", "fp8"}, o);
        check(rc.has_value() && *rc == 2, "invalid --lossy-cpu-act-quant rejected");
    }
    {
        CommonOptions o;
        check(!parse({"--preload-mode", "auto"}, o).has_value() && o.preload_mode == PreloadMode::Auto,
              "--preload-mode auto");
        check(!parse({"--preload-mode", "on"}, o).has_value() && o.preload_mode == PreloadMode::On,
              "--preload-mode on");
        check(!parse({"--preload-mode", "off"}, o).has_value() && o.preload_mode == PreloadMode::Off,
              "--preload-mode off");
        const auto rc = parse({"--preload-mode", "invalid"}, o);
        check(rc.has_value() && *rc == 2, "invalid --preload-mode rejected");
    }
    {
        for (const StubAdapter* nvfp4 : {&gemma4, &hy4flash}) {
            CommonOptions o;
            check(!parse_for({"--preload-mode", "off", "--lossy-cpu-act-quant", "q8"}, o, nvfp4).has_value() &&
                      o.preload_mode == PreloadMode::Off && o.lossy_cpu_act_quant,
                  "NVFP4 Funnel-2 accepts --preload-mode and --lossy-cpu-act-quant");
        }
        for (const StubAdapter* non_nvfp4 : {&deepseek41, &ernie55, &glm5next}) {
            CommonOptions o;
            check(!parse_for({"--preload-mode", "off"}, o, non_nvfp4).has_value() && o.preload_mode == PreloadMode::Off,
                  "non-NVFP4 Funnel-2 accepts --preload-mode");
            const auto rc = parse_for({"--lossy-cpu-act-quant", "q8"}, o, non_nvfp4);
            check(rc.has_value() && *rc == 2, "non-NVFP4 Funnel-2 rejects --lossy-cpu-act-quant");
        }
        for (const basalt::model::ModelAdapter* rej : {static_cast<const basalt::model::ModelAdapter*>(&mistral5),
                                                       static_cast<const basalt::model::ModelAdapter*>(nullptr)}) {
            CommonOptions o;
            const auto rc1 = parse_for({"--preload-mode", "on"}, o, rej);
            const auto rc2 = parse_for({"--lossy-cpu-act-quant", "q8"}, o, rej);
            check(rc1.has_value() && *rc1 == 2 && rc2.has_value() && *rc2 == 2,
                  "mistral5 and nullptr reject --preload-mode and --lossy-cpu-act-quant");
        }
    }
    {
        basalt::model::LoadRequest req;
        check(req.preload_mode == PreloadMode::Auto && !req.lossy_cpu_act_quant,
              "LoadRequest defaults match lossless/auto");
    }
}

void test_layer_outer_prefill(bool quick) {
    using namespace basalt::core;
    constexpr int kLayers = 4;
    constexpr int kTau = kLayerOuterTau;

    // Chunk grid unit checks (aligned and unaligned pos0).
    {
        const auto g = layer_outer_chunks(37, 300, 256);
        check(g.size() == 2 && g[0].c0 == 0 && g[0].n == 219 && g[0].pos == 37 &&
                  g[1].c0 == 219 && g[1].n == 81 && g[1].pos == 256,
              "layer_outer_chunks matches canonical absolute-position grid");
    }

    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "create stream");

    auto run_case = [&](int T, int64_t pos0, size_t row_bytes) {
        const size_t cols = row_bytes / sizeof(float);
        check(row_bytes % sizeof(float) == 0, "row_bytes multiple of float");

        // Deterministic host embeddings [T, cols] and per-layer norm weights [kLayers, cols].
        std::vector<float> h_emb((size_t) T * cols);
        for (int t = 0; t < T; ++t) {
            const int64_t p = pos0 + t;
            for (size_t c = 0; c < cols; ++c) {
                const uint32_t h = (uint32_t) ((uint64_t) p * 2654435761ull ^ (uint64_t) c * 2246822519ull);
                h_emb[(size_t) t * cols + c] = ((float) (int32_t) (h & 0xFFFFu) / 32768.0f) - 1.0f;
            }
        }
        std::vector<std::vector<float>> h_w(kLayers, std::vector<float>(cols));
        for (int l = 0; l < kLayers; ++l) {
            for (size_t c = 0; c < cols; ++c) {
                h_w[(size_t) l][c] = 0.5f + 0.01f * (float) ((l * 17 + (int) c) % 97);
            }
        }

        // Device staging for one layer's weights (staged ONCE per begin_layer!) + per-layer causal state row.
        float* d_layer_w = nullptr;
        float* d_layer_states = nullptr;
        check(cudaMalloc(&d_layer_w, row_bytes) == cudaSuccess, "cudaMalloc d_layer_w");
        check(cudaMalloc(&d_layer_states, (size_t) kLayers * row_bytes) == cudaSuccess, "cudaMalloc d_layer_states");

        auto exec_layer_chunk = [&](int layer, int /*c0*/, int n, const uint8_t* in_dev, uint8_t* out_dev,
                                    const float* w_dev, std::string& err) -> bool {
            const size_t bytes = (size_t) n * row_bytes;
            if (cudaMemcpyAsync(out_dev, in_dev, bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = "D2D copy failed";
                return false;
            }
            // Carry causal state from prior chunk into the first row of this chunk, apply per-layer staged weight,
            // layer-dependent scaling + nonlinear SiLU + residual, then record this chunk's last row into layer_state[layer].
            float* state_row = d_layer_states + (size_t) layer * cols;
            basalt::kernels::add_inplace((float*) out_dev, state_row, (int64_t) cols, stream);
            basalt::kernels::add_inplace((float*) out_dev, w_dev, (int64_t) cols, stream);
            if (T <= 256) {
                basalt::kernels::rms_norm_weighted((float*) out_dev, w_dev, (int64_t) n, (int64_t) cols, 1e-5f, stream);
            } else {
                basalt::kernels::scale_inplace((float*) out_dev, (int64_t) n * (int64_t) cols,
                                               0.73f + 0.07f * (float) layer, stream);
            }
            basalt::kernels::silu_inplace((float*) out_dev, (int64_t) n * (int64_t) cols, stream);
            basalt::kernels::add_inplace((float*) out_dev, (const float*) in_dev, (int64_t) n * (int64_t) cols, stream);
            const float* last_row = (const float*) out_dev + (size_t) (n - 1) * cols;
            if (cudaMemcpyAsync(state_row, last_row, row_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = "state D2D failed";
                return false;
            }
            return true;
        };

        // Reference: Chunk-Outer(chunk=256) with all L layers per chunk.
        const auto chunks = layer_outer_chunks(pos0, T, kTau);
        std::vector<float> ref_out((size_t) T * cols, 0.0f);
        {
            check(cudaMemsetAsync(d_layer_states, 0, (size_t) kLayers * row_bytes, stream) == cudaSuccess, "zero states");
            uint8_t* d_a = nullptr;
            uint8_t* d_b = nullptr;
            check(cudaMalloc(&d_a, (size_t) kTau * row_bytes) == cudaSuccess, "ref d_a");
            check(cudaMalloc(&d_b, (size_t) kTau * row_bytes) == cudaSuccess, "ref d_b");
            for (const auto& ch : chunks) {
                const size_t bytes = (size_t) ch.n * row_bytes;
                check(cudaMemcpyAsync(d_a, h_emb.data() + (size_t) ch.c0 * cols, bytes,
                                      cudaMemcpyHostToDevice, stream) == cudaSuccess,
                      "ref embed H2D");
                uint8_t* cur_in = d_a;
                uint8_t* cur_out = d_b;
                for (int l = 0; l < kLayers; ++l) {
                    check(cudaMemcpyAsync(d_layer_w, h_w[(size_t) l].data(), row_bytes,
                                          cudaMemcpyHostToDevice, stream) == cudaSuccess,
                          "ref w H2D");
                    std::string err;
                    check(exec_layer_chunk(l, ch.c0, ch.n, cur_in, cur_out, d_layer_w, err), "ref layer chunk");
                    std::swap(cur_in, cur_out);
                }
                check(cudaMemcpyAsync(ref_out.data() + (size_t) ch.c0 * cols, cur_in, bytes,
                                      cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                      "ref finish D2H");
            }
            check(cudaStreamSynchronize(stream) == cudaSuccess, "ref sync");
            (void) cudaFree(d_a);
            (void) cudaFree(d_b);
        }

        auto run_lo = [&](uint64_t tape_cap, uint8_t* loan, uint64_t loan_bytes,
                          std::vector<float>& out, LayerOuterStats& stats) {
            out.assign((size_t) T * cols, 0.0f);
            check(cudaMemsetAsync(d_layer_states, 0, (size_t) kLayers * row_bytes, stream) == cudaSuccess, "lo zero states");
            int begin_calls = 0;
            int end_calls = 0;
            int staged_layer = -1;
            int last_progress = 0;

            LayerOuterConfig cfg;
            cfg.n_layers = kLayers;
            cfg.n_tokens = T;
            cfg.pos0 = pos0;
            cfg.tau = kTau;
            cfg.row_bytes = row_bytes;
            cfg.vram_loan = loan;
            cfg.vram_loan_bytes = loan_bytes;
            cfg.tape_cap_bytes = tape_cap;
            cfg.stream = stream;

            LayerOuterCallbacks cb;
            cb.embed_chunk = [&](int c0, int n, uint8_t* dst_dev, std::string& err) -> bool {
                if (cudaMemcpyAsync(dst_dev, h_emb.data() + (size_t) c0 * cols, (size_t) n * row_bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    err = "embed H2D failed";
                    return false;
                }
                return true;
            };
            cb.begin_layer = [&](int layer, std::string& err) -> bool {
                ++begin_calls;
                staged_layer = layer;
                if (cudaMemcpyAsync(d_layer_w, h_w[(size_t) layer].data(), row_bytes,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    err = "stage layer w failed";
                    return false;
                }
                return true;
            };
            cb.run_layer_chunk = [&](int layer, int c0, int n, const uint8_t* in_dev, uint8_t* out_dev,
                                     std::string& err) -> bool {
                if (staged_layer != layer) {
                    err = "layer weight not staged";
                    return false;
                }
                return exec_layer_chunk(layer, c0, n, in_dev, out_dev, d_layer_w, err);
            };
            cb.end_layer = [&](int layer, std::string& err) -> bool {
                if (staged_layer != layer) {
                    err = "end_layer mismatch";
                    return false;
                }
                staged_layer = -1;
                ++end_calls;
                return true;
            };
            cb.finish_chunk = [&](int c0, int n, const uint8_t* src_dev, std::string& err) -> bool {
                if (cudaMemcpyAsync(out.data() + (size_t) c0 * cols, src_dev, (size_t) n * row_bytes,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    err = "finish D2H failed";
                    return false;
                }
                return true;
            };
            cb.progress = [&](int done) {
                check(done >= last_progress && done <= T, "progress monotonic");
                last_progress = done;
            };

            std::string err;
            check(run_layer_outer_prefill(cfg, cb, &stats, err), "run_layer_outer_prefill succeeded");
            check(begin_calls == kLayers, "begin_layer called exactly L times");
            check(end_calls == kLayers, "end_layer called exactly L times");
            check(stats.layers_run == kLayers && stats.chunks == (int) chunks.size(), "stats layers & chunks exact");
            check(last_progress == T, "progress reached T");
        };

        // Mode A: VRAM-resident ping-pong tape (512 MiB cap).
        std::vector<float> lo_vram;
        LayerOuterStats st_vram;
        run_lo(512ull << 20, nullptr, 0, lo_vram, st_vram);
        check(!st_vram.spilled_to_host && st_vram.host_spill_bytes == 0, "Mode A stayed in VRAM");
        check(std::memcmp(lo_vram.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0,
              "Mode A VRAM tape == Chunk-Outer 0-ULP");

        // Mode B: Forced pinned-RAM tape spill (64 KiB cap).
        std::vector<float> lo_spill;
        LayerOuterStats st_spill;
        run_lo(64ull << 10, nullptr, 0, lo_spill, st_spill);
        check(st_spill.spilled_to_host && st_spill.host_spill_bytes > 0, "Mode B spilled to host RAM");
        check(std::memcmp(lo_spill.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0,
              "Mode B host spill == Chunk-Outer 0-ULP");
        check(std::memcmp(lo_spill.data(), lo_vram.data(), lo_vram.size() * sizeof(float)) == 0,
              "Mode B host spill == Mode A VRAM tape 0-ULP");

        // Also test caller-supplied vram_loan on T == 512.
        if (T == 512) {
            const uint64_t full = 2ull * (uint64_t) T * (uint64_t) row_bytes;
            uint8_t* loan = nullptr;
            check(cudaMalloc(&loan, (size_t) full) == cudaSuccess, "cudaMalloc vram_loan");
            std::vector<float> lo_loan;
            LayerOuterStats st_loan;
            run_lo(512ull << 20, loan, full, lo_loan, st_loan);
            check(!st_loan.spilled_to_host, "vram_loan stayed in VRAM");
            check(std::memcmp(lo_loan.data(), ref_out.data(), ref_out.size() * sizeof(float)) == 0,
                  "vram_loan == Chunk-Outer 0-ULP");
            (void) cudaFree(loan);
        }

        (void) cudaFree(d_layer_w);
        (void) cudaFree(d_layer_states);
    };

    // Test T in {256, 512, 1024, 4096, 16384} with row_bytes = 4096, plus wide multi-stream row_bytes = 12288,
    // plus unaligned pos0 = 37 (--quick limits T to {256, 512} for racecheck/initcheck instrumentation speed).
    if (quick) {
        for (int T : {256, 512}) run_case(T, 0, 4096);
        run_case(256, 0, 12288);
        run_case(512, 37, 4096);
    } else {
        for (int T : {256, 512, 1024, 4096, 16384}) run_case(T, 0, 4096);
        for (int T : {256, 1024, 4096}) run_case(T, 0, 12288);
        run_case(512, 37, 4096);
    }

    // Cancellation hygiene: stop() mid-layer still calls end_layer cleanly and releases buffers without error.
    {
        int begins = 0, ends = 0, chunks_seen = 0;
        LayerOuterConfig cfg;
        cfg.n_layers = 4;
        cfg.n_tokens = 512;
        cfg.tau = 256;
        cfg.row_bytes = 4096;
        cfg.tape_cap_bytes = 64ull << 10;   // exercise host-spill abort cleanup
        cfg.stream = stream;
        LayerOuterCallbacks cb;
        cb.embed_chunk = [&](int, int, uint8_t* dst, std::string&) {
            return cudaMemsetAsync(dst, 0, 256 * 4096, stream) == cudaSuccess;
        };
        cb.begin_layer = [&](int, std::string&) { ++begins; return true; };
        cb.run_layer_chunk = [&](int, int, int, const uint8_t*, uint8_t* out, std::string&) {
            ++chunks_seen;
            return cudaMemsetAsync(out, 0, 256 * 4096, stream) == cudaSuccess;
        };
        cb.end_layer = [&](int, std::string&) { ++ends; return true; };
        cb.stop = [&]() { return chunks_seen >= 1; };
        LayerOuterStats st;
        std::string err;
        check(!run_layer_outer_prefill(cfg, cb, &st, err) && !err.empty(), "cancelled prefill returns false");
        check(begins == 1 && ends == 1, "end_layer invoked symmetrically on mid-layer stop()");
    }

    (void) cudaStreamDestroy(stream);
}

void test_expert_tier_preload_modes() {
    using namespace basalt::core;
    using namespace basalt::kernels::cpu;
    constexpr int kL = 2, kE = 8, kH = 256, kF = 128;
    NativeFmt nf;
    std::string err;
    check(native_fmt(kNativeTypeNvfp4Split, kNativeTypeNvfp4Split, kH, kF, nf, err), "preload test: Type-47 native_fmt");
    const uint64_t bsz = nf.bytes;
    const uint64_t total_bytes = (uint64_t) kL * (uint64_t) kE * bsz;
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "basalt_e2a_preload_mode.bin";
    std::vector<uint8_t> raw((size_t) total_bytes, 0);
    std::mt19937 rng(777);
    for (int l = 0; l < kL; ++l) {
        for (int e = 0; e < kE; ++e) {
            uint8_t* dst = raw.data() + ((size_t) l * kE + (size_t) e) * bsz;
            for (size_t i = 0; i < bsz - 16; ++i) dst[i] = (uint8_t) (rng() & 0x3Fu);
            const float ws2[4] = {0.25f + 0.05f * (float) e, 0.25f, 0.25f, 0.0f};
            std::memcpy(dst + bsz - 16, ws2, 16);
        }
    }
    {
        std::FILE* fp = std::fopen(tmp.string().c_str(), "wb");
        check(fp && std::fwrite(raw.data(), 1, raw.size(), fp) == raw.size(), "preload test: write fixture");
        if (fp) std::fclose(fp);
    }
    std::vector<float> x((size_t) kH);
    for (int i = 0; i < kH; ++i) x[(size_t) i] = 0.01f * (float) ((i % 17) - 8);

    auto run_mode = [&](uint8_t preload_mode, int diag_vram, int diag_ram,
                        uint64_t& host_plan_bytes, uint64_t& file_tier_bytes,
                        std::vector<float>& out_y, int& out_file_homes) {
        const int fd = basalt::platform::open_fd_utf8(tmp.string());
        check(fd >= 0, "preload test: open fixture");
        ExpertTierSpec sp;
        sp.area = "basalt test";
        sp.name = "preload-test";
        sp.n_layers = kL;
        sp.n_expert = kE;
        sp.top_k = 2;
        sp.n_embd = kH;
        sp.n_ff = kF;
        sp.path = tmp.string();
        sp.fd = fd;
        sp.range.path = tmp.string();
        sp.range.offset = 0;
        sp.range.bytes = total_bytes;
        sp.diag_tier_vram = diag_vram;
        sp.diag_tier_ram = diag_ram;
        sp.keep_homes = true;
        sp.preload_mode = preload_mode;
        sp.supports_lazy_ram = true;
        for (int l = 0; l < kL; ++l) {
            ExpertTierSpec::Layer ly;
            ly.gu_type = kNativeTypeNvfp4Split;
            ly.d_type = kNativeTypeNvfp4Split;
            ly.offset = (uint64_t) l * (uint64_t) kE * bsz;
            ly.blob_bytes = bsz;
            sp.layers.push_back(ly);
        }
        auto tier = std::make_unique<ExpertTier>(sp);
        LoadPlan plan;
        ExpertTier::Reserve res;
        std::string e2;
        check(tier->open(res, nullptr, plan, e2), ("preload test open: " + e2).c_str());
        out_file_homes = tier->file_homes();
        host_plan_bytes = 0;
        file_tier_bytes = 0;
        const int file_start = tier->main_card_homes() + tier->ram_homes();
        for (const LoadItem& it : plan.items()) {
            if (it.host) host_plan_bytes += it.bytes;
            for (int l = 0; l < kL; ++l) {
                const uint64_t f_lo = (uint64_t) l * (uint64_t) kE * bsz + (uint64_t) file_start * bsz;
                const uint64_t f_hi = (uint64_t) (l + 1) * (uint64_t) kE * bsz;
                if (it.off < f_hi && it.off + it.bytes > f_lo) file_tier_bytes += it.bytes;
            }
        }
        Loader ld;
        check(ld.run(plan, e2) && tier->attach(e2), ("preload test load/attach: " + e2).c_str());
        // Verify host_backing_blob() and host_blob() work under both eager and lazy preload on homes_.file == 0!
        const uint8_t* hb = tier->host_backing_blob(0, kE - 1);
        const uint8_t* hb2 = tier->host_blob(0, kE - 1);
        const uint8_t* ref_raw = raw.data() + (size_t) (kE - 1) * (size_t) bsz;
        check(hb != nullptr && std::memcmp(hb, ref_raw, (size_t) bsz) == 0,
              "host_backing_blob returns exact bytes under eager and lazy preload");
        check(hb2 != nullptr && std::memcmp(hb2, ref_raw, (size_t) bsz) == 0,
              "host_blob returns exact bytes under eager and lazy preload (gemma4/glm5next lazy RAM)");
        // Run CPU lookup + compute on an off-card expert (e = kE - 1) and compare bit-exact output.
        tier->begin_token(1);
        const int32_t ids[2] = {kE - 2, kE - 1};
        ExpertTier::Lookup lk;
        check(tier->lookup(0, ids, 2, lk, e2), ("preload test lookup: " + e2).c_str());
        out_y.assign((size_t) 2 * (size_t) kH, 0.0f);
        tier->start_cpu(0, x.data(), lk, out_y.data(), false);
        tier->finish_cpu();
        check(tier->run_reading_cpu(0, x.data(), lk, nullptr, nullptr, nullptr, out_y.data(), e2),
              ("preload test run_reading_cpu: " + e2).c_str());
        tier.reset();
        basalt::platform::close_fd(fd);
    };

    uint64_t h_on = 0, f_on = 0, h_off = 0, f_off = 0, h_auto3 = 0, f_auto3 = 0;
    int fh_on = 0, fh_off = 0, fh_auto3 = 0;
    std::vector<float> y_on, y_off, y_auto3;
    // 2-tier (diag_vram=2, diag_ram=6 -> homes_.file == 0): preload=on == preload=off at 0-ULP!
    run_mode(1, 2, 6, h_on, f_on, y_on, fh_on);
    run_mode(2, 2, 6, h_off, f_off, y_off, fh_off);
    check(fh_on == 0 && fh_off == 0, "preload 2-tier has 0 file homes");
    check(h_on == (uint64_t) kL * 6ull * bsz, "preload=on enqueues all RAM-homed experts");
    check(h_off == 0, "preload=off enqueues 0 host RAM preload items");
    check(y_on.size() == y_off.size() && std::memcmp(y_on.data(), y_off.data(), y_on.size() * sizeof(float)) == 0,
          "preload=on == preload=off 0-ULP bit-exact CPU output");
    // 3-tier (diag_vram=2, diag_ram=2 -> homes_.file == 4): preload=auto leaves homes_.file lazy (0 file-tier init reads)!
    run_mode(0, 2, 2, h_auto3, f_auto3, y_auto3, fh_auto3);
    check(fh_auto3 == 4, "3-tier auto has 4 file homes/layer");
    check(f_auto3 == 0, "3-tier auto leaves homes_.file lazy with 0 file-tier init reads");
    check(y_auto3.size() == y_on.size() && std::memcmp(y_auto3.data(), y_on.data(), y_on.size() * sizeof(float)) == 0,
          "3-tier auto lazy demand read == 2-tier preload=on 0-ULP bit-exact");

    // Regression 1 (Tech-1/Tech-2 CRITICAL-1): compact v8 per-expert RAM tier ignores lazy --preload-mode off cleanly.
    {
        const int fd = basalt::platform::open_fd_utf8(tmp.string());
        check(fd >= 0, "compact v8 preload test: open fixture");
        ExpertTierSpec sp;
        sp.area = "basalt test"; sp.name = "compact-v8-preload";
        sp.n_layers = kL; sp.n_expert = kE; sp.top_k = 2; sp.n_embd = kH; sp.n_ff = kF;
        sp.path = tmp.string(); sp.fd = fd; sp.range.path = tmp.string(); sp.range.offset = 0; sp.range.bytes = total_bytes;
        sp.diag_tier_vram = 2; sp.diag_tier_ram = 6; sp.keep_homes = true;
        sp.preload_mode = 2; sp.supports_lazy_ram = true;
        for (int l = 0; l < kL; ++l) {
            ExpertTierSpec::Layer ly;
            ly.gu_type = kNativeTypeNvfp4Split; ly.d_type = kNativeTypeNvfp4Split;
            ly.offset = (uint64_t) l * (uint64_t) kE * bsz; ly.blob_bytes = bsz;
            ly.expert_gu_type.assign(kE, kNativeTypeNvfp4Split);
            ly.expert_up_type.assign(kE, kNativeTypeNvfp4Split);
            ly.expert_d_type.assign(kE, kNativeTypeNvfp4Split);
            ly.expert_bytes.assign(kE, bsz);
            ly.expert_offset.resize(kE);
            for (int e = 0; e < kE; ++e) ly.expert_offset[(size_t) e] = (uint64_t) e * bsz;
            sp.layers.push_back(ly);
        }
        auto tier = std::make_unique<ExpertTier>(sp);
        LoadPlan plan; ExpertTier::Reserve res; std::string e2;
        check(tier->open(res, nullptr, plan, e2), ("compact v8 open: " + e2).c_str());
        check(tier->ram_preloaded(), "compact v8 ignores lazy preload_mode=2 to avoid compact-span overflow");
        Loader ld;
        check(ld.run(plan, e2) && tier->attach(e2), ("compact v8 load/attach: " + e2).c_str());
        tier->begin_token(1);
        const int32_t ids[2] = {kE - 2, kE - 1};
        ExpertTier::Lookup lk;
        check(tier->lookup(0, ids, 2, lk, e2), ("compact v8 lookup: " + e2).c_str());
        std::vector<float> y_v8((size_t) 2 * (size_t) kH, 0.0f);
        tier->start_cpu(0, x.data(), lk, y_v8.data(), false);
        tier->finish_cpu();
        check(std::memcmp(y_v8.data(), y_on.data(), y_on.size() * sizeof(float)) == 0,
              "compact v8 preload_mode=2 output matches 0-ULP");
        tier.reset();
        basalt::platform::close_fd(fd);
    }

    // Regression 2 (Tech-1/Tech-2 CRITICAL-2): sparse_down=true under lazy preload_mode=2 skips permutation cleanly.
    {
        NativeFmt mf;
        std::string e2;
        constexpr int kMH = 256, kMF = 128;
        check(native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, kMH, kMF, mf, e2),
              "sparse_down test: MXFP4 native_fmt");
        native_fmt_gateless(mf, 1.0f);
        const uint64_t m_bsz = mf.bytes;
        const uint64_t m_tot = (uint64_t) kL * (uint64_t) kE * m_bsz;
        const std::filesystem::path mtmp = std::filesystem::temp_directory_path() / "basalt_e2a_sparse_down.bin";
        std::vector<uint8_t> mraw((size_t) m_tot, 0x22u);
        {
            std::FILE* fp = std::fopen(mtmp.string().c_str(), "wb");
            check(fp && std::fwrite(mraw.data(), 1, mraw.size(), fp) == mraw.size(), "sparse_down: write fixture");
            if (fp) std::fclose(fp);
        }
        const int fd = basalt::platform::open_fd_utf8(mtmp.string());
        check(fd >= 0, "sparse_down: open fixture");
        ExpertTierSpec sp;
        sp.area = "basalt test"; sp.name = "sparse-down-lazy";
        sp.n_layers = kL; sp.n_expert = kE; sp.top_k = 2; sp.n_embd = kMH; sp.n_ff = kMF;
        sp.path = mtmp.string(); sp.fd = fd; sp.range.path = mtmp.string(); sp.range.offset = 0; sp.range.bytes = m_tot;
        sp.diag_tier_vram = 2; sp.diag_tier_ram = kE; sp.keep_homes = false;
        sp.sparse_down = true; sp.preload_mode = 2; sp.supports_lazy_ram = true;
        for (int l = 0; l < kL; ++l) {
            ExpertTierSpec::Layer ly;
            ly.gu_type = GGML_TYPE_MXFP4; ly.d_type = GGML_TYPE_MXFP4;
            ly.offset = (uint64_t) l * (uint64_t) kE * m_bsz; ly.blob_bytes = m_bsz; ly.relu2 = 1.0f;
            sp.layers.push_back(ly);
        }
        auto tier = std::make_unique<ExpertTier>(sp);
        LoadPlan plan; ExpertTier::Reserve res;
        check(tier->open(res, nullptr, plan, e2), ("sparse_down lazy open: " + e2).c_str());
        check(!tier->ram_preloaded(), "sparse_down lazy tier is lazy when preload_mode=2");
        Loader ld;
        check(ld.run(plan, e2) && tier->attach(e2), ("sparse_down lazy attach (no -1 underflow): " + e2).c_str());
        check(!tier->fmt(0).sparse_down, "init_sparse_down skipped safely under lazy preload");
        tier.reset();
        basalt::platform::close_fd(fd);
        std::error_code ec2;
        std::filesystem::remove(mtmp, ec2);
    }

    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

void test_platform_numa_smoke() {
    using namespace basalt::platform;
    check(pci_device_numa_node(nullptr) == -1, "numa nullptr returns -1");
    check(pci_device_numa_node("") == -1, "numa empty returns -1");
    check(pci_device_numa_node("invalid/../path") == -1, "numa traversal rejected");
    check(!bind_numa_memory(nullptr, 0, -1), "bind_numa_memory null/invalid returns false");
    uint64_t dummy = 0;
    check(!bind_numa_memory(&dummy, sizeof(dummy), -1), "bind_numa_memory negative node returns false");
    check(!bind_numa_memory(&dummy, sizeof(dummy), 64), "bind_numa_memory node >= 64 returns false");
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool quick = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    const bool gpu = has_cuda_device();
    test_cli_flags();
    test_platform_numa_smoke();
    test_loader_coalescing(gpu);
    if (gpu) {
        test_layer_outer_prefill(quick);
        test_expert_tier_preload_modes();
    } else {
        std::printf("loader_coalesce_preload_test: no CUDA device, skipping GPU layer-outer checks\n");
        return g_fails ? 1 : 77;
    }
    std::printf("loader_coalesce_preload_test: %s\n", g_fails ? "FAIL" : "ok");
    return g_fails ? 1 : 0;
}
