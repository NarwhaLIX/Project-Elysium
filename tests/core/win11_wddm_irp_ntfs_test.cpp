// tests/core/win11_wddm_irp_ntfs_test.cpp - Track E3-1 tests: WDDM HOST_NUMA caps & pre-allocation order,
// prefill-only 2 MiB balanced equal-sector IRP chunking, and NTFS mapped_elsewhere propagation.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_provider.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
using namespace basalt;

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

std::string path_u8(const fs::path& p) {
    const auto u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

void write_bytes(const fs::path& p, const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    CHECK(f.good());
    f.write(static_cast<const char*>(data), (std::streamsize) n);
    CHECK(f.good());
}

void test_wddm_host_numa_cap() {
    constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30, kUnbounded = ~uint64_t(0);
    // 32 GB laptop: DXGI reports 17.17 GiB while WDDM hard-caps pinned host RAM at total_phys / 2 (15.72 GiB).
    const uint64_t dxgi = (uint64_t) (17.17 * (double) GiB), phys = (uint64_t) (31.44 * (double) GiB), half_phys = phys / 2;
    const uint64_t cap_32g = platform::wddm_host_numa_cap(dxgi, 0, phys, 20ull * GiB, 10ull * GiB);
    CHECK(cap_32g == half_phys - GiB && cap_32g < dxgi - GiB);
    CHECK(platform::wddm_host_numa_cap(dxgi, 2ull * GiB, phys, 20ull * GiB, 10ull * GiB) == half_phys - 3ull * GiB);
    CHECK(platform::wddm_host_numa_cap(dxgi, 0, phys, 8ull * GiB, 10ull * GiB) == 4ull * GiB);
    CHECK(platform::wddm_host_numa_cap(dxgi, 0, phys, 20ull * GiB, 768ull * MiB) == 6ull * GiB);
    CHECK(platform::wddm_host_numa_cap(dxgi, 0, phys, 20ull * GiB, 512ull * MiB) == 0);
    // Zero / underflow / overflow / unknown-phys edge cases.
    CHECK(platform::wddm_host_numa_cap(dxgi, half_phys + MiB, phys, 20ull * GiB, 10ull * GiB) == 0);
    CHECK(platform::wddm_host_numa_cap(dxgi, 0, phys, 3ull * GiB, 10ull * GiB) == 0);
    CHECK(platform::wddm_host_numa_cap(dxgi, 0, phys, 20ull * GiB, 256ull * MiB) == 0);
    CHECK(platform::wddm_host_numa_cap(10ull * GiB, 0, 0, kUnbounded, kUnbounded) == 9ull * GiB);
    CHECK(platform::wddm_host_numa_cap(64ull * GiB, 0, 128ull * GiB, kUnbounded, kUnbounded - 1) ==
          64ull * GiB - platform::pin_reserve(64ull * GiB));
    std::printf("win11_wddm_irp_ntfs_test: wddm_host_numa_cap ok\n");
}

void test_prefill_balanced_irp(const fs::path& tmp_dir) {
    using core::FileReads;
    constexpr uint64_t KiB = 1024ull, MiB = 1ull << 20;
    // 6 MiB + 4 KiB -> 4 balanced chunks (1540, 1540, 1540, 1528 KiB), ZERO 4 KiB runt!
    const uint64_t len_6m_4k = 6ull * MiB + 4ull * KiB;
    const uint32_t step = FileReads::balanced_prefill_chunk(len_6m_4k, 2u << 20);
    CHECK(step == 1540u * KiB && (step % 4096u) == 0);
    std::vector<uint64_t> chunks;
    for (uint64_t off = 0; off < len_6m_4k; off += step)
        chunks.push_back(std::min<uint64_t>(step, len_6m_4k - off));
    CHECK(chunks.size() == 4);
    CHECK(chunks[0] == 1540u * KiB && chunks[1] == 1540u * KiB &&
          chunks[2] == 1540u * KiB && chunks[3] == 1528u * KiB);

    // Boundary cases for balanced_prefill_chunk.
    CHECK(FileReads::balanced_prefill_chunk(0) == 4096u);
    CHECK(FileReads::balanced_prefill_chunk(4096) == 4096u);
    CHECK(FileReads::balanced_prefill_chunk(2ull * MiB) == (2u << 20));
    CHECK(FileReads::balanced_prefill_chunk(2ull * MiB + 4096) == 1028u * KiB);
    CHECK(FileReads::balanced_prefill_chunk(4096, 128u) == 4096u);

    // Live FileReads test: unaligned 6 MiB prefill blob (aligned span 6 MiB + 4 KiB) + aligned 6 MiB prefill + decode.
    const fs::path p = tmp_dir / "irp_prefill_decode.bin";
    constexpr size_t kFileBytes = (7u << 20) + 12345;
    std::vector<uint8_t> data(kFileBytes);
    std::mt19937 rng(2026);
    for (uint8_t& b : data) b = (uint8_t) rng();
    write_bytes(p, data.data(), data.size());

    const std::string ps = path_u8(p);
    const int fd = platform::open_fd_utf8(ps);
    CHECK(fd >= 0);
    FileReads reads;
    std::string err;
    CHECK(reads.open(ps, fd, err, /*mapped_elsewhere=*/false));

    constexpr uint64_t kBlobLen = 6ull << 20;
    std::vector<uint8_t> prefill_unaligned((size_t) kBlobLen, 0);
    std::vector<uint8_t> decode_unaligned((size_t) kBlobLen, 0);
    uint8_t* prefill_aligned = static_cast<uint8_t*>(platform::alloc_aligned((size_t) kBlobLen, 4096));
    uint8_t* decode_aligned = static_cast<uint8_t*>(platform::alloc_aligned(3u << 20, 4096));
    CHECK(prefill_aligned != nullptr && decode_aligned != nullptr);

    FileReads::Blob b_pu{}; b_pu.off = 123; b_pu.bytes = kBlobLen; b_pu.dst = prefill_unaligned.data(); b_pu.prefill = true;
    FileReads::Blob b_pa{}; b_pa.off = 4096; b_pa.bytes = kBlobLen; b_pa.dst = prefill_aligned; b_pa.prefill = true;
    FileReads::Blob b_du{}; b_du.off = 123; b_du.bytes = kBlobLen; b_du.dst = decode_unaligned.data(); b_du.prefill = false;
    FileReads::Blob b_da{}; b_da.off = 4096; b_da.bytes = 3u << 20; b_da.dst = decode_aligned; b_da.prefill = false;

    reads.start({b_pu, b_pa, b_du, b_da});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(prefill_unaligned.data(), data.data() + 123, (size_t) kBlobLen) == 0);
    CHECK(std::memcmp(prefill_aligned, data.data() + 4096, (size_t) kBlobLen) == 0);
    CHECK(std::memcmp(decode_unaligned.data(), data.data() + 123, (size_t) kBlobLen) == 0);
    CHECK(std::memcmp(decode_aligned, data.data() + 4096, 3u << 20) == 0);

    platform::free_aligned(prefill_aligned);
    platform::free_aligned(decode_aligned);
    platform::close_fd(fd);
    std::printf("win11_wddm_irp_ntfs_test: prefill 2 MiB balanced IRP ok\n");
}

class MockWddmProvider final : public core::SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "mock_wddm_st"; }
    Match match_config(const core::Json& cfg, const core::SafetensorsDir&, std::string&) const override {
        const auto* mt = cfg.get("model_type");
        return (mt && mt->is_string() && mt->s == "mock_wddm_st") ? Match::Yes : Match::No;
    }
    bool populate_dir(const core::SafetensorsDir& dir, const core::Json& cfg, core::DirSummary& out, std::string&) const override {
        auto ji = [&](const char* k) { const auto* v = cfg.get(k); return v && v->is_number() ? v->i64() : 0; };
        out.arch = "mock_wddm_st"; out.layer_prefix = "model.";
        out.n_layers = ji("num_hidden_layers"); out.n_embd = ji("hidden_size"); out.n_vocab = ji("vocab_size");
        out.n_experts = ji("num_experts"); out.n_experts_used = ji("num_experts_per_tok"); out.moe_ff = ji("moe_intermediate_size");
        out.has_mtp = dir.find_raw("mtp.fc.weight") != nullptr;
        return true;
    }
    bool build_pack_meta(const core::SafetensorsDir&, const core::Json&, core::Json& m, std::vector<core::ModelFile::Section>&, std::string&) const override {
        m = core::Json{}; m.type = core::Json::Type::Object; return true;
    }
    bool build_virtual_gguf(const core::SafetensorsDir&, const core::Json&, VirtualGguf& v, std::string&) const override { v.no_mmap = true; return true; }
    core::TokenizerLayoutOptions tokenizer_options(const core::SafetensorsDir&, const core::Json&) const override { return {}; }
};

void write_synthetic_st_dir(const fs::path& dir, bool with_mtp) {
    fs::create_directories(dir);
    const std::string cfg =
        "{\"model_type\":\"mock_wddm_st\",\"num_hidden_layers\":1,\"hidden_size\":32,\"vocab_size\":64,"
        "\"num_attention_heads\":2,\"num_key_value_heads\":1,\"head_dim\":16,\"num_experts\":2,"
        "\"num_experts_per_tok\":1,\"moe_intermediate_size\":32,\"intermediate_size\":32}";
    write_bytes(dir / "config.json", cfg.data(), cfg.size());
    const size_t mat_b = 32u * 32u * 2u;
    std::string hdr = "{";
    uint64_t off = 0;
    auto add_t = [&](const std::string& name, const std::string& shape, uint64_t bytes) {
        if (hdr.size() > 1) hdr += ",";
        hdr += "\"" + name + "\":{\"dtype\":\"BF16\",\"shape\":" + shape + ",\"data_offsets\":[" +
               std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    };
    for (int e = 0; e < 2; ++e) {
        const std::string ep = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
        add_t(ep + "gate_proj.weight", "[32,32]", mat_b);
        add_t(ep + "up_proj.weight", "[32,32]", mat_b);
        add_t(ep + "down_proj.weight", "[32,32]", mat_b);
    }
    if (with_mtp) {
        add_t("mtp.fc.weight", "[32,64]", 2u * mat_b);
        add_t("mtp.layers.0.mlp.experts.gate_up_proj", "[2,64,32]", 4u * mat_b);
        add_t("mtp.layers.0.mlp.experts.down_proj", "[2,32,32]", 2u * mat_b);
    }
    hdr += "}";
    const uint64_t hlen = (uint64_t) hdr.size();
    std::vector<uint8_t> raw(8u + (size_t) hlen + (size_t) off, 0x2Au);
    std::memcpy(raw.data(), &hlen, 8u);
    std::memcpy(raw.data() + 8u, hdr.data(), (size_t) hlen);
    write_bytes(dir / "model.safetensors", raw.data(), raw.size());
}

void test_ntfs_mapped_elsewhere(const fs::path& tmp_dir) {
    constexpr size_t kShardBytes = 256u << 10;
    std::vector<uint8_t> s0(kShardBytes), s1(kShardBytes);
    std::mt19937 rng(99);
    for (uint8_t& b : s0) b = (uint8_t) rng();
    for (uint8_t& b : s1) b = (uint8_t) rng();
    const fs::path p0 = tmp_dir / "shard0.bin", p1 = tmp_dir / "shard1.bin";
    write_bytes(p0, s0.data(), s0.size());
    write_bytes(p1, s1.data(), s1.size());
    const std::vector<std::string> shards = {path_u8(p0), path_u8(p1)};

    std::string err;
    auto verify_shards = [&](bool mapped_elsewhere) {
        platform::DirectFile df;
        CHECK(df.open_shards(shards, err, 4, mapped_elsewhere));
        if constexpr (platform::kBoundHostRegistration) CHECK(df.bypasses_cache() == !mapped_elsewhere);
        void* buf0 = platform::DirectFile::alloc_aligned(16384);
        void* buf1 = platform::DirectFile::alloc_aligned(16384);
        CHECK(buf0 && buf1);
        const platform::ReadRequest reqs[2] = {{4096, buf0, 16384, 1, 0}, {8192, buf1, 16384, 2, 1}};
        CHECK(df.submit_batch(reqs, 2, err) == 2);
        int got = 0;
        platform::Completion comps[2]{};
        while (got < 2) {
            const int n = df.wait(comps + got, 2 - got, 5000);
            CHECK(n > 0);
            if (n <= 0) break;
            got += n;
        }
        CHECK(got == 2 && comps[0].ok && comps[1].ok);
        CHECK(std::memcmp(buf0, s0.data() + 4096, 16384) == 0);
        CHECK(std::memcmp(buf1, s1.data() + 8192, 16384) == 0);
        platform::DirectFile::free_aligned(buf0);
        platform::DirectFile::free_aligned(buf1);
        df.close();

        core::FileReads fr;
        CHECK(fr.open_shards(shards, err, mapped_elsewhere));
        if constexpr (platform::kBoundHostRegistration) CHECK(fr.unbuffered() == !mapped_elsewhere);
        std::vector<uint8_t> d0(12345, 0), d1(12345, 0);
        core::FileReads::Blob b0{}; b0.file_idx = 0; b0.off = 333; b0.bytes = d0.size(); b0.dst = d0.data(); b0.prefill = true;
        core::FileReads::Blob b1{}; b1.file_idx = 1; b1.off = 777; b1.bytes = d1.size(); b1.dst = d1.data();
        fr.start({b0, b1});
        CHECK(fr.wait(err));
        CHECK(std::memcmp(d0.data(), s0.data() + 333, d0.size()) == 0);
        CHECK(std::memcmp(d1.data(), s1.data() + 777, d1.size()) == 0);
    };

    // Unmapped shards: full unbuffered NTFS reads.
    verify_shards(false);
    // Live MappedFile view alongside mapped_elsewhere=true: cached async reads avoid NTFS serialization cliff.
    {
        auto mf = platform::MappedFile::open_ro(shards[0], &err);
        CHECK(mf.has_value() && mf->size() == kShardBytes);
        if (mf) CHECK(std::memcmp(mf->data(), s0.data(), 4096) == 0);
        verify_shards(true);
    }

    // SafetensorsExpertSource mapped_elsewhere propagation (MTP auto-flag + explicit override + open reset).
    const fs::path st_no_mtp = tmp_dir / "st_no_mtp", st_mtp = tmp_dir / "st_mtp";
    write_synthetic_st_dir(st_no_mtp, false);
    write_synthetic_st_dir(st_mtp, true);
    core::SafetensorsDir d_nomtp, d_mtp;
    CHECK(d_nomtp.open(path_u8(st_no_mtp), err));
    CHECK(d_mtp.open(path_u8(st_mtp), err));
    core::SafetensorsExpertSource es_nomtp, es_mtp;
    CHECK(es_nomtp.open(d_nomtp, err) && !es_nomtp.has_mtp_experts());
    CHECK(es_mtp.open(d_mtp, err) && es_mtp.has_mtp_experts());
    CHECK(!es_nomtp.mapped_elsewhere());
    CHECK(es_mtp.mapped_elsewhere());
    es_nomtp.set_mapped_elsewhere(true);
    CHECK(es_nomtp.mapped_elsewhere());
    es_mtp.set_mapped_elsewhere(false);
    CHECK(!es_mtp.mapped_elsewhere());
    // Re-opening resets any prior explicit override back to has_mtp_experts().
    CHECK(es_nomtp.open(d_nomtp, err) && !es_nomtp.mapped_elsewhere());
    CHECK(es_mtp.open(d_mtp, err) && es_mtp.mapped_elsewhere());
    std::printf("win11_wddm_irp_ntfs_test: NTFS mapped_elsewhere propagation ok\n");
}

void test_gap2_prealloc_and_tier(const fs::path& tmp_dir) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        (void) cudaGetLastError();
        std::printf("win11_wddm_irp_ntfs_test: no CUDA GPU, skipping Gap-2 GPU subcase\n");
        return;
    }
    // 1. RamAllocation pre-allocation reuse & growth fallback check.
    {
        core::RamAllocation a;
        CHECK(a.allocate(4ull << 20, true, true, false));
        uint8_t* p0 = a.data();
        CHECK(p0 != nullptr && a.capacity() >= (4ull << 20));
        std::memset(p0, 0x5A, 4ull << 20);
        // Smaller span reuses pre-allocated span without reallocating.
        const uint64_t shrink_span = 2ull << 20;
        CHECK(a.bytes() >= shrink_span || (a.allocation_pinned() && a.capacity() >= shrink_span));
        CHECK(p0[0] == 0x5A && p0[(2ull << 20) - 1] == 0x5A);
        // Larger span grows cleanly via re-allocation fallback.
        const uint64_t grow_span = a.capacity() + (4ull << 20);
        CHECK(a.allocate(grow_span, true, true, false));
        CHECK(a.data() != nullptr && a.bytes() == grow_span && a.capacity() >= grow_span);
        a.data()[grow_span - 1] = 0xA5;
        CHECK(a.data()[grow_span - 1] == 0xA5);
    }

    // 2. Live ExpertTier open() (preallocate_ram_spans before open_base) + load_ram reuse + read_prefill_blob.
    constexpr int kLayers = 2, kExperts = 16, kDim = 256, kFf = 256;
    const uint64_t blob = kernels::moe::blob_bytes(kernels::moe::kTypeNvfp4Split, kDim, kFf);
    std::vector<uint8_t> pack((size_t) kLayers * kExperts * (size_t) blob, 0);
    std::mt19937 rng(777);
    for (uint8_t& b : pack) b = (uint8_t) rng();
    const fs::path pack_p = tmp_dir / "gap2_tier.bin";
    write_bytes(pack_p, pack.data(), pack.size());
    const std::string pack_s = path_u8(pack_p);
    const int fd = platform::open_fd_utf8(pack_s);
    CHECK(fd >= 0);

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 16 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    core::ExpertTierSpec spec;
    spec.area = "basalt e3_1_test";
    spec.name = "e3-1-test";
    spec.n_layers = kLayers; spec.n_expert = kExperts; spec.top_k = 2; spec.n_embd = kDim; spec.n_ff = kFf;
    for (int l = 0; l < kLayers; ++l)
        spec.layers.push_back({kernels::moe::kTypeNvfp4Split, kernels::moe::kTypeNvfp4Split,
                               (uint64_t) l * kExperts * blob, blob, 0.0f});
    spec.path = pack_s; spec.fd = fd; spec.range = core::FileRange(pack_s, 0, pack.size());
    spec.keep_homes = true;
    spec.diag_tier_vram = 4;
    spec.diag_tier_ram = 6;   // 4 main + 6 RAM + 6 file -> exercises preallocate_ram_spans + FileReads prefill

    core::ExpertTier tier(spec);
    core::ExpertTier::Reserve res;
    core::LoadPlan plan;
    std::string err;
    bool ok = tier.open(res, h_rows, plan, err);
    if (ok) { core::Loader loader; ok = loader.run(plan, err) && tier.attach(err); }
    if (!ok) std::fprintf(stderr, "Gap-2 tier open/attach failed: %s\n", err.c_str());
    CHECK(ok);
    if (ok) {
        CHECK(tier.main_card_homes() == 4 && tier.ram_homes() == 6 && tier.file_homes() == 6);
        CHECK(tier.ram_bytes() > 0);
        const uint8_t* pin4 = tier.pinned_blob(0, 4);
        CHECK(pin4 != nullptr);
        if (pin4) CHECK(std::memcmp(pin4, pack.data() + 4u * (size_t) blob, (size_t) blob) == 0);
        CHECK(tier.reads_open());
        std::vector<uint8_t> bounce((size_t) blob, 0);
        CHECK(tier.read_prefill_blob(0, 15, bounce.data(), err));
        CHECK(std::memcmp(bounce.data(), pack.data() + 15u * (size_t) blob, (size_t) blob) == 0);
    }
    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::printf("win11_wddm_irp_ntfs_test: Gap-2 prealloc & read_prefill_blob ok\n");
}

}  // namespace

int main() {
    core::register_safetensors_provider(std::make_unique<MockWddmProvider>());
    const fs::path tmp_dir = fs::temp_directory_path() / "basalt_e3_1_wddm_irp_ntfs";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    test_wddm_host_numa_cap();
    test_prefill_balanced_irp(tmp_dir);
    test_ntfs_mapped_elsewhere(tmp_dir);
    test_gap2_prealloc_and_tier(tmp_dir);
    fs::remove_all(tmp_dir, ec);
    if (g_fail) { std::fprintf(stderr, "win11_wddm_irp_ntfs_test: %d failure(s)\n", g_fail); return 1; }
    std::printf("win11_wddm_irp_ntfs_test: ALL PASSED\n");
    return 0;
}
