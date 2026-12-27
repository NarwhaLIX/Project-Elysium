// tests/core/expert_tier_alias_test.cpp - ExpertTier Type-47 (NVFP4_SPLIT) open/CPU dispatch and homes_.main > 0
// zero-remap compute-buffer aliasing across both ext_ and segmented cache_ tail paths over multi-turn prefill/decode.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/expert_tier_alias.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

struct Lcg {
    uint64_t s;
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t) (s >> 33);
    }
};

constexpr int kLayers = 4, kExperts = 32, kDim = 256, kFf = 256;

bool load_tier(core::ExpertTier& tier, core::LoadPlan& plan, std::string& err) {
    core::Loader loader;
    return loader.run(plan, err) && tier.attach(err);
}

bool verify_gpu_blobs(const core::ExpertTier& tier, const std::vector<uint8_t>& pack, uint64_t blob, int& count) {
    count = 0;
    std::vector<uint8_t> back((size_t) blob);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const core::ExpertTier::Source src = tier.locate(l, e);
            if (!src.dev) continue;
            if (cudaMemcpy(back.data(), src.dev, (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            const uint8_t* want = pack.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob;
            if (std::memcmp(back.data(), want, (size_t) blob) != 0) return false;
            ++count;
        }
    }
    return true;
}

bool verify_no_stale_slots(const core::ExpertTier& tier, int64_t max_valid_slot) {
    const auto& res = tier.residency_table();
    for (int32_t s : res)
        if (s >= max_valid_slot) return false;
    return true;
}

std::vector<uint8_t> make_type47_pack(uint64_t blob) {
    const size_t pc = (size_t) kDim * (size_t) kFf / 2, ps = pc / 8;
    std::vector<uint8_t> data((size_t) kLayers * kExperts * (size_t) blob, 0);
    Lcg r{0xE2A1Aull};
    static constexpr uint8_t kSc[] = {0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0, 0x05, 0x85};
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            uint8_t* dst = data.data() + ((size_t) l * kExperts + (size_t) e) * (size_t) blob;
            for (size_t i = 0; i < 3 * pc; ++i) dst[i] = (uint8_t) (r.next() & 0xFFu);
            for (size_t i = 0; i < 3 * ps; ++i) dst[3 * pc + i] = kSc[r.next() % (sizeof(kSc) / sizeof(kSc[0]))];
            const float tail[4] = {0.1f + 0.01f * (float) (e & 7), 0.1f, 0.05f, 0.0f};
            std::memcpy(dst + 3 * pc + 3 * ps, tail, sizeof(tail));
        }
    }
    return data;
}

core::ExpertTierSpec base_spec(const std::string& path, int fd, uint64_t file_bytes, uint64_t blob) {
    core::ExpertTierSpec s;
    s.area = "basalt alias_test";
    s.name = "alias-test";
    s.n_layers = kLayers;
    s.n_expert = kExperts;
    s.top_k = 2;
    s.n_embd = kDim;
    s.n_ff = kFf;
    for (int l = 0; l < kLayers; ++l)
        s.layers.push_back({kernels::moe::kTypeNvfp4Split, kernels::moe::kTypeNvfp4Split,
                            (uint64_t) l * kExperts * blob, blob, 0.0f});
    s.path = path;
    s.fd = fd;
    s.range = core::FileRange(path, 0, file_bytes);
    s.keep_homes = true;
    return s;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("expert_tier_alias_test: no GPU, skipped\n");
        return 77;
    }

    const uint64_t blob = kernels::moe::blob_bytes(kernels::moe::kTypeNvfp4Split, kDim, kFf);
    const std::vector<uint8_t> pack = make_type47_pack(blob);
    const auto u8p = (std::filesystem::temp_directory_path() / "basalt_expert_tier_alias_t47.bin").u8string();
    const std::string path(reinterpret_cast<const char*>(u8p.data()), u8p.size());
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) pack.data(), (std::streamsize) pack.size());
    }
    const int fd = platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    if (fd < 0) return 1;

    float* h_rows = nullptr;
    CHECK(cudaHostAlloc((void**) &h_rows, 32 * kDim * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);

    // ---- Test 1: Type-47 ExpertTier open + CPU compute + homes_.main > 0 ext_ zero-remap alias ----
    {
        size_t free_b = 0, total_b = 0;
        CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
        const uint64_t one_each = (uint64_t) kLayers * ((blob + 255) / 256 * 256);
        core::ExpertTierSpec spec = base_spec(path, fd, pack.size(), blob);
        spec.diag_tier_ram = kExperts;
        spec.diag_tier_vram = 14;   // base homes=8 + ext=6 slots per layer
        core::ExpertTier::Reserve res;
        // Reserve enough in res.homes so main_homes_in(free_b) == 8 while ext_ opens the remaining 6 slots/layer.
        const uint64_t want_base_room = 8ull * one_each + (one_each / 2);
        res.homes = free_b > want_base_room ? free_b - want_base_room : 0;

        core::ExpertTier tier(spec);
        core::LoadPlan plan;
        std::string err;
        bool ok = tier.open(res, h_rows, plan, err);
        if (ok) ok = load_tier(tier, plan, err);
        if (!ok) std::fprintf(stderr, "ext alias open: %s\n", err.c_str());
        CHECK(ok);
        if (ok) {
            CHECK(tier.fmt(0).gu_type == kernels::moe::kTypeNvfp4Split);
            CHECK(tier.fmt(0).gu_act == kernels::cpu::kNativeActF32);
            CHECK(tier.fmt(0).d_act == kernels::cpu::kNativeActF32);
            CHECK(!tier.fmt(0).lossy_q8);
            CHECK(tier.main_card_homes() > 0 && tier.main_card_homes() < 14);
            const int64_t homes_total = (int64_t) kLayers * tier.main_card_homes();
            const int64_t full_slots = tier.slots();
            CHECK(full_slots > homes_total);

            // Verify CPU compute on a Type-47 RAM miss matches nvfp4_split_f32_256_expert bit-exact.
            tier.begin_token(1);
            const int32_t miss_e = kExperts - 1;
            core::ExpertTier::Lookup lk;
            CHECK(tier.lookup(0, &miss_e, 1, lk, err));
            CHECK(lk.dev[0] == nullptr && lk.host[0] != nullptr);
            std::vector<float> x(kDim, 0.25f), y_tier(kDim, 0.0f), y_ref(kDim, 0.0f);
            tier.start_cpu(0, x.data(), lk, y_tier.data());
            tier.finish_cpu();
            if (kernels::cpu::cpu_avx2_ok()) {
                const float* xp = x.data();
                float* yp = y_ref.data();
                kernels::cpu::nvfp4_split_f32_256_expert(pack.data() + (size_t) miss_e * blob, kDim, kFf,
                                                         kernels::cpu::SwiGlu{}, &xp, 1, &yp);
                CHECK(std::memcmp(y_tier.data(), y_ref.data(), (size_t) kDim * 4) == 0);
            }

            // Turn 1: acquire half of ext_ via ComputeBufferAlias -> zero-remap ext_ alias path.
            const uint64_t full_card_b = tier.slots_by_card()[0].bytes;
            const uint64_t ext_approx = (uint64_t) (full_slots - homes_total) * ((blob + 255) / 256 * 256);
            core::ComputeBufferAlias alias;
            CHECK(alias.acquire(tier, ext_approx / 2));
            CHECK(alias.active() && alias.data() == tier.lent_data() && alias.bytes() == tier.lent_bytes());
            CHECK(alias.bytes() >= ext_approx / 2);
            CHECK(tier.slots() == homes_total);
            CHECK(tier.slots_by_card()[0].bytes == full_card_b - tier.lent_bytes());
            CHECK(verify_no_stale_slots(tier, homes_total));
            // Overwrite entire aliased ext_ scratch and confirm shrink() is a safe no-op while aliased.
            CHECK(cudaMemset(alias.data(), 0x5A, (size_t) alias.bytes()) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            tier.shrink();
            CHECK(tier.lent_data() == alias.data() && tier.lent_bytes() == alias.bytes());
            int checked = 0;
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == homes_total);
            CHECK(alias.release(err, true));
            CHECK(!alias.active() && tier.lent_bytes() == 0 && tier.lent_data() == nullptr);
            CHECK(tier.slots() == full_slots);
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == full_slots);

            // Turn 2: larger request filling full ext_ -> overwrite -> reclaim -> decode lookups byte-exact.
            CHECK(alias.acquire(tier, ext_approx));
            CHECK(cudaMemset(alias.data(), 0xA5, (size_t) alias.bytes()) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(alias.release(err, true));
            CHECK(tier.slots() == full_slots);
            for (int l = 0; l < kLayers; ++l) {
                tier.begin_token(1);
                const int32_t ids[2] = {0, tier.main_card_homes()};
                CHECK(tier.lookup(l, ids, 2, lk, err));
                CHECK(lk.dev[0] != nullptr && lk.dev[1] != nullptr);
            }
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == full_slots);
            std::printf("expert_tier_alias_test: Type-47 ext_ zero-remap alias ok (homes=%lld, full=%lld)\n",
                        (long long) homes_total, (long long) full_slots);
        }
    }

    // ---- Test 2: homes_.main > 0 segmented cache_ tail zero-remap alias (both D2H-backed & file-restored homes) ----
    if (core::vmm::supported()) {
        for (const int diag_ram : {kExperts - 24, 2}) {
            // diag_ram == 8 -> homes_.main=24, homes_.ram=8, homes_.file=0 (homes are NOT pinned -> AliasBackedHome D2H!)
            // diag_ram == 2 -> homes_.main=24, homes_.ram=2, homes_.file=6 (homes_.file > 0 -> AliasRestoredHome!)
            core::ExpertTierSpec spec = base_spec(path, fd, pack.size(), blob);
            spec.diag_tier_vram = 24;
            spec.diag_tier_ram = diag_ram;
            spec.lend_segment = 2ull << 20;   // 2 MiB VMM segments (arena ~12 MiB -> 6 segments)

            core::ExpertTier tier(spec);
            core::LoadPlan plan;
            std::string err;
            core::ExpertTier::Reserve res;
            bool ok = tier.open(res, h_rows, plan, err);
            if (ok) ok = load_tier(tier, plan, err);
            if (!ok) std::fprintf(stderr, "homes tail alias (ram=%d): %s\n", diag_ram, err.c_str());
            CHECK(ok);
            if (!ok) continue;

            CHECK(tier.main_card_homes() == 24);
            CHECK(tier.partial_lend());
            const int64_t full_slots = tier.slots();
            const int64_t mapped_before = tier.mapped_base();
            CHECK(full_slots == (int64_t) kLayers * 24 && mapped_before >= (int64_t) (4ull << 20));

            // Turn 1: borrow 1 segment from homes tail, overwrite full aliased scratch, reclaim, verify byte-exact.
            core::ComputeBufferAlias alias;
            CHECK(alias.acquire(tier, spec.lend_segment));
            CHECK(tier.mapped_base() == mapped_before);   // zero VMM unmap/remap!
            CHECK(tier.slots() < full_slots && tier.slots() > 0);
            CHECK(cudaMemset(alias.data(), 0x3C, (size_t) alias.bytes()) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            int checked = 0;
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == tier.slots());
            CHECK(alias.release(err, true));
            CHECK(tier.mapped_base() == mapped_before && tier.slots() == full_slots && tier.lent_bytes() == 0);
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == full_slots);

            // Turn 2: larger 16K-prefill-style loan (>= half of mapped_base), overwrite full range, reclaim & decode.
            const uint64_t big_loan = (uint64_t) mapped_before / 2;
            CHECK(alias.acquire(tier, big_loan));
            CHECK(alias.bytes() >= big_loan && tier.mapped_base() == mapped_before);
            CHECK(cudaMemset(alias.data(), 0xC3, (size_t) alias.bytes()) == cudaSuccess);
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == tier.slots());
            CHECK(alias.release(err, true));
            CHECK(tier.mapped_base() == mapped_before && tier.slots() == full_slots && tier.lent_bytes() == 0);
            for (int l = 0; l < kLayers; ++l) {
                tier.begin_token(1);
                const int32_t ids[2] = {0, 23};
                core::ExpertTier::Lookup lk;
                CHECK(tier.lookup(l, ids, 2, lk, err));
                CHECK(lk.dev[0] != nullptr && lk.dev[1] != nullptr);
            }
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == full_slots);

            // RAII destructor auto-reclaim check.
            {
                core::ComputeBufferAlias scoped;
                CHECK(scoped.acquire(tier, spec.lend_segment));
                CHECK(cudaMemset(scoped.data(), 0x77, (size_t) scoped.bytes()) == cudaSuccess);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
            }
            CHECK(tier.lent_bytes() == 0 && tier.lent_data() == nullptr && tier.slots() == full_slots);
            CHECK(verify_gpu_blobs(tier, pack, blob, checked) && checked == full_slots);
            std::printf("expert_tier_alias_test: homes_.main>0 cache_ tail alias ok (diag_ram=%d, mapped=%lld B)\n",
                        diag_ram, (long long) mapped_before);
        }
    }

    cudaFreeHost(h_rows);
    platform::close_fd(fd);
    std::error_code ec;
    std::filesystem::remove(std::filesystem::temp_directory_path() / "basalt_expert_tier_alias_t47.bin", ec);
    std::printf("expert_tier_alias_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
