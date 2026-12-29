// tests/core/expert_tier_direct_staging_test.cpp - tests multi-shard FileReads + DirectFile registration/MDTS,
// causal GuReady -> Ready dual-SQE & raw-HF 4-SQE ordering, and ExpertTier GPU staging lifecycle + reverse teardown.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/core/rls_cache_policy.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_provider.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {

struct ExpertTierDirectTestAccess {
    static bool open_direct_staging(ExpertTier& t, uint64_t max_blob) { return t.open_direct_staging(max_blob); }
    static bool bind_direct_staging(ExpertTier& t) { return t.bind_direct_staging(); }
    static void close_direct_staging(ExpertTier& t) { t.close_direct_staging(); }
    static FileReads& reads(ExpertTier& t) { return t.reads_; }
    static FileReads::Blob make_read_blob(const ExpertTier& t, int l, int e, uint8_t* dst,
                                          FileReads::ReadState* st = nullptr) {
        return t.make_read_blob(l, e, dst, st);
    }
    static uint8_t* stage_buf(const ExpertTier& t) { return t.stage_buf_; }
    static const uint8_t* stage_dev(const ExpertTier& t) { return t.stage_dev_; }
    static uint64_t stage_stride(const ExpertTier& t) { return t.stage_stride_; }
    static uint64_t stage_bytes(const ExpertTier& t) { return t.stage_bytes_; }
    static bool aligned_alloc(const ExpertTier& t) { return t.stage_aligned_alloc_; }
    static bool direct_reg(const ExpertTier& t) { return t.stage_direct_registered_; }
    static bool cuda_reg(const ExpertTier& t) { return t.stage_cuda_registered_; }
    static cudaEvent_t stage_ev(const ExpertTier& t, int i) { return t.stage_ev_[i]; }
    static void set_in_flight(ExpertTier& t, int i, bool v) { t.stage_in_flight_[i] = v; }
    static void setup_rls_slots(ExpertTier& t, int nl, int ne, const std::vector<uint64_t>& caps,
                                const std::vector<int32_t>& owners, const std::vector<uint64_t>& stamps, uint64_t tick) {
        t.n_layers_ = nl; t.n_expert_ = ne; t.base_lo_ = {0, (int64_t) owners.size()};
        t.base_cap_ = caps; t.owner_ = owners; t.busy_.assign(owners.size(), 0);
        t.res_.assign((size_t) nl * (size_t) ne, -1);
        for (size_t s = 0; s < owners.size(); ++s) if (owners[s] >= 0) t.res_[(size_t) owners[s]] = (int32_t) s;
        t.stamp_ = stamps; t.tick_ = tick; t.homes_.main = 0; t.spare_.assign((size_t) nl, -1);
    }
    static RlsCachePolicy* ensure_rls(ExpertTier& t) { return t.ensure_rls(); }
    static bool rls_allows_slot(const ExpertTier& t, int l, int inc, bool homes, double r) { return t.rls_allows_slot(l, inc, homes, r); }
    static int32_t oldest_slot(const ExpertTier& t, int l, bool homes, uint64_t& best, uint64_t need) { return t.oldest_slot(l, homes, best, need); }
    static void enable_direct_ssd(ExpertTier& t) { t.direct_vram_ssd_ = true; }
    static int fetch_direct_ssd(ExpertTier& t, int l, ExpertTier::Lookup& lk) { return t.fetch_direct_ssd(l, lk, nullptr, nullptr); }
    static bool await_direct_ssd(ExpertTier& t, cudaStream_t s, std::string& err) { return t.await_direct_ssd(s, err); }
    static uint8_t* overflow_buf(const ExpertTier& t) { return t.direct_overflow_buf_; }
    static int overflow_slots(const ExpertTier& t) { return t.direct_overflow_slots_; }
    static int read_index(const ExpertTier& t, int i) { return t.read_index_[i]; }
    static bool open_cache_slots(ExpertTier& t, int n_slots, int ne, uint64_t blob_bytes, std::string& err) {
        if (!t.cache_.open(n_slots, 1, ne, (int64_t) blob_bytes, err)) return false;
        t.per_layer_ = n_slots;
        return true;
    }
};

}  // namespace basalt::core

namespace {

namespace fs = std::filesystem;
using namespace basalt;
using basalt::core::ExpertTier;
using basalt::core::ExpertTierDirectTestAccess;
using basalt::core::ExpertTierSpec;
using basalt::core::FileReads;
using basalt::core::SafetensorsDir;
using basalt::core::SafetensorsExpertSource;
using basalt::core::SpanCopy;
using basalt::platform::Completion;
using basalt::platform::DirectFile;

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

fs::path to_path(const std::string& s) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}
std::string from_path(const fs::path& p) {
    const auto u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

struct TempDirGuard {
    fs::path dir;
    explicit TempDirGuard(const std::string& tag) {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = to_path(platform::temp_dir()) /
              ("basalt_e2b_staging_" + tag + "_" + std::to_string((long long) platform::process_id()) + "_" +
               std::to_string((unsigned long long) ns));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

struct SyntheticTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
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
    for (const auto& t : tensors)
        if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}

std::vector<uint8_t> pattern_bytes(size_t n, uint64_t seed) {
    std::vector<uint8_t> out(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        out[i] = (uint8_t) (s >> 33);
    }
    return out;
}

std::vector<uint8_t> f32_bytes(float v) {
    std::vector<uint8_t> out(4);
    std::memcpy(out.data(), &v, 4);
    return out;
}

// Builds a synthetic 3-shard raw-HF NVFP4_SPLIT MoE directory:
// shard 0 = gate_proj, shard 1 = up_proj, shard 2 = down_proj.
class MockDirectStProvider final : public basalt::core::SafetensorsLayoutProvider {
public:
    const char* arch() const override { return "mock_direct_st"; }
    Match match_config(const basalt::core::Json& cfg, const basalt::core::SafetensorsDir&, std::string&) const override {
        const basalt::core::Json* mt = cfg.get("model_type");
        return (mt && mt->is_string() && mt->s == "mock_direct_st") ? Match::Yes : Match::No;
    }
    bool populate_dir(const basalt::core::SafetensorsDir&, const basalt::core::Json& cfg,
                      basalt::core::DirSummary& out, std::string&) const override {
        const basalt::core::Json* tc_p = cfg.get("text_config");
        const basalt::core::Json& tc = (tc_p && tc_p->is_object()) ? *tc_p : cfg;
        auto ji = [&](const char* k) { const basalt::core::Json* v = tc.get(k); return v && v->is_number() ? v->i64() : 0; };
        out.arch = "mock_direct_st"; out.layer_prefix = "model.";
        out.n_layers = ji("num_hidden_layers"); out.n_embd = ji("hidden_size"); out.n_vocab = ji("vocab_size");
        out.n_experts = ji("num_experts"); out.n_experts_used = ji("num_experts_per_tok"); out.moe_ff = ji("moe_intermediate_size");
        return true;
    }
    bool build_pack_meta(const basalt::core::SafetensorsDir&, const basalt::core::Json&, basalt::core::Json& m,
                         std::vector<basalt::core::ModelFile::Section>&, std::string&) const override {
        m = basalt::core::Json{}; m.type = basalt::core::Json::Type::Object; return true;
    }
    bool build_virtual_gguf(const basalt::core::SafetensorsDir&, const basalt::core::Json&,
                            basalt::VirtualGguf& v, std::string&) const override { v.no_mmap = true; return true; }
    basalt::core::TokenizerLayoutOptions tokenizer_options(const basalt::core::SafetensorsDir&,
                                                           const basalt::core::Json&) const override { return {}; }
};

bool build_3shard_nvfp4_dir(const fs::path& dir, int hidden, int ff, int n_experts) {
    const std::string cfg =
        "{"
        "\"model_type\":\"mock_direct_st\","
        "\"text_config\":{"
        "  \"model_type\":\"mock_direct_st\","
        "  \"num_hidden_layers\":1,\"hidden_size\":" + std::to_string(hidden) +
        "  ,\"vocab_size\":64,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":64,"
        "  \"num_experts\":" + std::to_string(n_experts) + ",\"num_experts_per_tok\":2,"
        "  \"moe_intermediate_size\":" + std::to_string(ff) + ",\"shared_expert_intermediate_size\":" + std::to_string(ff) + ","
        "  \"layer_types\":[\"full_attention\"],"
        "  \"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}"
        "}}";
    if (!write_text(dir / "config.json", cfg)) return false;

    const size_t pc = (size_t) hidden * (size_t) ff / 2;
    const size_t ps = (size_t) hidden * (size_t) ff / 16;
    std::vector<SyntheticTensor> s0, s1, s2;
    std::string wm = "{\"weight_map\":{";
    bool first_wm = true;
    auto add_wm = [&](const std::string& name, const char* file) {
        if (!first_wm) wm += ",";
        first_wm = false;
        wm += "\"" + name + "\":\"" + file + "\"";
    };
    const char* fnames[3] = {"model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
                             "model-00003-of-00003.safetensors"};
    for (int e = 0; e < n_experts; ++e) {
        const std::string p = "model.layers.0.mlp.experts." + std::to_string(e) + ".";
        const uint64_t b = 1000ull + (uint64_t) e * 100ull;
        auto push = [&](std::vector<SyntheticTensor>& dst, int si, const std::string& role, uint64_t rows,
                        uint64_t cols, uint64_t seed_off, float ws2) {
            const std::string wn = p + role + ".weight";
            const std::string sn = p + role + ".weight_scale";
            const std::string s2 = p + role + ".weight_scale_2";
            dst.push_back({wn, "U8", {rows, cols / 2}, pattern_bytes(pc, b + seed_off)});
            dst.push_back({sn, "U8", {rows, cols / 16}, pattern_bytes(ps, b + seed_off + 1)});
            dst.push_back({s2, "F32", {1}, f32_bytes(ws2)});
            add_wm(wn, fnames[si]);
            add_wm(sn, fnames[si]);
            add_wm(s2, fnames[si]);
        };
        push(s0, 0, "gate_proj", (uint64_t) ff, (uint64_t) hidden, 1, 0.25f + 0.05f * (float) e);
        push(s1, 1, "up_proj", (uint64_t) ff, (uint64_t) hidden, 11, 0.50f + 0.05f * (float) e);
        push(s2, 2, "down_proj", (uint64_t) hidden, (uint64_t) ff, 21, 0.75f + 0.05f * (float) e);
    }
    wm += "}}";
    return write_shard(dir / fnames[0], s0) && write_shard(dir / fnames[1], s1) && write_shard(dir / fnames[2], s2) &&
           write_text(dir / "model.safetensors.index.json", wm);
}

// 1. DirectFile multi-shard open_shards, register/unregister staging buffer, and MDTS check.
void test_direct_file_shards_and_staging(const std::vector<std::string>& paths) {
    DirectFile df;
    std::string err;
    CHECK(df.open_shards(paths, err, 4, /*mapped_elsewhere=*/false));
    CHECK(df.is_open());
    const uint32_t mdts = df.max_read_bytes();
    CHECK(mdts >= (512u << 10) && mdts <= (2048u << 10));

    constexpr size_t kBufBytes = 128u << 10;
    uint8_t* stage = static_cast<uint8_t*>(platform::alloc_aligned(kBufBytes, 65536));
    CHECK(stage != nullptr && (reinterpret_cast<uintptr_t>(stage) % 65536) == 0);
    std::memset(stage, 0, kBufBytes);
    CHECK(df.register_staging_buffer(stage, kBufBytes, err));

    const uint32_t page = DirectFile::alignment();
    std::vector<std::vector<uint8_t>> expect(paths.size(), std::vector<uint8_t>(page, 0));
    for (size_t i = 0; i < paths.size(); ++i) {
        const int fd = platform::open_fd_utf8(paths[i]);
        CHECK(fd >= 0);
        const int64_t got = platform::pread(fd, expect[i].data(), page, 0);
        CHECK(got > 0);
        expect[i].resize((size_t) got);
        platform::close_fd(fd);
    }

    platform::ReadRequest reqs[3] = {
        {0, stage + 0 * page, page, 10, 0},
        {0, stage + 1 * page, page, 11, 1},
        {0, stage + 2 * page, page, 12, 2},
    };
    CHECK(df.submit_batch(reqs, 3, err) == 3);
    int seen = 0;
    Completion cs[3];
    while (seen < 3) {
        const int n = df.wait(cs, 3, 5000);
        CHECK(n > 0);
        if (n <= 0) break;
        for (int i = 0; i < n; ++i) {
            CHECK(cs[i].ok && cs[i].tag >= 10 && cs[i].tag <= 12);
            const size_t si = (size_t) (cs[i].tag - 10);
            CHECK(cs[i].bytes >= expect[si].size());
            CHECK(std::memcmp(stage + si * page, expect[si].data(), expect[si].size()) == 0);
            ++seen;
        }
    }

    // Invalid file_idx must be rejected cleanly.
    platform::ReadRequest bad_lo{0, stage, page, 99, -1};
    platform::ReadRequest bad_hi{0, stage, page, 99, (int) paths.size()};
    CHECK(df.submit_batch(&bad_lo, 1, err) == 0);
    CHECK(df.submit_batch(&bad_hi, 1, err) == 0);

    // Unregistering staging buffer must keep unregistered reads working.
    df.unregister_staging_buffer();
    std::memset(stage, 0, page);
    platform::ReadRequest after_unreg{0, stage, page, 21, 1};
    CHECK(df.submit_batch(&after_unreg, 1, err) == 1);
    Completion c1{};
    CHECK(df.wait(&c1, 1, 5000) == 1 && c1.ok && c1.tag == 21);
    CHECK(std::memcmp(stage, expect[1].data(), expect[1].size()) == 0);

    df.close();
    platform::free_aligned(stage);
    std::printf("ok   test_direct_file_shards_and_staging (mdts=%u KiB)\n", mdts >> 10);
}

// 2. Multi-shard FileReads Nvfp4Split6 4-SQE GU || 2-SQE DN reconstruction + causal GuReady -> Ready ordering.
void test_multishard_and_causal_reads(const SafetensorsExpertSource& src, const fs::path& dir) {
    constexpr int kExperts = 4;
    const uint64_t blob_bytes = src.blob_bytes(0);
    CHECK(blob_bytes > 0);

    ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "direct-staging-test";
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.n_embd = src.hidden();
    spec.n_ff = src.ff();
    spec.safetensors_source = &src;
    auto tier_p = std::make_unique<ExpertTier>(spec);
    ExpertTier& tier = *tier_p;

    // Ground-truth expert blobs via SafetensorsExpertSource::read_expert_blob.
    std::vector<std::vector<uint8_t>> refs(kExperts, std::vector<uint8_t>((size_t) blob_bytes, 0));
    std::string err;
    for (int e = 0; e < kExperts; ++e) CHECK(src.read_expert_blob(0, e, refs[(size_t) e].data(), err));

    // 2a. Multi-shard FileReads::open_shards across 3 shards for Nvfp4Split6 (4 GU slices + 2 DN slices + ws2 tail).
    FileReads fr;
    CHECK(fr.open_shards(src.shard_paths(), err, /*mapped_elsewhere=*/false));
    const int order[kExperts] = {3, 1, 0, 2};   // non-monotonic caller order must be preserved
    std::vector<std::vector<uint8_t>> bufs(kExperts, std::vector<uint8_t>((size_t) blob_bytes, 0));
    FileReads::ReadState states[kExperts];
    std::vector<FileReads::Blob> blobs;
    blobs.reserve(kExperts);
    for (int i = 0; i < kExperts; ++i) {
        const int e = order[i];
        FileReads::Blob b = ExpertTierDirectTestAccess::make_read_blob(tier, 0, e, bufs[(size_t) i].data(), &states[i]);
        CHECK(b.n_slices == 6);
        int n_gu = 0, n_dn = 0;
        for (int s = 0; s < 6; ++s) (b.slices[s].is_dn ? n_dn : n_gu)++;
        CHECK(n_gu == 4 && n_dn == 2);
        blobs.push_back(b);
    }
    fr.start(blobs);
    for (int i = 0; i < kExperts; ++i) {
        const FileReads::State gs = fr.wait_phase(states[i], FileReads::State::GuReady, err);
        CHECK(gs == FileReads::State::GuReady || gs == FileReads::State::Ready);
        // As soon as GuReady is observed, all 4 GU slices (gw, uw, gs, us) + ws2 tail must already be bit-exact!
        const int e = order[i];
        const auto* ent = src.expert(0, e);
        const auto* meta = src.layer_meta(0);
        for (int s = 0; s < 6; ++s) {
            if (s == 0 || s == 3) continue;   // skip DN slices dw/ds
            const auto& sl = ent->slices[s];
            CHECK(std::memcmp(bufs[(size_t) i].data() + sl.dst_offset,
                              refs[(size_t) e].data() + sl.dst_offset, (size_t) sl.bytes) == 0);
        }
        CHECK(std::memcmp(bufs[(size_t) i].data() + meta->tail_offset,
                          refs[(size_t) e].data() + meta->tail_offset, 16) == 0);
    }
    for (int i = 0; i < kExperts; ++i) CHECK(fr.wait_one(states[i], err));
    CHECK(fr.wait(err));
    for (int i = 0; i < kExperts; ++i) {
        const int e = order[i];
        CHECK(std::memcmp(bufs[(size_t) i].data(), refs[(size_t) e].data(), (size_t) blob_bytes) == 0);
    }

    // 2b. Single causal blob (k_causal == 1 interleaved) & multi-miss causal (k_causal >= 2 GU-first) on large multi-piece file.
    const std::string cpath = from_path(dir / "causal_split.bin");
    constexpr uint64_t kGuBytes = (2u << 20) + 123;   // spans multiple 1 MiB pieces & unaligned boundary
    constexpr uint64_t kDnBytes = (1u << 20) + 777;
    constexpr uint64_t kBlobBytes = kGuBytes + kDnBytes;
    const std::vector<uint8_t> raw = pattern_bytes((size_t) (kBlobBytes * 3 + 4096), 0xC0FFEEull);
    {
        std::ofstream f(to_path(cpath), std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        CHECK((bool) f);
    }
    const int cfd = platform::open_fd_utf8(cpath);
    CHECK(cfd >= 0);
    FileReads cfr;
    CHECK(cfr.open(cpath, cfd, err, /*mapped_elsewhere=*/false));

    // k_causal == 1
    {
        std::vector<uint8_t> dst((size_t) kBlobBytes, 0);
        FileReads::ReadState st{};
        FileReads::Blob b{4096, kBlobBytes, dst.data(), &st, kGuBytes};
        cfr.start({b});
        const FileReads::State gs = cfr.wait_phase(st, FileReads::State::GuReady, err);
        CHECK(gs == FileReads::State::GuReady || gs == FileReads::State::Ready);
        CHECK(std::memcmp(dst.data(), raw.data() + 4096, (size_t) kGuBytes) == 0);
        const FileReads::State rs = cfr.wait_phase(st, FileReads::State::Ready, err);
        CHECK(rs == FileReads::State::Ready);
        CHECK(cfr.wait(err));
        CHECK(std::memcmp(dst.data(), raw.data() + 4096, (size_t) kBlobBytes) == 0);
    }

    // k_causal == 3 (GU-first) + error isolation when 4th blob's DN passes EOF
    {
        std::vector<std::vector<uint8_t>> dsts(4, std::vector<uint8_t>((size_t) kBlobBytes, 0));
        FileReads::ReadState sts[4];
        const uint64_t offs[4] = {2 * kBlobBytes, 0, kBlobBytes, (uint64_t) raw.size() - kGuBytes - 64};
        std::vector<FileReads::Blob> cblobs;
        for (int i = 0; i < 4; ++i)
            cblobs.push_back({offs[i], kBlobBytes, dsts[(size_t) i].data(), &sts[i], kGuBytes});
        cfr.start(cblobs);
        for (int i = 0; i < 3; ++i) {
            const FileReads::State gs = cfr.wait_phase(sts[i], FileReads::State::GuReady, err);
            CHECK(gs == FileReads::State::GuReady || gs == FileReads::State::Ready);
            CHECK(std::memcmp(dsts[(size_t) i].data(), raw.data() + offs[i], (size_t) kGuBytes) == 0);
        }
        for (int i = 0; i < 3; ++i) {
            CHECK(cfr.wait_one(sts[i], err));
            CHECK(std::memcmp(dsts[(size_t) i].data(), raw.data() + offs[i], (size_t) kBlobBytes) == 0);
        }
        CHECK(cfr.wait_phase(sts[3], FileReads::State::Ready, err) == FileReads::State::Failed);
        CHECK(!cfr.wait(err));
    }

    platform::close_fd(cfd);
    std::printf("ok   test_multishard_and_causal_reads\n");
}

// 2c. ExpertTier W4-C3(a) pre-touch anti-thrash, W4-C3(b) v8 mixed-size cold tie-break, and direct-SSD rls_blocked.
void test_expert_tier_rls_pretouch_and_v8_tiebreak(const SafetensorsExpertSource& src) {
    constexpr int kExperts = 4;
    const uint64_t blob_bytes = src.blob_bytes(0);
    ExpertTierSpec spec;
    spec.area = "basalt test"; spec.name = "rls-pretouch-v8-test"; spec.n_layers = 1; spec.n_expert = kExperts;
    spec.n_embd = src.hidden(); spec.n_ff = src.ff(); spec.rls_eviction = true; spec.admit_uses = 0;
    spec.victim_half_life = 0; spec.safetensors_source = &src;
    spec.layers.push_back({47, 47, 0, blob_bytes});
    auto tier_p = std::make_unique<ExpertTier>(spec);
    ExpertTier& tier = *tier_p;

    // W4-C3(b): 8 MiB cold slot inserted FIRST (st=1), 4 MiB cold slot SECOND (st=2) under use_rls -> must pick 4 MiB!
    const uint64_t cap8 = 8ull << 20, cap4 = 4ull << 20;
    ExpertTierDirectTestAccess::setup_rls_slots(tier, 1, kExperts, {cap8, cap4}, {0, 1}, {1, 2, 0, 0}, /*tick=*/10);
    auto* rls = ExpertTierDirectTestAccess::ensure_rls(tier);
    CHECK(rls != nullptr);
    uint64_t best = 0;
    CHECK(ExpertTierDirectTestAccess::oldest_slot(tier, 0, /*homes=*/false, best, blob_bytes) == 1);

    // W4-C3(a): warm resident B (expert 1) at step 0, decay 1 step via expert 3, unseen 1st-touch miss A (expert 2) at step 2 ->
    // cold victim (expert 0) admits immediately, while warm resident B must block A in both rls_allows_slot & direct SSD.
    const int32_t hit_b[1] = {1}, hit_other[1] = {3}, hit_a[1] = {2};
    rls->update_layer(0, hit_b, nullptr, 1);
    rls->update_layer(0, hit_other, nullptr, 1);
    rls->update_layer(0, hit_a, nullptr, 1);
    CHECK(rls->allows_admit(0, 2, 1, 1.10, /*pre_touch=*/false));
    CHECK(ExpertTierDirectTestAccess::rls_allows_slot(tier, 0, 2, false, 1.10));
    ExpertTierDirectTestAccess::setup_rls_slots(tier, 1, kExperts, {cap4}, {1}, {2, 2, 0, 0}, /*tick=*/10);
    CHECK(!ExpertTierDirectTestAccess::rls_allows_slot(tier, 0, 2, false, 1.10));

    // Direct-SSD W4-C3(a) (expert_tier_direct.cpp:328): unseen 1st-touch miss A against warm resident B sets rls_blocked!
    std::string err;
    CHECK(ExpertTierDirectTestAccess::open_direct_staging(tier, blob_bytes));
    CHECK(ExpertTierDirectTestAccess::reads(tier).open_shards(src.shard_paths(), err, /*mapped_elsewhere=*/false));
    ExpertTierDirectTestAccess::enable_direct_ssd(tier);
    ExpertTier::Lookup lk{};
    lk.k = 1; lk.experts[0] = 2;
    CHECK(ExpertTierDirectTestAccess::fetch_direct_ssd(tier, 0, lk) == 0);
    CHECK(lk.reading[0] && !lk.fetched[0]);
    CHECK(ExpertTierDirectTestAccess::reads(tier).wait(err));
    ExpertTierDirectTestAccess::close_direct_staging(tier);
    std::printf("ok   test_expert_tier_rls_pretouch_and_v8_tiebreak\n");
}

// 3. Full GPU ExpertTier direct staging lifecycle:
//    alloc_aligned(65536) -> register_staging_buffer -> cudaHostRegister(Mapped|Portable) ->
//    stage_dev_ (copy_spans_sm) AND cudaMemcpyAsync(H2D) fallback -> strict reverse-order teardown.
int test_gpu_staging_lifecycle(const SafetensorsExpertSource& src) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("skip test_gpu_staging_lifecycle (no CUDA device)\n");
        return 77;
    }
    constexpr int kExperts = 4;
    const uint64_t blob_bytes = src.blob_bytes(0);
    std::vector<std::vector<uint8_t>> refs(kExperts, std::vector<uint8_t>((size_t) blob_bytes, 0));
    std::string err;
    for (int e = 0; e < kExperts; ++e) CHECK(src.read_expert_blob(0, e, refs[(size_t) e].data(), err));

    ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "gpu-staging-lifecycle";
    spec.n_layers = 1;
    spec.n_expert = kExperts;
    spec.n_embd = src.hidden();
    spec.n_ff = src.ff();
    spec.safetensors_source = &src;

    uint8_t* dev_buf = nullptr;
    CHECK(cudaMalloc(&dev_buf, (size_t) blob_bytes * kExperts) == cudaSuccess);
    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    {
        auto tier_p = std::make_unique<ExpertTier>(spec);
        ExpertTier& tier = *tier_p;

        // Phase A: alloc_aligned(65536) BEFORE reads_ open, then open_shards, then bind_direct_staging().
        CHECK(ExpertTierDirectTestAccess::open_direct_staging(tier, blob_bytes));
        uint8_t* sbuf = ExpertTierDirectTestAccess::stage_buf(tier);
        CHECK(sbuf != nullptr && (reinterpret_cast<uintptr_t>(sbuf) % 65536) == 0);
        CHECK(ExpertTierDirectTestAccess::aligned_alloc(tier));
        CHECK(!ExpertTierDirectTestAccess::direct_reg(tier));
        CHECK(!ExpertTierDirectTestAccess::cuda_reg(tier));

        auto& reads = ExpertTierDirectTestAccess::reads(tier);
        CHECK(reads.open_shards(src.shard_paths(), err, /*mapped_elsewhere=*/false));
        CHECK(ExpertTierDirectTestAccess::bind_direct_staging(tier));
        CHECK(ExpertTierDirectTestAccess::direct_reg(tier));
        CHECK(ExpertTierDirectTestAccess::cuda_reg(tier));

        const uint64_t stride = ExpertTierDirectTestAccess::stage_stride(tier);
        std::vector<FileReads::Blob> batch;
        for (int e = 0; e < kExperts; ++e)
            batch.push_back(ExpertTierDirectTestAccess::make_read_blob(tier, 0, e, sbuf + (size_t) e * stride));
        reads.start(batch);
        CHECK(reads.wait(err));

        // Path 1: stage_dev_ -> core::copy_spans_sm
        const uint8_t* sdev = ExpertTierDirectTestAccess::stage_dev(tier);
        std::vector<uint8_t> host_back((size_t) blob_bytes, 0);
        if (sdev != nullptr) {
            CHECK(cudaMemsetAsync(dev_buf, 0xA5, (size_t) blob_bytes * kExperts, stream) == cudaSuccess);
            SpanCopy spans[kExperts];
            for (int e = 0; e < kExperts; ++e)
                spans[e] = {dev_buf + (size_t) e * blob_bytes, sdev + (size_t) e * stride, blob_bytes};
            CHECK(core::copy_spans_sm(spans, kExperts, stream) == cudaSuccess);
            for (int e = 0; e < kExperts; ++e) {
                CHECK(cudaEventRecord(ExpertTierDirectTestAccess::stage_ev(tier, e), stream) == cudaSuccess);
                ExpertTierDirectTestAccess::set_in_flight(tier, e, true);
            }
            CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
            for (int e = 0; e < kExperts; ++e) {
                CHECK(cudaMemcpy(host_back.data(), dev_buf + (size_t) e * blob_bytes, (size_t) blob_bytes,
                                 cudaMemcpyDeviceToHost) == cudaSuccess);
                CHECK(std::memcmp(host_back.data(), refs[(size_t) e].data(), (size_t) blob_bytes) == 0);
            }
        }

        // Path 2: pinned H2D fallback (cudaMemcpyAsync from stage_buf_ -> dev_buf)
        CHECK(cudaMemsetAsync(dev_buf, 0x5A, (size_t) blob_bytes * kExperts, stream) == cudaSuccess);
        for (int e = 0; e < kExperts; ++e) {
            CHECK(cudaMemcpyAsync(dev_buf + (size_t) e * blob_bytes, sbuf + (size_t) e * stride, (size_t) blob_bytes,
                                  cudaMemcpyHostToDevice, stream) == cudaSuccess);
            CHECK(cudaEventRecord(ExpertTierDirectTestAccess::stage_ev(tier, e), stream) == cudaSuccess);
            ExpertTierDirectTestAccess::set_in_flight(tier, e, true);
        }
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        for (int e = 0; e < kExperts; ++e) {
            CHECK(cudaMemcpy(host_back.data(), dev_buf + (size_t) e * blob_bytes, (size_t) blob_bytes,
                             cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(host_back.data(), refs[(size_t) e].data(), (size_t) blob_bytes) == 0);
        }

        // Strict reverse-order teardown: drain/sync -> cudaHostUnregister -> unregister_staging_buffer -> free_aligned.
        ExpertTierDirectTestAccess::close_direct_staging(tier);
        CHECK(!ExpertTierDirectTestAccess::cuda_reg(tier));
        CHECK(!ExpertTierDirectTestAccess::direct_reg(tier));
        CHECK(!ExpertTierDirectTestAccess::aligned_alloc(tier));
        CHECK(ExpertTierDirectTestAccess::stage_buf(tier) == nullptr);
        CHECK(ExpertTierDirectTestAccess::stage_dev(tier) == nullptr);
        CHECK(ExpertTierDirectTestAccess::stage_bytes(tier) == 0);

        // Phase B: open_direct_staging when reads_ is ALREADY open binds immediately and tears down in ~ExpertTier().
        CHECK(ExpertTierDirectTestAccess::open_direct_staging(tier, blob_bytes));
        CHECK(ExpertTierDirectTestAccess::direct_reg(tier));
        CHECK(ExpertTierDirectTestAccess::cuda_reg(tier));
    }

    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    CHECK(cudaFree(dev_buf) == cudaSuccess);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);
    std::printf("ok   test_gpu_staging_lifecycle\n");
    return 0;
}

// 4. Regression test for fetch_direct_ssd > 16 misses, vslot < 0 constrained VRAM, and overflow dedup.
void test_direct_ssd_overflow_gt_16() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return;
    TempDirGuard td("nvfp4_overflow24");
    constexpr int kHidden = 256, kFf = 128, kExperts = 24, kVramSlots = 4;
    CHECK(build_3shard_nvfp4_dir(td.dir, kHidden, kFf, kExperts));
    SafetensorsDir sdir;
    SafetensorsExpertSource src;
    std::string err;
    CHECK(sdir.open(from_path(td.dir), err));
    CHECK(src.open(sdir, err));
    const uint64_t blob_bytes = src.blob_bytes(0);
    std::vector<std::vector<uint8_t>> refs(kExperts, std::vector<uint8_t>((size_t) blob_bytes, 0));
    for (int e = 0; e < kExperts; ++e) CHECK(src.read_expert_blob(0, e, refs[(size_t) e].data(), err));

    ExpertTierSpec spec;
    spec.area = "basalt test"; spec.name = "direct-ssd-overflow";
    spec.n_layers = 1; spec.n_expert = kExperts; spec.n_embd = kHidden; spec.n_ff = kFf;
    spec.admit_uses = 0; spec.victim_half_life = 0; spec.safetensors_source = &src;
    spec.layers.push_back({47, 47, 0, blob_bytes});
    auto tier_p = std::make_unique<ExpertTier>(spec);
    ExpertTier& tier = *tier_p;

    CHECK(ExpertTierDirectTestAccess::open_cache_slots(tier, kVramSlots, kExperts, blob_bytes, err));
    std::vector<uint64_t> caps(kVramSlots, blob_bytes);
    std::vector<int32_t> owners(kVramSlots, -1);
    std::vector<uint64_t> stamps(kExperts, 0);
    ExpertTierDirectTestAccess::setup_rls_slots(tier, 1, kExperts, caps, owners, stamps, /*tick=*/10);
    CHECK(ExpertTierDirectTestAccess::open_direct_staging(tier, blob_bytes));
    CHECK(ExpertTierDirectTestAccess::reads(tier).open_shards(src.shard_paths(), err, /*mapped_elsewhere=*/false));
    CHECK(ExpertTierDirectTestAccess::bind_direct_staging(tier));
    CHECK(tier.zero_row() != nullptr);
    ExpertTierDirectTestAccess::enable_direct_ssd(tier);

    // 20 misses (> kStageSlots=16): 0..3 promote to 4 VRAM slots, idx 4 dup of VRAM expert 1,
    // 5..16 hit vslot<0 (12 stage_buf_ CPU slots), 17..18 overflow (2 overflow_buf_ slots), 19 dup of overflow expert 16.
    const int picks[20] = {0, 1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 16};
    ExpertTier::Lookup lk{};
    lk.k = 20;
    for (int i = 0; i < 20; ++i) lk.experts[i] = picks[i];
    const int started = ExpertTierDirectTestAccess::fetch_direct_ssd(tier, 0, lk);
    CHECK(started == 5);   // 4 VRAM promotions + 1 VRAM duplicate
    CHECK(ExpertTierDirectTestAccess::overflow_buf(tier) != nullptr);
    CHECK(ExpertTierDirectTestAccess::overflow_slots(tier) >= 4);
    CHECK((reinterpret_cast<uintptr_t>(ExpertTierDirectTestAccess::overflow_buf(tier)) % DirectFile::alignment()) == 0);
    for (int i = 0; i < 20; ++i) {
        CHECK(!lk.dropped[i]);
        CHECK((lk.dev[i] != nullptr) || (lk.host[i] != nullptr));
    }
    CHECK(lk.dev[4] == lk.dev[1] && lk.fetched[4]);
    CHECK(lk.reading[5] && lk.host[5] != nullptr && !lk.fetched[5]);     // vslot < 0 -> non-null staged CPU read
    CHECK(lk.reading[17] && lk.host[17] != nullptr && lk.reading[18] && lk.host[18] != nullptr);
    CHECK(lk.reading[19] && lk.host[19] == lk.host[17] &&
          ExpertTierDirectTestAccess::read_index(tier, 19) == ExpertTierDirectTestAccess::read_index(tier, 17));

    cudaStream_t stream = nullptr;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(ExpertTierDirectTestAccess::await_direct_ssd(tier, stream, err));
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    CHECK(ExpertTierDirectTestAccess::reads(tier).wait(err));
    std::vector<uint8_t> back((size_t) blob_bytes, 0);
    for (int i = 0; i < 20; ++i) {
        const int e = picks[i];
        if (lk.dev[i]) {
            CHECK(cudaMemcpy(back.data(), lk.dev[i], (size_t) blob_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(back.data(), refs[(size_t) e].data(), (size_t) blob_bytes) == 0);
        } else {
            CHECK(std::memcmp(lk.host[i], refs[(size_t) e].data(), (size_t) blob_bytes) == 0);
        }
    }
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    ExpertTierDirectTestAccess::close_direct_staging(tier);
    CHECK(ExpertTierDirectTestAccess::overflow_buf(tier) == nullptr);
    CHECK(ExpertTierDirectTestAccess::overflow_slots(tier) == 0);
    std::printf("ok   test_direct_ssd_overflow_gt_16\n");
}

}  // namespace

int main() {
    basalt::core::register_safetensors_provider(std::make_unique<MockDirectStProvider>());
    TempDirGuard td("nvfp4_3shard");
    constexpr int kHidden = 256, kFf = 128, kExperts = 4;
    CHECK(build_3shard_nvfp4_dir(td.dir, kHidden, kFf, kExperts));

    SafetensorsDir sdir;
    SafetensorsExpertSource src;
    std::string err;
    CHECK(sdir.open(from_path(td.dir), err));
    CHECK(src.open(sdir, err));
    CHECK(src.shard_paths().size() == 3);
    if (g_fail) return 1;

    test_direct_file_shards_and_staging(src.shard_paths());
    test_multishard_and_causal_reads(src, td.dir);
    test_expert_tier_rls_pretouch_and_v8_tiebreak(src);
    const int gpu_rc = test_gpu_staging_lifecycle(src);
    test_direct_ssd_overflow_gt_16();

    if (g_fail) {
        std::fprintf(stderr, "expert_tier_direct_staging_test: FAILED (%d checks)\n", g_fail);
        return 1;
    }
    if (gpu_rc == 77) return 77;
    std::printf("expert_tier_direct_staging_test: ok\n");
    return 0;
}
