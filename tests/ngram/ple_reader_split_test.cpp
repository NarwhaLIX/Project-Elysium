// tests/ngram/ple_reader_split_test.cpp - unconditional pure-host tests for PleReader::open_split & open_ram_split.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace ng = basalt::ngram;
namespace fs = std::filesystem;

int g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

fs::path to_path(const std::string& s) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}
std::string from_path(const fs::path& p) {
    const auto u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

struct TempDir {
    fs::path dir;
    explicit TempDir(const char* tag) {
        dir = to_path(basalt::platform::temp_dir()) / (std::string("basalt_ple_split_") + tag + "_" +
              std::to_string((unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::error_code ec; fs::remove_all(dir, ec); fs::create_directories(dir, ec);
    }
    ~TempDir() { std::error_code ec; fs::remove_all(dir, ec); }
};

bool write_file(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return (bool) f;
}

constexpr uint32_t kCodeRB = 256, kScaleRB = 8, kOutRB = 264;

bool assemble_t43(const void*, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err) {
    for (int g = 0; g < 8; ++g) {
        if (scales[g] == 0xFFu) { err = "bad scale 0xFF"; return false; }
        out[g * 33] = scales[g];
        std::memcpy(out + g * 33 + 1, codes + g * 32, 32);
    }
    return true;
}

bool assemble_single_plane(const void* ctx, const uint8_t* codes, const uint8_t* scales, uint8_t* out, std::string& err) {
    if (scales != nullptr) { err = "expected null scales"; return false; }
    const uint8_t xor_mask = ctx ? *static_cast<const uint8_t*>(ctx) : 0u;
    for (uint32_t i = 0; i < 64; ++i) out[i] = (uint8_t) (codes[i] ^ xor_mask);
    return true;
}

void make_row_data(uint32_t row, uint8_t* codes, uint8_t* scales, uint8_t* golden) {
    for (uint32_t j = 0; j < kCodeRB; ++j) codes[j] = (uint8_t) ((row * 131u + j * 17u) & 0xFEu);
    for (uint32_t g = 0; g < kScaleRB; ++g) scales[g] = (uint8_t) (110u + ((row + g * 7u) % 30u));
    std::string e;
    assemble_t43(nullptr, codes, scales, golden, e);
}

void test_split_direct_and_ram_parity() {
    TempDir td("parity");
    // Seg 0: 70 rows (codes on shard 1, scales on shard 0 — shard 0 is tiny 8 KiB < total table ~47 KiB!)
    // Seg 1: 110 rows (codes on shard 3, scales on shard 0 at a misaligned offset; shard 2 is unused dummy!)
    constexpr uint32_t n0 = 70, n1 = 110, n_total = n0 + n1;
    std::vector<uint8_t> all_codes(n_total * kCodeRB), all_scales(n_total * kScaleRB), golden(n_total * kOutRB);
    for (uint32_t r = 0; r < n_total; ++r)
        make_row_data(r, all_codes.data() + r * kCodeRB, all_scales.data() + r * kScaleRB, golden.data() + r * kOutRB);

    // Shard 0 (scales): only 8 KiB total (first referenced shard when seg 0 scales are placed on shard 0?
    // Make codes of seg 0 live on shard 0 with only 16 rows = 4 KiB + tiny header so shard[0].size < total_table!)
    constexpr uint32_t s0_rows = 16, s1_rows = 64, s2_rows = n_total - s0_rows - s1_rows;
    const uint64_t c0_off = 192, c1_off = 4096 - 100, c2_off = 313, sc0_off = 55, sc1_off = 4096 - 3, sc2_off = 6100;
    std::vector<uint8_t> sh0(c0_off + s0_rows * kCodeRB + 64, 0xAA);
    std::memcpy(sh0.data() + c0_off, all_codes.data(), s0_rows * kCodeRB);
    std::vector<uint8_t> sh1(c1_off + s1_rows * kCodeRB + 128, 0xBB);
    std::memcpy(sh1.data() + c1_off, all_codes.data() + s0_rows * kCodeRB, s1_rows * kCodeRB);
    std::vector<uint8_t> sh_unused(32, 0xCC);
    std::vector<uint8_t> sh3(c2_off + s2_rows * kCodeRB + 64, 0xDD);
    std::memcpy(sh3.data() + c2_off, all_codes.data() + (s0_rows + s1_rows) * kCodeRB, s2_rows * kCodeRB);
    std::vector<uint8_t> sh_scales(sc2_off + s2_rows * kScaleRB + 64, 0xEE);
    std::memcpy(sh_scales.data() + sc0_off, all_scales.data(), s0_rows * kScaleRB);
    std::memcpy(sh_scales.data() + sc1_off, all_scales.data() + s0_rows * kScaleRB, s1_rows * kScaleRB);
    std::memcpy(sh_scales.data() + sc2_off, all_scales.data() + (s0_rows + s1_rows) * kScaleRB, s2_rows * kScaleRB);

    const fs::path p0 = td.dir / "s0.bin", p1 = td.dir / "s1.bin", pu = td.dir / "unused.bin",
                   p3 = td.dir / "s3.bin", ps = td.dir / "scales.bin";
    check(write_file(p0, sh0) && write_file(p1, sh1) && write_file(pu, sh_unused) &&
          write_file(p3, sh3) && write_file(ps, sh_scales), "write multi-shard fixtures");
    check(sh0.size() < golden.size(), "shard[0] is strictly smaller than total table bytes");

    ng::SplitTableSpec spec;
    spec.shard_paths = {from_path(p0), from_path(p1), from_path(pu), from_path(p3), from_path(ps)};
    spec.segments = {
        {0, s0_rows, 0, c0_off, 4, sc0_off},
        {s0_rows, s1_rows, 1, c1_off, 4, sc1_off},
        {s0_rows + s1_rows, s2_rows, 3, c2_off, 4, sc2_off},
    };
    spec.code_row_bytes = kCodeRB;
    spec.scale_row_bytes = kScaleRB;
    spec.out_row_bytes = kOutRB;
    spec.assemble = &assemble_t43;

    ng::PleReader rd;
    std::string err;
    check(rd.open_split(spec, 32, 64, err), "open_split across 4 referenced shards (ignoring unused shard)");
    check(rd.is_open() && rd.row_bytes() == kOutRB && rd.ram_bytes() == 0, "open_split state");

    // Probe: segment boundaries, page-straddling code & scale rows, duplicates, and out-of-range rows.
    std::vector<uint32_t> probe = {0, 15, 16, 17, 79, 80, 81, n_total - 1, n_total, n_total + 5, 16, 80};
    for (uint32_t r = 0; r < n_total; ++r) probe.push_back(r);
    std::vector<uint8_t> out_dir(probe.size() * kOutRB, 0x77);
    const auto tk = rd.issue(probe.data(), probe.size(), out_dir.data());
    check(rd.collect(tk, err), "direct split collect succeeds");
    bool match = true;
    for (size_t i = 0; i < probe.size(); ++i) {
        const uint8_t* got = out_dir.data() + i * kOutRB;
        if (probe[i] >= n_total) {
            for (uint32_t b = 0; b < kOutRB; ++b) if (got[b] != 0) match = false;
        } else if (std::memcmp(got, golden.data() + (size_t) probe[i] * kOutRB, kOutRB) != 0) {
            match = false;
        }
    }
    check(match, "direct split byte-exact vs golden across straddles, boundaries, duplicates & OOB");

    // RowCache hit verification on cached rows (subset <= cache capacity 64).
    std::vector<uint32_t> hot = {0, 1, 16, 17, 80, 81};
    std::vector<uint8_t> hot_out(hot.size() * kOutRB);
    const auto t1 = rd.issue(hot.data(), hot.size(), hot_out.data());
    check(rd.collect(t1, err), "cache warm collect");
    const auto st_before = rd.snapshot();
    const auto t2 = rd.issue(hot.data(), hot.size(), hot_out.data());
    check(rd.collect(t2, err), "cache hit collect");
    const auto st_after = rd.snapshot();
    check(st_after.cache_hits == st_before.cache_hits + hot.size() && st_after.reads == st_before.reads,
          "direct split RowCache serves assembled rows with zero extra SSD reads");

    // Keepalive when shard[0].size < total table bytes: must fire cleanly without EOF failure.
    rd.set_keepalive(1.0, 5.0);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    const auto tka = rd.issue(hot.data(), hot.size(), hot_out.data());
    check(rd.collect(tka, err) && rd.snapshot().keepalive_reads > 0, "keepalive bounded to shard[0] fires cleanly");

    // Concurrent multi-thread direct split issue/collect (TSan coverage).
    std::atomic<int> bad{0};
    std::vector<std::thread> ths;
    for (int w = 0; w < 4; ++w) {
        ths.emplace_back([&, w] {
            std::mt19937 rng(700u + (uint32_t) w * 19u);
            std::vector<uint32_t> q(24);
            std::vector<uint8_t> buf(q.size() * kOutRB);
            for (int it = 0; it < 25; ++it) {
                for (size_t i = 0; i < q.size(); ++i) q[i] = (i % 8 == 0) ? (n_total + 1) : (rng() % n_total);
                const auto ctk = rd.issue(q.data(), q.size(), buf.data());
                std::string cerr;
                if (!rd.collect(ctk, cerr)) { ++bad; return; }
                for (size_t i = 0; i < q.size(); ++i) {
                    const uint8_t* g = buf.data() + i * kOutRB;
                    if (q[i] >= n_total) { for (uint32_t b = 0; b < kOutRB; ++b) if (g[b] != 0) { ++bad; return; } }
                    else if (std::memcmp(g, golden.data() + (size_t) q[i] * kOutRB, kOutRB) != 0) { ++bad; return; }
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    check(bad.load() == 0, "concurrent direct split issue/collect passes cleanly");

    // Pure-host open_ram_split parity vs golden & Direct split.
    check(rd.open_ram_split(all_codes.data(), kCodeRB, all_scales.data(), kScaleRB, n_total, kOutRB, &assemble_t43, err),
          "open_ram_split succeeds");
    check(rd.is_open() && rd.ram_bytes() == (uint64_t) n_total * (kCodeRB + kScaleRB), "open_ram_split ram_bytes exact");
    std::vector<uint8_t> out_ram(probe.size() * kOutRB, 0x55);
    const auto tr = rd.issue(probe.data(), probe.size(), out_ram.data());
    check(rd.collect(tr, err) && out_ram == out_dir, "open_ram_split byte-exact parity with direct split & golden");

    // Single-plane transform mode (scale_row_bytes == 0, scales == nullptr, non-null ctx).
    const uint8_t mask = 0x5Au;
    std::vector<uint8_t> sp_in(10 * 64);
    for (size_t i = 0; i < sp_in.size(); ++i) sp_in[i] = (uint8_t) (i * 3u);
    check(rd.open_ram_split(sp_in.data(), 64, nullptr, 0, 10, 64, &assemble_single_plane, err, &mask),
          "single-plane open_ram_split (scale_row_bytes=0) succeeds");
    std::vector<uint32_t> sr = {0, 9, 10};
    std::vector<uint8_t> so(3 * 64, 0xFF);
    check(rd.collect(rd.issue(sr.data(), sr.size(), so.data()), err) && so[0] == (sp_in[0] ^ mask) &&
          so[64] == (sp_in[9 * 64] ^ mask) && so[2 * 64] == 0, "single-plane assemble + OOB zero-fill");
}

void test_errors_and_assemble_failure() {
    TempDir td("err");
    std::vector<uint8_t> codes(4 * kCodeRB, 0x11), scales(4 * kScaleRB, 127);
    scales[2 * kScaleRB + 3] = 0xFFu;  // invalid E8M0 NaN scale on row 2
    const fs::path pc = td.dir / "c.bin", ps = td.dir / "s.bin";
    check(write_file(pc, codes) && write_file(ps, scales), "write error fixture");

    ng::PleReader rd;
    std::string err;
    ng::SplitTableSpec bad;
    check(!rd.open_split(bad, 8, 0, err), "reject empty SplitTableSpec");
    bad.shard_paths = {from_path(pc), from_path(ps)};
    bad.segments = {{0, 4, 0, 0, 1, 0}};
    bad.code_row_bytes = kCodeRB; bad.scale_row_bytes = kScaleRB; bad.out_row_bytes = kOutRB;
    bad.assemble = &assemble_t43;
    ng::SplitTableSpec trunc = bad;
    trunc.segments[0].row_count = 5;
    check(!rd.open_split(trunc, 8, 0, err), "reject segment exceeding shard size");
    ng::SplitTableSpec gap = bad;
    gap.segments = {{0, 2, 0, 0, 1, 0}, {3, 1, 0, 0, 1, 0}};
    check(!rd.open_split(gap, 8, 0, err), "reject non-contiguous segments");

    // Assemble failure propagates cleanly in both Direct and RAM split modes.
    check(rd.open_split(bad, 8, 0, err), "open_split with poison scale row");
    const uint32_t r2 = 2;
    std::vector<uint8_t> dst(kOutRB);
    err.clear();
    check(!rd.collect(rd.issue(&r2, 1, dst.data()), err) && err.find("0xFF") != std::string::npos,
          "direct split propagates assemble error cleanly");
    check(rd.open_ram_split(codes.data(), kCodeRB, scales.data(), kScaleRB, 4, kOutRB, &assemble_t43, err),
          "open_ram_split with poison scale row");
    err.clear();
    check(!rd.collect(rd.issue(&r2, 1, dst.data()), err) && err.find("0xFF") != std::string::npos,
          "ram split propagates assemble error cleanly");
    check(!rd.open_ram_split(nullptr, kCodeRB, scales.data(), kScaleRB, 4, kOutRB, &assemble_t43, err),
          "open_ram_split rejects null codes");
}

}  // namespace

int main() {
    test_split_direct_and_ram_parity();
    test_errors_and_assemble_failure();
    std::printf("%s\n", g_fail ? "FAILED" : "ple_reader_split_test: ok");
    return g_fail ? 1 : 0;
}
