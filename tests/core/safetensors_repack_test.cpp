// tests/core/safetensors_repack_test.cpp - pure-host golden & negative tests for the portable expert repack engine.
#include "basalt/core/safetensors_repack.hpp"
#include "basalt/core/safetensors_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::core;
int g_fail = 0;
void check(bool ok, const char* msg) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg); if (!ok) ++g_fail; }
std::vector<uint8_t> rand_bytes(std::mt19937& rng, size_t n, int lo, int hi) {
    std::vector<uint8_t> b(n); std::uniform_int_distribution<int> d(lo, hi);
    for (uint8_t& x : b) x = (uint8_t) d(rng);
    return b;
}

std::vector<uint8_t> ref_mxfp4(const uint8_t* c, const uint8_t* s, int rows, int cols) {
    std::vector<uint8_t> out; const int nb = cols / 32; out.reserve((size_t) rows * nb * 17);
    for (int r = 0; r < rows; ++r) for (int b = 0; b < nb; ++b) {
        out.push_back(s[(size_t) r * nb + b]);
        const uint8_t* in = c + (size_t) r * (cols / 2) + (size_t) b * 16;
        auto nib = [&](int i) -> uint8_t { return (uint8_t) ((in[i / 2] >> ((i & 1) * 4)) & 0x0Fu); };
        for (int j = 0; j < 16; ++j) out.push_back((uint8_t) (nib(j) | (nib(j + 16) << 4)));
    }
    return out;
}

std::vector<uint8_t> ref_nvfp4(const uint8_t* c, size_t cs, const uint8_t* s, size_t ss, int rows, int cols, int step) {
    std::vector<uint8_t> out; const int nb = cols / 64; out.reserve((size_t) rows * nb * 36);
    for (int r = 0; r < rows; ++r) {
        const uint8_t *cr = c + (size_t) r * step * cs, *sr = s + (size_t) r * step * ss;
        for (int b = 0; b < nb; ++b) {
            for (int sb = 0; sb < 4; ++sb) out.push_back(sr[(size_t) b * 4 + sb]);
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t* in = cr + (size_t) b * 32 + (size_t) sb * 8;
                auto nib = [&](int i) -> uint8_t { return (uint8_t) ((in[i / 2] >> ((i & 1) * 4)) & 0x0Fu); };
                for (int j = 0; j < 8; ++j) out.push_back((uint8_t) (nib(j) | (nib(j + 8) << 4)));
            }
        }
    }
    return out;
}

std::vector<uint8_t> ref_mxfp8(const uint8_t* c, size_t cs, const uint8_t* s, size_t ss,
                               int rows, int cols, int cols_pad, int step, double mul) {
    std::vector<uint8_t> out; const int nb = cols_pad / 128, groups = cols / 32;
    out.reserve((size_t) rows * nb * 132);
    for (int r = 0; r < rows; ++r) {
        const uint8_t *cr = c + (size_t) r * step * cs, *sr = s + (size_t) r * step * ss;
        for (int b = 0; b < nb; ++b) {
            uint8_t blk[132]{};
            for (int g = 0; g < 4; ++g) {
                const int gi = b * 4 + g;
                if (gi >= groups) continue;
                const uint8_t sc = sr[(size_t) gi]; const uint8_t* cg = cr + (size_t) gi * 32;
                if (mul == 1.0) { blk[g] = sc; std::memcpy(blk + 4 + g * 32, cg, 32); continue; }
                const double gs = std::ldexp(1.0, (int) sc - 127) * mul;
                double vals[32], amax = 0.0;
                for (int j = 0; j < 32; ++j) { vals[j] = (double) f8_e4m3_to_f32(cg[j]) * gs; amax = std::max(amax, std::fabs(vals[j])); }
                int e = -127;
                if (amax > 0.0) { int fe = 0; const double fm = std::frexp(amax, &fe); e = std::clamp(fe - 9 + (fm > 0.875 ? 1 : 0), -127, 127); }
                blk[g] = (uint8_t) (e + 127);
                for (int j = 0; j < 32; ++j) blk[4 + g * 32 + j] = f64_to_f8_e4m3_rn(std::ldexp(vals[j], -e));
            }
            out.insert(out.end(), blk, blk + 132);
        }
    }
    return out;
}

void test_e4m3_round() {
    check(f64_to_f8_e4m3_rn(0.0) == 0x00u && f64_to_f8_e4m3_rn(-0.0) == 0x00u, "e4m3: +/-0 -> 0x00");
    check(f64_to_f8_e4m3_rn(std::ldexp(0.5, -9)) == 0x00u && f64_to_f8_e4m3_rn(std::ldexp(0.5 + 1e-6, -9)) == 0x01u &&
          f64_to_f8_e4m3_rn(std::ldexp(1.5, -9)) == 0x02u && f64_to_f8_e4m3_rn(std::ldexp(2.5, -9)) == 0x02u &&
          f64_to_f8_e4m3_rn(std::ldexp(7.5, -9)) == 0x08u, "e4m3: subnormal ties-to-even & min-normal promotion");
    check(f64_to_f8_e4m3_rn(1.0) == 0x38u && f64_to_f8_e4m3_rn(-1.0) == 0xB8u &&
          f64_to_f8_e4m3_rn(1.0625) == 0x38u && f64_to_f8_e4m3_rn(1.1875) == 0x3Au, "e4m3: normal ties-to-even");
    check(f64_to_f8_e4m3_rn(448.0) == 0x7Eu && f64_to_f8_e4m3_rn(1e9) == 0x7Eu && f64_to_f8_e4m3_rn(-1e9) == 0xFEu &&
          f64_to_f8_e4m3_rn(std::numeric_limits<double>::infinity()) == 0x7Eu &&
          f64_to_f8_e4m3_rn(std::numeric_limits<double>::quiet_NaN()) == 0x7Du, "e4m3: saturation, inf & NaN");
}

void test_mxfp4_and_nvfp4(std::mt19937& rng) {
    std::string err;
    {
        const RepackSpec sp{RepackMode::Mxfp4Type39, 64, 96, false, {}, 1.0f};
        auto gc = rand_bytes(rng, 96 * 32, 0, 255), gs = rand_bytes(rng, 96 * 2, 0, 254);
        auto uc = rand_bytes(rng, 96 * 32, 0, 255), us = rand_bytes(rng, 96 * 2, 0, 254);
        auto dc = rand_bytes(rng, 64 * 48, 0, 255), ds = rand_bytes(rng, 64 * 3, 0, 254);
        std::vector<uint8_t> raw, got((size_t) repack_blob_bytes(sp)), exp;
        for (const auto* v : {&gc, &gs, &uc, &us, &dc, &ds}) raw.insert(raw.end(), v->begin(), v->end());
        for (auto v : {ref_mxfp4(gc.data(), gs.data(), 96, 64), ref_mxfp4(uc.data(), us.data(), 96, 64),
                       ref_mxfp4(dc.data(), ds.data(), 64, 96)}) exp.insert(exp.end(), v.begin(), v.end());
        check(raw.size() == repack_raw_bytes(sp) && repack_expert_blob(sp, raw.data(), raw.size(), got.data(), err) &&
              got == exp, "mxfp4: Type-39 byte-exact parity");
    }
    for (int variant = 0; variant < 3; ++variant) {
        const RepackSpec sp{variant == 2 ? RepackMode::Nvfp4Type40FusedEvenOdd : RepackMode::Nvfp4Type40,
                            128, 64, variant == 1, {0.125f, 0.25f, 0.375f, 0.0f}, 1.0f};
        auto gc = rand_bytes(rng, 64 * 64, 0, 255), gs = rand_bytes(rng, 64 * 8, 0x08, 0x76);
        auto uc = rand_bytes(rng, 64 * 64, 0, 255), us = rand_bytes(rng, 64 * 8, 0x08, 0x76);
        auto dc = rand_bytes(rng, 128 * 32, 0, 255), ds = rand_bytes(rng, 128 * 4, 0x08, 0x76);
        std::vector<uint8_t> raw, got((size_t) repack_blob_bytes(sp)), exp;
        if (variant == 0) for (const auto* v : {&gc, &gs, &uc, &us, &dc, &ds}) raw.insert(raw.end(), v->begin(), v->end());
        else if (variant == 1) for (const auto* v : {&gc, &uc, &gs, &us, &dc, &ds}) raw.insert(raw.end(), v->begin(), v->end());
        else {
            for (int r = 0; r < 64; ++r) { raw.insert(raw.end(), gc.begin() + r * 64, gc.begin() + (r + 1) * 64); raw.insert(raw.end(), uc.begin() + r * 64, uc.begin() + (r + 1) * 64); }
            for (int r = 0; r < 64; ++r) { raw.insert(raw.end(), gs.begin() + r * 8, gs.begin() + (r + 1) * 8); raw.insert(raw.end(), us.begin() + r * 8, us.begin() + (r + 1) * 8); }
            raw.insert(raw.end(), dc.begin(), dc.end()); raw.insert(raw.end(), ds.begin(), ds.end());
        }
        for (auto v : {ref_nvfp4(gc.data(), 64, gs.data(), 8, 64, 128, 1), ref_nvfp4(uc.data(), 64, us.data(), 8, 64, 128, 1),
                       ref_nvfp4(dc.data(), 32, ds.data(), 4, 128, 64, 1)}) exp.insert(exp.end(), v.begin(), v.end());
        exp.resize(exp.size() + 16); std::memcpy(exp.data() + exp.size() - 16, sp.ws2, 16);
        check(repack_expert_blob_cb(&sp, raw.data(), raw.size(), got.data(), err) && got == exp,
              variant == 0 ? "nvfp4: 2D Type-40 byte-exact" : variant == 1 ? "nvfp4: 3D half-split Type-40 byte-exact" : "nvfp4: 3D even/odd Type-40 byte-exact");
    }
}

void test_mxfp8(std::mt19937& rng) {
    std::string err;
    auto e4 = [&](size_t n) { auto b = rand_bytes(rng, n, 0, 255); for (uint8_t& x : b) if ((x & 0x7Fu) == 0x7Fu) x &= 0xFEu; return b; };
    for (int tc = 0; tc < 4; ++tc) {
        const float pes = tc == 0 ? 1.0f : tc == 1 ? 4.0f : tc == 2 ? 4.0f : 1.375f;
        const RepackSpec sp{RepackMode::Mxfp8Type46, 128, 96, tc % 2 == 1, {}, pes};
        auto gc = e4(96 * 128), gs = rand_bytes(rng, 96 * 4, 100, 140), uc = e4(96 * 128), us = rand_bytes(rng, 96 * 4, 100, 140);
        auto dc = e4(128 * 96), ds = rand_bytes(rng, 128 * 3, 100, 140);
        if (tc == 1) std::memset(dc.data(), 0, 32);
        if (tc == 2) ds[0] = 254u;
        std::vector<uint8_t> raw, got((size_t) repack_blob_bytes(sp)), exp;
        if (sp.fused_gu) for (const auto* v : {&gc, &uc, &gs, &us, &dc, &ds}) raw.insert(raw.end(), v->begin(), v->end());
        else for (const auto* v : {&gc, &gs, &uc, &us, &dc, &ds}) raw.insert(raw.end(), v->begin(), v->end());
        auto eg = ref_mxfp8(gc.data(), 128, gs.data(), 4, 96, 128, 128, 1, 1.0);
        auto eu = ref_mxfp8(uc.data(), 128, us.data(), 4, 96, 128, 128, 1, 1.0);
        auto ed = ref_mxfp8(dc.data(), 96, ds.data(), 3, 128, 96, 128, 1, tc == 1 ? 1.0 : (double) pes);
        if (tc == 1) for (int r = 0; r < 128; ++r) for (int g = 0; g < 3; ++g) ed[(size_t) r * 132 + g] = (r == 0 && g == 0) ? 0u : (uint8_t) (ds[(size_t) r * 3 + g] + 2);
        for (const auto* v : {&eg, &eu, &ed}) exp.insert(exp.end(), v->begin(), v->end());
        check(repack_expert_blob(sp, raw.data(), raw.size(), got.data(), err) && got == exp,
              tc == 0 ? "mxfp8: pad128 identity" : tc == 1 ? "mxfp8: pow2 shift + zero-group" : tc == 2 ? "mxfp8: pow2 overflow fallback" : "mxfp8: non-pow2 FP64 requant + pad128");
    }
    const RepackSpec sp{RepackMode::Mxfp8Type46FusedEvenOdd, 128, 128, false, {}, 1.0f};
    auto gc = e4(128 * 128), gs = rand_bytes(rng, 128 * 4, 100, 140), uc = e4(128 * 128), us = rand_bytes(rng, 128 * 4, 100, 140);
    auto dc = e4(128 * 128), ds = rand_bytes(rng, 128 * 4, 100, 140);
    std::vector<uint8_t> raw, got((size_t) repack_blob_bytes(sp)), exp;
    for (int r = 0; r < 128; ++r) { raw.insert(raw.end(), gc.begin() + r * 128, gc.begin() + (r + 1) * 128); raw.insert(raw.end(), uc.begin() + r * 128, uc.begin() + (r + 1) * 128); }
    for (int r = 0; r < 128; ++r) { raw.insert(raw.end(), gs.begin() + r * 4, gs.begin() + (r + 1) * 4); raw.insert(raw.end(), us.begin() + r * 4, us.begin() + (r + 1) * 4); }
    raw.insert(raw.end(), dc.begin(), dc.end()); raw.insert(raw.end(), ds.begin(), ds.end());
    for (auto v : {ref_mxfp8(gc.data(), 128, gs.data(), 4, 128, 128, 128, 1, 1.0), ref_mxfp8(uc.data(), 128, us.data(), 4, 128, 128, 128, 1, 1.0),
                   ref_mxfp8(dc.data(), 128, ds.data(), 4, 128, 128, 128, 1, 1.0)}) exp.insert(exp.end(), v.begin(), v.end());
    check(repack_expert_blob(sp, raw.data(), raw.size(), got.data(), err) && got == exp, "mxfp8: 3D even/odd Type-46 byte-exact");
}

void test_negatives() {
    std::string err; uint8_t dummy[16]{};
    check(!repack_expert_blob_cb(nullptr, dummy, 16, dummy, err), "neg: null cb ctx rejected");
    {
        const RepackSpec sp{RepackMode::Mxfp4Type39, 64, 64, false, {}, 1.0f};
        std::vector<uint8_t> raw((size_t) repack_raw_bytes(sp), 0), dst((size_t) repack_blob_bytes(sp), 0);
        raw[64 * 32] = 0xFFu;
        check(!repack_expert_blob(sp, raw.data(), raw.size(), dst.data(), err) &&
              !repack_expert_blob(sp, raw.data(), raw.size() - 1, dst.data(), err), "neg: MXFP4 NaN E8M0 & bad size");
    }
    {
        const RepackSpec sp{RepackMode::Nvfp4Type40, 64, 64, false, {1.0f, 1.0f, 1.0f, 0.0f}, 1.0f};
        std::vector<uint8_t> raw((size_t) repack_raw_bytes(sp), 0), dst((size_t) repack_blob_bytes(sp), 0);
        raw[64 * 32] = 0x7Fu; const bool a = !repack_expert_blob(sp, raw.data(), raw.size(), dst.data(), err);
        raw[64 * 32] = 0x80u; const bool b = !repack_expert_blob(sp, raw.data(), raw.size(), dst.data(), err);
        RepackSpec bad_s = sp; bad_s.ws2[2] = 0.0f; raw[64 * 32] = 0x38u;
        check(a && b && !repack_expert_blob(bad_s, raw.data(), raw.size(), dst.data(), err), "neg: NVFP4 bad UE4M3 & tail");
    }
    {
        const RepackSpec sp{RepackMode::Mxfp8Type46, 128, 64, false, {}, 1.0f};
        std::vector<uint8_t> raw((size_t) repack_raw_bytes(sp), 0), dst((size_t) repack_blob_bytes(sp), 0);
        raw[0] = 0x7Fu; const bool a = !repack_expert_blob(sp, raw.data(), raw.size(), dst.data(), err);
        raw[0] = 0u; raw[64 * 128] = 0xFFu; const bool b = !repack_expert_blob(sp, raw.data(), raw.size(), dst.data(), err);
        RepackSpec bad_p = sp; bad_p.per_expert_scale = -1.0f; raw[64 * 128] = 127u;
        check(a && b && !repack_expert_blob(bad_p, raw.data(), raw.size(), dst.data(), err), "neg: MXFP8 NaN & bad scale");
    }
}
}  // namespace

int main() {
    std::mt19937 rng(2026);
    test_e4m3_round(); test_mxfp4_and_nvfp4(rng); test_mxfp8(rng); test_negatives();
    std::printf("%s\n", g_fail ? "FAILED" : "safetensors_repack_test: ok");
    return g_fail ? 1 : 0;
}
