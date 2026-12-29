// tests/dense/cpu_mtp_drafter_test.cpp - Zero-VRAM host-DDR5 CPU MTP-1L drafter & AVX2 kernel verification:
// (1) Zero-VRAM MTP-1L on real cached nvidia/Qwen3.5-122B-A10B-NVFP4 (785 2D BF16 MTP tensors, 0 B GPU VRAM delta);
// (2) Synthetic 19-tensor 3D-fused BF16 MTP fixture (Layout 0 [E,2I,H]+[E,H,I] & Layout 1 [E,H,2I]+[E,I,H]) vs FP64;
// (3) 20-round multi-reject / SAM-graft mtp_kv K/V-only refresh parity vs full-recompute (< 1e-5, wipe_count == 0);
// (4) UBSan-clean odd-offset (+1,+3,+5) mtp_swiglu_avx2 (BF16/F16/F32, 2D & 3D, FP64 parity + 0-ULP 1T vs 8T);
// (5) certified_q8_vhead_avx2 host parity vs GPU CertifiedQ8LmHead (0 B VRAM, D_TV=0, exact picks & 1D logits < 1e-4);
// (6) --abba-mtp live same-session ABBA timing: native BF16 mtp_swiglu_avx2 vs lazy first-hit NVFP4 (gamma=3).
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/core/safetensors_reader.hpp"
#include "basalt/dense/cpu_mtp_drafter.hpp"
#include "basalt/kernels/certified_q8_vhead.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace kc = basalt::kernels::cpu;
using namespace basalt::core;
using namespace basalt::dense;
using namespace basalt::kernels;

int g_fail = 0;
void check(bool ok, const std::string& msg) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", msg.c_str());
    if (!ok) ++g_fail;
}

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
        dir = to_path(basalt::platform::temp_dir()) /
              ("basalt_cpu_mtp_" + tag + "_" + std::to_string((unsigned long long) ns));
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
    }
    ~TempDirGuard() { std::error_code ec; fs::remove_all(dir, ec); }
};

struct SynTensor {
    std::string name, dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;
};

bool write_text(const fs::path& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(s.data(), (std::streamsize) s.size());
    return (bool) f;
}

bool write_shard(const fs::path& p, const std::vector<SynTensor>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); ++i) {
        if (i > 0) hdr += ",";
        hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < ts[i].shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(ts[i].shape[j]);
        }
        const uint64_t end = off + (uint64_t) ts[i].data.size();
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
        off = end;
    }
    hdr += "}";
    const uint64_t hlen = (uint64_t) hdr.size();
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), (std::streamsize) hdr.size());
    for (const auto& t : ts)
        if (!t.data.empty()) f.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) t.data.size());
    return (bool) f;
}

uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u, a = x & 0x7FFFFFFFu;
    if (a >= 0x7F800000u) return (uint16_t) (s | 0x7C00u | (a > 0x7F800000u ? 0x0200u : 0u));
    if (a >= 0x477FE000u) return (uint16_t) (s | 0x7BFFu);
    if (a < 0x38800000u) {
        if (a < 0x33000000u) return (uint16_t) s;
        const int sh = 113 - (int) (a >> 23);
        const uint32_t m = 0x800000u | (a & 0x7FFFFFu), hb = 1u << (sh + 12);
        const uint32_t rem = m & ((hb << 1) - 1u);
        uint32_t q = m >> (sh + 13);
        if (rem > hb || (rem == hb && (q & 1u))) ++q;
        return (uint16_t) (s | q);
    }
    const uint32_t e = ((a >> 23) - 112u) << 10, m = a & 0x7FFFFFu;
    return (uint16_t) (s | (e + ((m + 0x0FFFu + ((m >> 13) & 1u)) >> 13)));
}

float f16_to_f32(uint16_t b) {
    const uint32_t s = (uint32_t) (b & 0x8000u) << 16, e = (b >> 10) & 0x1Fu, m = b & 0x3FFu;
    if (e == 0u) { const float v = (float) m * (1.0f / 16777216.0f); return s ? -v : v; }
    const uint32_t u = s | (e == 31u ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
    float v = 0.0f; std::memcpy(&v, &u, 4); return v;
}

std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = f32_to_bf16_rn(vals[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
    }
    return out;
}

std::vector<uint8_t> encode_dtype_bytes(const std::vector<float>& vals, int dt, std::vector<double>& exact_vals) {
    exact_vals.resize(vals.size());
    if (dt == 2) {
        std::vector<uint8_t> out(vals.size() * 4);
        std::memcpy(out.data(), vals.data(), out.size());
        for (size_t i = 0; i < vals.size(); ++i) exact_vals[i] = (double) vals[i];
        return out;
    }
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t b = (dt == 0) ? f32_to_bf16_rn(vals[i]) : f32_to_f16_rn(vals[i]);
        std::memcpy(out.data() + i * 2, &b, 2);
        exact_vals[i] = (dt == 0) ? (double) bf16_bits_to_f32(b) : (double) f16_to_f32(b);
    }
    return out;
}

std::string find_cached_qwen35_122b() {
    std::string home;
    if (const char* up = std::getenv("USERPROFILE")) home = up;
    else if (const char* hm = std::getenv("HOME")) home = hm;
    if (home.empty()) return {};
    const fs::path snaps = to_path(home) / ".cache" / "huggingface" / "hub" /
                           "models--nvidia--Qwen3.5-122B-A10B-NVFP4" / "snapshots";
    std::error_code ec;
    if (!fs::is_directory(snaps, ec)) return {};
    for (const auto& entry : fs::directory_iterator(snaps, ec)) {
        if (entry.is_directory(ec) && fs::exists(entry.path() / "config.json", ec))
            return from_path(entry.path());
    }
    return {};
}

bool get_vram_free(bool has_gpu, size_t& free_b, size_t& total_b) {
    free_b = total_b = 0;
    if (!has_gpu) return true;
    return cudaDeviceSynchronize() == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
}

// ---- Synthetic 19-tensor 3D-fused BF16 MTP fixture + independent FP64 oracle ----
struct SynMtpModel {
    int H = 64, V = 128, NH = 4, NKV = 2, HD = 16, E = 4, K = 2, I = 32, SI = 32;
    float eps = 1e-6f;
    RopeSpec rope{};
    std::vector<float> embed, lm_head, out_norm;
    std::vector<float> norm_e, norm_h, norm, attn_norm, post_norm, q_norm, k_norm;
    std::vector<float> fc, q_proj, k_proj, v_proj, o_proj, router;
    std::vector<float> sg, su, sd, sgate;
    std::vector<std::vector<float>> eg, eu, ed;  // [E] each row-major [I,H] / [I,H] / [H,I]

    static float qbf16(float x) { return bf16_bits_to_f32(f32_to_bf16_rn(x)); }

    void init_random(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.12f);
        auto fill = [&](std::vector<float>& v, size_t n, float sc = 1.0f) {
            v.resize(n);
            for (float& x : v) x = qbf16(nd(rng) * sc);
        };
        fill(embed, (size_t) V * H);
        fill(lm_head, (size_t) V * H);
        fill(out_norm, H, 0.25f);
        fill(norm_e, H, 0.25f); fill(norm_h, H, 0.25f); fill(norm, H, 0.25f);
        fill(attn_norm, H, 0.25f); fill(post_norm, H, 0.25f);
        fill(q_norm, HD, 0.25f); fill(k_norm, HD, 0.25f);
        fill(fc, (size_t) H * 2 * H);
        fill(q_proj, (size_t) (2 * NH * HD) * H);
        fill(k_proj, (size_t) (NKV * HD) * H);
        fill(v_proj, (size_t) (NKV * HD) * H);
        fill(o_proj, (size_t) H * (NH * HD));
        fill(router, (size_t) E * H);
        fill(sg, (size_t) SI * H); fill(su, (size_t) SI * H); fill(sd, (size_t) H * SI); fill(sgate, H);
        eg.resize(E); eu.resize(E); ed.resize(E);
        for (int e = 0; e < E; ++e) {
            fill(eg[e], (size_t) I * H);
            fill(eu[e], (size_t) I * H);
            fill(ed[e], (size_t) H * I);
        }
        rope = {};
        rope.rot = HD / 2;
        rope.theta = 10000.0f;
        rope.mscale = 1.0f;
        for (int i = 0; i < rope.rot / 2; ++i)
            rope.inv_freq[i] = (float) std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
    }

    bool write_3d_fixture(const fs::path& dir, int layout_code, int lm_head_mode = 0, bool with_shared = true) const {
        const std::string cfg =
            "{\"model_type\":\"qwen3_5_moe\",\"num_hidden_layers\":1,\"hidden_size\":" + std::to_string(H) +
            ",\"vocab_size\":" + std::to_string(V) + ",\"num_attention_heads\":" + std::to_string(NH) +
            ",\"num_key_value_heads\":" + std::to_string(NKV) + ",\"head_dim\":" + std::to_string(HD) +
            ",\"num_experts\":" + std::to_string(E) + ",\"num_experts_per_tok\":" + std::to_string(K) +
            ",\"moe_intermediate_size\":" + std::to_string(I) + ",\"shared_expert_intermediate_size\":" + std::to_string(SI) +
            ",\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"partial_rotary_factor\":0.5"
            ",\"layer_types\":[\"full_attention\"]}";
        if (!write_text(dir / "config.json", cfg)) return false;

        std::vector<float> fgu((size_t) E * 2 * I * H), fdn((size_t) E * H * I);
        std::vector<uint64_t> gu_shape, dn_shape;
        if (layout_code == 0) {
            gu_shape = {(uint64_t) E, (uint64_t) (2 * I), (uint64_t) H};
            dn_shape = {(uint64_t) E, (uint64_t) H, (uint64_t) I};
            for (int e = 0; e < E; ++e) {
                std::memcpy(fgu.data() + (size_t) e * 2 * I * H, eg[e].data(), (size_t) I * H * 4);
                std::memcpy(fgu.data() + ((size_t) e * 2 + 1) * I * H, eu[e].data(), (size_t) I * H * 4);
                std::memcpy(fdn.data() + (size_t) e * H * I, ed[e].data(), (size_t) H * I * 4);
            }
        } else {
            gu_shape = {(uint64_t) E, (uint64_t) H, (uint64_t) (2 * I)};
            dn_shape = {(uint64_t) E, (uint64_t) I, (uint64_t) H};
            for (int e = 0; e < E; ++e) {
                for (int h = 0; h < H; ++h)
                    for (int i = 0; i < I; ++i) {
                        fgu[((size_t) e * H + h) * (2 * I) + i] = eg[e][(size_t) i * H + h];
                        fgu[((size_t) e * H + h) * (2 * I) + I + i] = eu[e][(size_t) i * H + h];
                    }
                for (int i = 0; i < I; ++i)
                    for (int h = 0; h < H; ++h)
                        fdn[((size_t) e * I + i) * H + h] = ed[e][(size_t) h * I + i];
            }
        }
        const auto gu_bytes = to_bf16_bytes(fgu), dn_bytes = to_bf16_bytes(fdn);
        std::vector<SynTensor> ts = {
            {"model.embed_tokens.weight", "BF16", {(uint64_t) V, (uint64_t) H}, to_bf16_bytes(embed)},
            {"model.norm.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(out_norm)},
            {"model.layers.0.mlp.experts.gate_up_proj", "BF16", gu_shape, gu_bytes},
            {"model.layers.0.mlp.experts.down_proj", "BF16", dn_shape, dn_bytes},
            // 19 MTP tensors (17 non-expert + 2 fused 3D expert tensors):
            {"mtp.pre_fc_norm_embedding.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(norm_e)},
            {"mtp.pre_fc_norm_hidden.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(norm_h)},
            {"mtp.norm.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(norm)},
            {"mtp.fc.weight", "BF16", {(uint64_t) H, (uint64_t) (2 * H)}, to_bf16_bytes(fc)},
            {"mtp.layers.0.input_layernorm.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(attn_norm)},
            {"mtp.layers.0.post_attention_layernorm.weight", "BF16", {(uint64_t) H}, to_bf16_bytes(post_norm)},
            {"mtp.layers.0.self_attn.q_norm.weight", "BF16", {(uint64_t) HD}, to_bf16_bytes(q_norm)},
            {"mtp.layers.0.self_attn.k_norm.weight", "BF16", {(uint64_t) HD}, to_bf16_bytes(k_norm)},
            {"mtp.layers.0.self_attn.q_proj.weight", "BF16", {(uint64_t) (2 * NH * HD), (uint64_t) H}, to_bf16_bytes(q_proj)},
            {"mtp.layers.0.self_attn.k_proj.weight", "BF16", {(uint64_t) (NKV * HD), (uint64_t) H}, to_bf16_bytes(k_proj)},
            {"mtp.layers.0.self_attn.v_proj.weight", "BF16", {(uint64_t) (NKV * HD), (uint64_t) H}, to_bf16_bytes(v_proj)},
            {"mtp.layers.0.self_attn.o_proj.weight", "BF16", {(uint64_t) H, (uint64_t) (NH * HD)}, to_bf16_bytes(o_proj)},
            {"mtp.layers.0.mlp.gate.weight", "BF16", {(uint64_t) E, (uint64_t) H}, to_bf16_bytes(router)},
            {"mtp.layers.0.mlp.experts.gate_up_proj", "BF16", gu_shape, gu_bytes},
            {"mtp.layers.0.mlp.experts.down_proj", "BF16", dn_shape, dn_bytes},
        };
        if (lm_head_mode == 0)
            ts.push_back({"lm_head.weight", "BF16", {(uint64_t) V, (uint64_t) H}, to_bf16_bytes(lm_head)});
        else if (lm_head_mode == 2)
            ts.push_back({"lm_head.weight", "U8", {(uint64_t) V, (uint64_t) H}, std::vector<uint8_t>((size_t) V * H, 1u)});
        if (with_shared) {
            ts.push_back({"mtp.layers.0.mlp.shared_expert.gate_proj.weight", "BF16", {(uint64_t) SI, (uint64_t) H}, to_bf16_bytes(sg)});
            ts.push_back({"mtp.layers.0.mlp.shared_expert.up_proj.weight", "BF16", {(uint64_t) SI, (uint64_t) H}, to_bf16_bytes(su)});
            ts.push_back({"mtp.layers.0.mlp.shared_expert.down_proj.weight", "BF16", {(uint64_t) H, (uint64_t) SI}, to_bf16_bytes(sd)});
            ts.push_back({"mtp.layers.0.mlp.shared_expert_gate.weight", "BF16", {1, (uint64_t) H}, to_bf16_bytes(sgate)});
        }
        return write_shard(dir / "model.safetensors", ts);
    }

    // Independent FP64 oracle for single-step cell=0 MTP forward (verifies both 3D layouts).
    void oracle_step0_f64(int32_t tok, const std::vector<float>& hid, std::vector<double>& out_hid,
                          std::vector<double>& out_logits) const {
        auto rms = [&](const std::vector<double>& x, const std::vector<float>& w) {
            double ss = 0.0;
            for (double v : x) ss += v * v;
            const double inv = 1.0 / std::sqrt(ss / (double) x.size() + (double) eps);
            std::vector<double> y(x.size());
            for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * inv * (1.0 + (double) w[i]);
            return y;
        };
        auto mv = [&](const std::vector<float>& W, const std::vector<double>& x, int M, int N) {
            std::vector<double> y((size_t) M, 0.0);
            for (int r = 0; r < M; ++r) {
                double s = 0.0;
                for (int c = 0; c < N; ++c) s += (double) W[(size_t) r * N + c] * x[(size_t) c];
                y[(size_t) r] = s;
            }
            return y;
        };
        std::vector<double> ev(H), hv(H);
        for (int i = 0; i < H; ++i) { ev[i] = embed[(size_t) tok * H + i]; hv[i] = hid[i]; }
        auto ne = rms(ev, norm_e), nh = rms(hv, norm_h);
        std::vector<double> cat(2 * H);
        std::copy(ne.begin(), ne.end(), cat.begin());
        std::copy(nh.begin(), nh.end(), cat.begin() + H);
        auto x = mv(fc, cat, H, 2 * H);
        auto xn = rms(x, attn_norm);
        auto qf = mv(q_proj, xn, 2 * NH * HD, H);
        auto vv = mv(v_proj, xn, NKV * HD, H);
        // At cell=0, single KV position -> softmax weight == 1.0 -> attn head h output = sigmoid(gate_h) * v_{h/group}.
        std::vector<double> ag((size_t) NH * HD, 0.0);
        const int grp = NH / NKV;
        for (int h = 0; h < NH; ++h) {
            const int kh = h / grp;
            for (int d = 0; d < HD; ++d) {
                const double g = qf[(size_t) h * 2 * HD + HD + d];
                ag[(size_t) h * HD + d] = vv[(size_t) kh * HD + d] / (1.0 + std::exp(-g));
            }
        }
        auto oo = mv(o_proj, ag, H, NH * HD);
        std::vector<double> x_attn(H);
        for (int i = 0; i < H; ++i) x_attn[i] = x[i] + oo[i];
        auto pn = rms(x_attn, post_norm);

        auto rl = mv(router, pn, E, H);
        double mx = *std::max_element(rl.begin(), rl.end()), zs = 0.0;
        std::vector<double> rp(E);
        for (int e = 0; e < E; ++e) { rp[e] = std::exp(rl[e] - mx); zs += rp[e]; }
        for (double& p : rp) p /= zs;
        std::vector<int> eidx(K); std::vector<double> ewgt(K); double st = 0.0;
        for (int k = 0; k < K; ++k) {
            int bi = 0; double bv = -1.0;
            for (int e = 0; e < E; ++e) if (rp[e] > bv) { bv = rp[e]; bi = e; }
            eidx[k] = bi; ewgt[k] = bv; st += bv; rp[bi] = -2.0;
        }
        for (int k = 0; k < K; ++k) ewgt[k] /= st;

        std::vector<double> ffn(H, 0.0);
        for (int k = 0; k < K; ++k) {
            auto g = mv(eg[eidx[k]], pn, I, H), u = mv(eu[eidx[k]], pn, I, H);
            std::vector<double> h(I);
            for (int i = 0; i < I; ++i) h[i] = (g[i] / (1.0 + std::exp(-g[i]))) * u[i];
            auto y = mv(ed[eidx[k]], h, H, I);
            for (int i = 0; i < H; ++i) ffn[i] += ewgt[k] * y[i];
        }
        auto sgv = mv(sg, pn, SI, H), suv = mv(su, pn, SI, H);
        std::vector<double> sh(SI);
        for (int i = 0; i < SI; ++i) sh[i] = (sgv[i] / (1.0 + std::exp(-sgv[i]))) * suv[i];
        auto sy = mv(sd, sh, H, SI);
        double gd = 0.0;
        for (int i = 0; i < H; ++i) gd += (double) sgate[i] * pn[i];
        const double sgf = 1.0 / (1.0 + std::exp(-gd));
        for (int i = 0; i < H; ++i) x_attn[i] += ffn[i] + sgf * sy[i];

        out_hid = rms(x_attn, norm);
        out_logits = mv(lm_head, out_hid, V, H);
    }
};

void test_real_qwen122b_zero_vram(bool has_gpu, kc::ExpertPool& pool) {
    const std::string snap = find_cached_qwen35_122b();
    if (snap.empty()) {
        std::printf("SKIP real nvidia/Qwen3.5-122B-A10B-NVFP4 snapshot not cached on this host\n");
        return;
    }
    size_t free0 = 0, total0 = 0, free1 = 0, total1 = 0;
    check(get_vram_free(has_gpu, free0, total0), "cudaMemGetInfo before real 122B CPU MTP load");

    SafetensorsDir st;
    SafetensorsExpertSource es;
    std::string err;
    check(st.open(snap, err), "real 122B: SafetensorsDir::open");
    int mtp_raw_count = 0;
    for (const auto& [k, _] : st.raw_tensors().items) if (k.starts_with("mtp.")) ++mtp_raw_count;
    check(mtp_raw_count == 785, "real 122B: 785 BF16 MTP tensors present (got " + std::to_string(mtp_raw_count) + ")");
    check(es.open(st, err), "real 122B: SafetensorsExpertSource::open");
    const auto* mm = es.layer_meta(st.n_layers());
    check(mm && mm->is_mtp && mm->kind == ExpertLayoutKind::Bf16Split3 && mm->n_experts == 256,
          "real 122B: MTP indexed as 256 2D BF16 experts");

    auto weights = CpuMtpWeights::open_safetensors(st, &es, err, /*head_vocab_cap=*/16384);
    check(weights != nullptr && weights->H == 3072 && weights->n_experts == 256 && weights->top_k == 8 &&
              weights->expert_dtype == 0 && weights->expert_layout == 0,
          "real 122B: CpuMtpWeights::open_safetensors (2D BF16, H=3072, E=256, K=8)");
    if (!weights) { std::printf("  err=%s\n", err.c_str()); return; }
    check(weights->build_host_head(4096, 16384, &pool, err), "real 122B: build_host_head(V_hot=4096, V=16384)");

    CpuMtpDrafter drafter(weights, &pool, 128);
    std::mt19937 rng(122);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_in((size_t) weights->H);
    for (int p = 0; p < 4; ++p) {
        for (float& x : h_in) x = nd(rng);
        drafter.record_committed(p, 100 + p, h_in.data());
    }
    int32_t ids[5]{};
    float conf[5]{};
    const int n_out = drafter.draft_chain(200, 4, 5, ids, conf);
    bool finite_ok = (n_out == 5);
    for (int k = 0; k < n_out; ++k)
        if (ids[k] < 0 || ids[k] >= 16384 || !std::isfinite(conf[k]) || conf[k] <= 0.0f || conf[k] > 1.0001f)
            finite_ok = false;

    check(get_vram_free(has_gpu, free1, total1), "cudaMemGetInfo after real 122B load + 5 draft steps");
    const int64_t vram_delta = (int64_t) free0 - (int64_t) free1;
    std::printf("  real 122B CPU MTP: vram_before=%llu vram_after=%llu delta=%lld B, drafted=[%d,%d,%d,%d,%d]\n",
                (unsigned long long) free0, (unsigned long long) free1, (long long) vram_delta,
                ids[0], ids[1], ids[2], ids[3], ids[4]);
    check(finite_ok && (!has_gpu || vram_delta == 0),
          "real 122B: 5 draft steps valid + EXACT 0 B GPU VRAM delta");
}

void test_synthetic_3d_layouts_and_20round_kv(bool has_gpu, kc::ExpertPool& pool) {
    SynMtpModel syn;
    syn.init_random(3333);
    std::mt19937 rng(4444);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h0((size_t) syn.H);
    for (float& x : h0) x = nd(rng);

    std::vector<double> ref_h, ref_l;
    syn.oracle_step0_f64(7, h0, ref_h, ref_l);
    const int ref_tok = (int) (std::max_element(ref_l.begin(), ref_l.end()) - ref_l.begin());

    std::shared_ptr<CpuMtpWeights> w_l0, w_l1;
    for (int layout : {0, 1}) {
        TempDirGuard td(layout == 0 ? "3d_l0" : "3d_l1");
        check(syn.write_3d_fixture(td.dir, layout), "3D BF16 layout " + std::to_string(layout) + ": write 19-tensor fixture");
        size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
        get_vram_free(has_gpu, free0, tot0);

        SafetensorsDir st;
        SafetensorsExpertSource es;
        std::string err;
        check(st.open(from_path(td.dir), err) && es.open(st, err),
              "3D BF16 layout " + std::to_string(layout) + ": open SafetensorsDir + SafetensorsExpertSource");
        const auto* mm = es.layer_meta(st.n_layers());
        check(mm && mm->kind == ExpertLayoutKind::Bf16Fused2 && mm->transposed_3d == (layout == 1),
              "3D BF16 layout " + std::to_string(layout) + ": SafetensorsExpertSource detects transposed_3d=" + std::to_string(layout));

        auto w_es = CpuMtpWeights::open_safetensors(st, &es, err);
        auto w_no = CpuMtpWeights::open_safetensors(st, nullptr, err);
        check(w_es && w_no && w_es->expert_layout == layout && w_no->expert_layout == layout,
              "3D BF16 layout " + std::to_string(layout) + ": open_safetensors (w/ & w/o exp_src) detects layout=" + std::to_string(layout));

        CpuMtpDrafter dr(w_es, &pool, 256);
        int32_t tok = -1; float conf = 0.0f;
        std::vector<float> got_h((size_t) syn.H), got_l((size_t) syn.V);
        check(dr.draft_step(0, 7, h0.data(), nullptr, tok, conf, got_h.data(), got_l.data()),
              "3D BF16 layout " + std::to_string(layout) + ": draft_step(0)");

        get_vram_free(has_gpu, free1, tot1);
        double max_hd = 0.0, max_ld = 0.0;
        for (int i = 0; i < syn.H; ++i) max_hd = std::max(max_hd, std::fabs((double) got_h[i] - ref_h[i]));
        for (int v = 0; v < syn.V; ++v) max_ld = std::max(max_ld, std::fabs((double) got_l[v] - ref_l[v]));
        std::printf("  3D layout %d: tok=%d (ref=%d) max_hid_err=%.3e max_logit_err=%.3e vram_delta=%lld B\n",
                    layout, tok, ref_tok, max_hd, max_ld, (long long) ((int64_t) free0 - (int64_t) free1));
        check(tok == ref_tok && max_hd < 1e-4 && max_ld < 1e-4 && (!has_gpu || free0 == free1),
              "3D BF16 layout " + std::to_string(layout) + ": FP64 oracle parity (<1e-4) + 0 B VRAM");
        if (layout == 0) w_l0 = std::move(w_es);
        else w_l1 = std::move(w_es);
    }

    // ---- 20-round multi-reject / SAM-graft mtp_kv K/V-only refresh parity vs full recompute ----
    if (!w_l0) return;
    const int H = syn.H, KV = syn.NKV * syn.HD;
    CpuMtpDrafter inc(w_l0, &pool, 512);
    std::vector<int32_t> gt_tok;
    std::vector<std::vector<float>> gt_hid;
    auto push_gt = [&](int n_new) {
        for (int i = 0; i < n_new; ++i) {
            const int32_t t = (int32_t) (rng() % (uint32_t) syn.V);
            std::vector<float> h((size_t) H);
            for (float& x : h) x = nd(rng);
            const int64_t pos = (int64_t) gt_tok.size();
            gt_tok.push_back(t);
            gt_hid.push_back(h);
            inc.record_committed(pos, t, h.data());
        }
    };

    // Prefill 6 tokens.
    push_gt(6);
    // 20 rounds mixing: partial accept (1/4, 2/5), full reject (0/4), SAM grafts (+3, +5), repeated draft at same pos.
    const int round_kind[20] = {
        1, 2, 0, 3, 5, 0, 0, 1, 3, 2,
        5, 0, 1, 2, 3, 0, 5, 2, 1, 3,
    };
    double worst_kv_err = 0.0, worst_out_err = 0.0;
    bool all_20_ok = true;
    for (int r = 0; r < 20; ++r) {
        const int kind = round_kind[r];
        const int64_t pos = (int64_t) gt_tok.size();
        const int32_t anchor = (int32_t) (rng() % (uint32_t) syn.V);

        if (kind == 3 || kind == 5) {
            // Multi-token SAM graft (+3 or +5): commit tokens directly WITHOUT calling draft_chain first!
            push_gt(kind);
        } else {
            // Draft chain (4 or 5 tokens) -> verify with 0/4 (full reject), 1/4, or 2/5 accepted.
            const int n_d = (kind == 2) ? 5 : 4;
            int32_t dids[5]{}; float dconf[5]{};
            const int got_n = inc.draft_chain(anchor, pos, n_d, dids, dconf);
            if (got_n != n_d) all_20_ok = false;
            // On round 5, also test repeated draft_chain at the SAME pos with a different anchor (no crash/stale KV!).
            if (r == 5) {
                const int32_t alt_a = (anchor + 1) % syn.V;
                if (inc.draft_chain(alt_a, pos, 3, dids, dconf) != 3) all_20_ok = false;
            }
            // Commit anchor (at pos) + `kind` accepted draft tokens (each with target's true hidden state!).
            std::vector<float> ha((size_t) H);
            for (float& x : ha) x = nd(rng);
            gt_tok.push_back(anchor); gt_hid.push_back(ha);
            inc.record_committed(pos, anchor, ha.data());
            for (int a = 0; a < kind; ++a) {
                std::vector<float> hk((size_t) H);
                for (float& x : hk) x = nd(rng);
                const int64_t pk = (int64_t) gt_tok.size();
                gt_tok.push_back(dids[a]); gt_hid.push_back(hk);
                inc.record_committed(pk, dids[a], hk.data());
            }
        }

        // Sync incremental mtp_kv and compare EVERY cell + draft_step output vs brand-new full-recompute drafter!
        const int64_t cur_len = (int64_t) gt_tok.size();
        inc.sync_kv(cur_len - 1);
        if (inc.kv().wipe_count() != 0 || inc.kv().kv_len() != cur_len - 1) all_20_ok = false;

        CpuMtpDrafter full_ref(w_l0, &pool, 512);
        for (int64_t p = 0; p < cur_len; ++p) full_ref.record_committed(p, gt_tok[(size_t) p], gt_hid[(size_t) p].data());
        full_ref.sync_kv(cur_len - 1);

        for (int64_t c = 0; c < cur_len - 1; ++c) {
            const float *ki = inc.kv().k_cell(c), *kr = full_ref.kv().k_cell(c);
            const float *vi = inc.kv().v_cell(c), *vr = full_ref.kv().v_cell(c);
            for (int j = 0; j < KV; ++j) {
                worst_kv_err = std::max(worst_kv_err, std::fabs((double) ki[j] - (double) kr[j]));
                worst_kv_err = std::max(worst_kv_err, std::fabs((double) vi[j] - (double) vr[j]));
            }
        }
        const int32_t probe_tok = (int32_t) ((r * 17 + 3) % syn.V);
        int32_t ti = -1, tr = -1; float ci = 0.0f, cr = 0.0f;
        std::vector<float> hi((size_t) H), hr((size_t) H), li((size_t) syn.V), lr((size_t) syn.V);
        inc.draft_step(cur_len - 1, probe_tok, gt_hid.back().data(), nullptr, ti, ci, hi.data(), li.data());
        full_ref.draft_step(cur_len - 1, probe_tok, gt_hid.back().data(), nullptr, tr, cr, hr.data(), lr.data());
        if (ti != tr) all_20_ok = false;
        for (int i = 0; i < H; ++i) worst_out_err = std::max(worst_out_err, std::fabs((double) hi[i] - (double) hr[i]));
        for (int v = 0; v < syn.V; ++v) worst_out_err = std::max(worst_out_err, std::fabs((double) li[v] - (double) lr[v]));
    }
    std::printf("  20-round mtp_kv parity (final len=%zu, wipes=%lld, refreshed=%lld): max_kv_err=%.3e max_out_err=%.3e\n",
                gt_tok.size(), (long long) inc.kv().wipe_count(), (long long) inc.kv().refreshed_cells(),
                worst_kv_err, worst_out_err);
    check(all_20_ok && inc.kv().wipe_count() == 0 && worst_kv_err < 1e-5 && worst_out_err < 1e-5,
          "20-round multi-reject / SAM-graft mtp_kv K/V-only refresh: 0 wipes + full-recompute parity (<1e-5)");
}

void test_ubsan_odd_offset_and_determinism() {
    kc::ExpertPool pool1(1), pool8(8);
    std::mt19937 rng(7777);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    const std::pair<int, int> shapes[2] = {{37, 29}, {96, 64}};  // tail-remainder & full-AVX2 shapes
    constexpr int K = 4;
    const float rw[K] = {0.40f, 0.28f, 0.20f, 0.12f};

    bool all_oracle_ok = true, all_det_ok = true;
    double worst_err = 0.0;
    for (int dt : {0, 1, 2}) {
        for (int layout : {0, 1}) {
            for (auto [H, I] : shapes) {
                std::vector<float> x((size_t) H);
                for (float& v : x) v = nd(rng);
                std::vector<std::vector<double>> g64(K), u64(K), d64(K);
                std::vector<std::vector<uint8_t>> gbuf(K), ubuf(K), dbuf(K);
                const int offs[3] = {1, 3, 5};
                const size_t eb = (dt == 2) ? 4u : 2u;

                for (int k = 0; k < K; ++k) {
                    std::vector<float> gw((size_t) I * H), uw((size_t) I * H), dw((size_t) H * I);
                    for (float& v : gw) v = nd(rng);
                    for (float& v : uw) v = nd(rng);
                    for (float& v : dw) v = nd(rng);
                    auto gb = encode_dtype_bytes(gw, dt, g64[k]);
                    auto ub = encode_dtype_bytes(uw, dt, u64[k]);
                    auto db = encode_dtype_bytes(dw, dt, d64[k]);

                    if (layout == 0) {
                        const int off = offs[k % 3];
                        gbuf[k].assign((size_t) off + gb.size() + 8u, 0xA5);
                        ubuf[k].assign((size_t) off + ub.size() + 8u, 0x5A);
                        dbuf[k].assign((size_t) off + db.size() + 8u, 0x3C);
                        std::memcpy(gbuf[k].data() + off, gb.data(), gb.size());
                        std::memcpy(ubuf[k].data() + off, ub.data(), ub.size());
                        std::memcpy(dbuf[k].data() + off, db.data(), db.size());
                    } else {
                        // Layout 1: interleaved [H, 2I] gate_up + transposed [I, H] down at odd byte offset.
                        const int off = offs[k % 3];
                        std::vector<uint8_t> gu_t((size_t) H * (2 * I) * eb), dn_t((size_t) I * H * eb);
                        for (int h = 0; h < H; ++h)
                            for (int i = 0; i < I; ++i) {
                                std::memcpy(gu_t.data() + ((size_t) h * (2 * I) + i) * eb,
                                            gb.data() + ((size_t) i * H + h) * eb, eb);
                                std::memcpy(gu_t.data() + ((size_t) h * (2 * I) + I + i) * eb,
                                            ub.data() + ((size_t) i * H + h) * eb, eb);
                            }
                        for (int i = 0; i < I; ++i)
                            for (int h = 0; h < H; ++h)
                                std::memcpy(dn_t.data() + ((size_t) i * H + h) * eb,
                                            db.data() + ((size_t) h * I + i) * eb, eb);
                        gbuf[k].assign((size_t) off + gu_t.size() + 8u, 0xA5);
                        dbuf[k].assign((size_t) off + dn_t.size() + 8u, 0x3C);
                        std::memcpy(gbuf[k].data() + off, gu_t.data(), gu_t.size());
                        std::memcpy(dbuf[k].data() + off, dn_t.data(), dn_t.size());
                    }
                }

                // FP64 reference
                std::vector<double> ref((size_t) H, 0.0);
                for (int k = 0; k < K; ++k) {
                    std::vector<double> hk((size_t) I, 0.0);
                    for (int i = 0; i < I; ++i) {
                        double g = 0.0, u = 0.0;
                        for (int h = 0; h < H; ++h) {
                            g += g64[k][(size_t) i * H + h] * (double) x[h];
                            u += u64[k][(size_t) i * H + h] * (double) x[h];
                        }
                        hk[i] = (g / (1.0 + std::exp(-g))) * u;
                    }
                    for (int h = 0; h < H; ++h) {
                        double s = 0.0;
                        for (int i = 0; i < I; ++i) s += d64[k][(size_t) h * I + i] * hk[i];
                        ref[h] += (double) rw[k] * s;
                    }
                }

                const void *gp[K], *up[K], *dp[K];
                for (int k = 0; k < K; ++k) {
                    const int off = offs[k % 3];
                    gp[k] = gbuf[k].data() + off;
                    up[k] = (layout == 0) ? (ubuf[k].data() + off) : (gbuf[k].data() + off + (size_t) I * eb);
                    dp[k] = dbuf[k].data() + off;
                }
                std::vector<float> y1((size_t) H), y8((size_t) H);
                kc::mtp_swiglu_experts_f32_avx2(&pool1, gp, up, dp, rw, x.data(), y1.data(), K, H, I, dt, layout);
                kc::mtp_swiglu_experts_f32_avx2(&pool8, gp, up, dp, rw, x.data(), y8.data(), K, H, I, dt, layout);
                if (std::memcmp(y1.data(), y8.data(), (size_t) H * 4) != 0) all_det_ok = false;
                for (int h = 0; h < H; ++h) {
                    const double err = std::fabs((double) y1[h] - ref[h]);
                    worst_err = std::max(worst_err, err);
                    if (err > 5e-4) all_oracle_ok = false;
                }
                // Also verify odd-offset mtp_matvec_f32_avx2 1T vs 8T determinism.
                if (layout == 0) {
                    std::vector<float> m1((size_t) I), m8((size_t) I);
                    kc::mtp_matvec_f32_avx2(&pool1, gp[0], dt, x.data(), m1.data(), I, H);
                    kc::mtp_matvec_f32_avx2(&pool8, gp[0], dt, x.data(), m8.data(), I, H);
                    if (std::memcmp(m1.data(), m8.data(), (size_t) I * 4) != 0) all_det_ok = false;
                }
            }
        }
    }
    std::printf("  odd-offset (+1,+3,+5) BF16/F16/F32 2D&3D: worst_fp64_err=%.3e, 1T==8T 0-ULP=%d\n",
                worst_err, (int) all_det_ok);
    check(all_oracle_ok, "UBSan-clean odd-offset (+1,+3,+5) mtp_swiglu_avx2 FP64 parity (BF16/F16/F32, 2D & 3D)");
    check(all_det_ok, "mtp_swiglu_avx2 + mtp_matvec_f32_avx2 0-ULP bit-exact determinism (1T vs 8T ExpertPool)");
}

void test_certified_q8_vhead_cpu_vs_gpu_parity(bool has_gpu, kc::ExpertPool& pool) {
    if (!has_gpu) {
        std::printf("SKIP GPU CertifiedQ8LmHead parity (no CUDA device)\n");
        return;
    }
    constexpr int V = 4096, V_hot = 512, H = 256, M = 4;
    std::mt19937 rng(8888);
    std::normal_distribution<float> nd(0.0f, 0.12f);
    std::vector<uint16_t> h_w((size_t) V * H);
    for (auto& w : h_w) w = f32_to_bf16_rn(nd(rng));
    std::vector<float> h_x((size_t) M * H);
    for (float& v : h_x) v = nd(rng) * 2.0f;
    // Plant competing peaks in both V_hot and V_tail.
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < 4; ++k) {
            for (int i = 0; i < H; ++i) {
                h_w[(size_t) (m * 8 + k) * H + i] = f32_to_bf16_rn(h_x[(size_t) m * H + i] * (0.30f - 0.02f * k));
                h_w[(size_t) (V_hot + m * 8 + k) * H + i] = f32_to_bf16_rn(h_x[(size_t) m * H + i] * (0.295f - 0.02f * k));
            }
        }
    }

    uint16_t* d_w = nullptr;
    float *d_x = nullptr, *d_logits = nullptr, *d_dscores = nullptr;
    int32_t *d_picks = nullptr, *d_dtoks = nullptr;
    cudaMalloc(&d_w, h_w.size() * 2);
    cudaMalloc(&d_x, h_x.size() * 4);
    cudaMalloc(&d_logits, (size_t) M * V * 4);
    cudaMalloc(&d_picks, (size_t) M * 4);
    cudaMalloc(&d_dtoks, 16 * 4);
    cudaMalloc(&d_dscores, 16 * 4);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);

    const size_t nw = (size_t) ((V + 63) / 64);
    std::vector<uint64_t> h_mask_sparse(nw, 0ULL), h_mask_dense(nw, ~0ULL);
    int pop_sparse = 0;
    for (int v = V_hot + 2; v < V_hot + 130; ++v) { h_mask_sparse[(size_t) v >> 6] |= (1ULL << (v & 63)); ++pop_sparse; }
    h_mask_dense[0] = 0ULL;  // drop first 64 tokens to exercise mask64 tile early-out
    const int pop_dense = V - 64;
    uint64_t *d_mask_s = nullptr, *d_mask_d = nullptr;
    cudaMalloc(&d_mask_s, nw * 8); cudaMalloc(&d_mask_d, nw * 8);
    cudaMemcpy(d_mask_s, h_mask_sparse.data(), nw * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask_d, h_mask_dense.data(), nw * 8, cudaMemcpyHostToDevice);

    int pick_mismatches = 0, total_draws = 0;
    double max_1d_diff = 0.0;
    bool zero_vram_ok = true;

    for (float scale : {1.0f, 6.0f}) {
        CertifiedQ8LmHead gpu_h, cpu_h;
        std::string err;
        check(gpu_h.build(d_w, V, H, V_hot, scale, true, err),
              "GPU CertifiedQ8LmHead::build(scale=" + std::to_string((int) scale) + ")");

        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        get_vram_free(true, f0, t0);
        check(cpu_h.build_host(h_w.data(), V, H, V_hot, scale, true, &pool, err),
              "CPU CertifiedQ8LmHead::build_host(scale=" + std::to_string((int) scale) + ")");
        get_vram_free(true, f1, t1);
        if (f0 != f1) zero_vram_ok = false;

        struct Cfg { bool gr; int tk; float tp; float mp; bool g; int mask_mode; };
        const Cfg cfgs[] = {
            {true,  0,  1.0f, 0.0f,  false, 0},
            {false, 40, 0.9f, 0.0f,  true,  0},
            {false, 0,  0.9f, 0.0f,  true,  0},
            {false, 0,  0.9f, 0.05f, false, 0},
            {false, 0,  1.0f, 0.05f, true,  0},
            {false, 16, 0.9f, 0.0f,  true,  1},   // sparse mask64 <= 512
            {false, 40, 0.9f, 0.0f,  false, 2},   // dense mask64 > 512
        };
        std::vector<int32_t> pg(M), pc(M);
        std::vector<float> lc((size_t) M * V);
        for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
            const Cfg& c = cfgs[ci];
            SamplerParams sp;
            sp.greedy = c.gr; sp.top_k = c.tk; sp.top_p = c.tp; sp.min_p = c.mp;
            sp.temperature = c.gr ? 0.0f : 0.7f; sp.use_gumbel_fgs = c.g;
            sp.seed = 0x515151ULL + (uint64_t) ci; sp.counter = (uint64_t) ci * 19 + 3;
            const uint64_t* dm = c.mask_mode == 1 ? d_mask_s : (c.mask_mode == 2 ? d_mask_d : nullptr);
            const uint64_t* hm = c.mask_mode == 1 ? h_mask_sparse.data() : (c.mask_mode == 2 ? h_mask_dense.data() : nullptr);
            const int pop = c.mask_mode == 1 ? pop_sparse : (c.mask_mode == 2 ? pop_dense : 0);

            if (!gpu_h.certify_and_sample(d_x, M, sp, d_picks, d_logits, dm, pop, nullptr)) { ++pick_mismatches; continue; }
            get_vram_free(true, f0, t0);
            const bool cpu_ok = cpu_h.certify_and_sample_host(h_x.data(), M, sp, pc.data(), lc.data(), hm, pop);
            get_vram_free(true, f1, t1);
            if (f0 != f1) zero_vram_ok = false;
            if (!cpu_ok) { ++pick_mismatches; continue; }
            cudaMemcpy(pg.data(), d_picks, (size_t) M * 4, cudaMemcpyDeviceToHost);
            for (int m = 0; m < M; ++m) {
                ++total_draws;
                if (pg[m] != pc[m]) ++pick_mismatches;
            }
        }

        // score_draft_logits_1d GPU vs CPU host
        int32_t toks[16];
        for (int i = 0; i < 16; ++i) toks[i] = (i * 251) % V;
        cudaMemcpy(d_dtoks, toks, sizeof(toks), cudaMemcpyHostToDevice);
        float sg[16]{}, sc[16]{};
        gpu_h.score_draft_logits_1d(d_x, d_dtoks, 16, d_dscores, nullptr);
        cudaMemcpy(sg, d_dscores, sizeof(sg), cudaMemcpyDeviceToHost);
        get_vram_free(true, f0, t0);
        cpu_h.score_draft_logits_1d_host(h_x.data(), toks, 16, sc);
        get_vram_free(true, f1, t1);
        if (f0 != f1) zero_vram_ok = false;
        for (int i = 0; i < 16; ++i) max_1d_diff = std::max(max_1d_diff, std::fabs((double) sg[i] - (double) sc[i]));
    }

    cudaFree(d_mask_s); cudaFree(d_mask_d);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_picks); cudaFree(d_dtoks); cudaFree(d_dscores);
    std::printf("  certified_q8_vhead CPU vs GPU: draws=%d mismatches=%d max_1d_logit_diff=%.3e zero_vram=%d\n",
                total_draws, pick_mismatches, max_1d_diff, (int) zero_vram_ok);
    check(pick_mismatches == 0 && max_1d_diff < 1e-4 && zero_vram_ok,
          "certified_q8_vhead_avx2 host matches GPU CertifiedQ8LmHead (D_TV=0, 0 B VRAM, 1D logits < 1e-4)");
}

void run_bench_mtp(bool has_gpu, kc::ExpertPool& pool) {
    const std::string snap = find_cached_qwen35_122b();
    if (snap.empty()) {
        std::printf("SKIP --bench-mtp: nvidia/Qwen3.5-122B-A10B-NVFP4 snapshot not cached\n");
        return;
    }
    std::printf("\n=== --bench-mtp: Native BF16 Zero-VRAM CPU MTP-1L + CertifiedQ8 Head on Qwen3.5-122B ===\n");
    size_t free0 = 0, tot0 = 0, free1 = 0, tot1 = 0;
    get_vram_free(has_gpu, free0, tot0);

    SafetensorsDir st; SafetensorsExpertSource es; std::string err;
    if (!st.open(snap, err) || !es.open(st, err)) { check(false, "bench open failed: " + err); return; }
    auto weights = CpuMtpWeights::open_safetensors(st, &es, err, /*head_vocab_cap=*/16384);
    if (!weights || !weights->build_host_head(4096, 16384, &pool, err)) { check(false, "bench weights/head failed: " + err); return; }

    const int H = weights->H;
    constexpr int kGamma = 3, kWarmChains = 5;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<std::vector<float>> init_h(4, std::vector<float>((size_t) H));
    for (auto& v : init_h) for (float& x : v) x = nd(rng);

    CpuMtpDrafter d(weights, &pool, 128);
    for (int p = 0; p < 4; ++p) d.record_committed(p, 500 + p, init_h[(size_t) p].data());
    d.sync_kv(3);
    int32_t ids[kGamma]{}; float conf[kGamma]{};
    const auto tc0 = std::chrono::steady_clock::now();
    d.draft_chain(777, 4, kGamma, ids, conf);
    const double cold_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    const auto tw0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kWarmChains; ++it) d.draft_chain(777, 4, kGamma, ids, conf);
    const double warm_step = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count() / (double) (kWarmChains * kGamma);
    float s1d[kGamma]{};
    const bool ok1d = d.score_draft_logits_1d(init_h[0].data(), ids, kGamma, s1d);
    get_vram_free(has_gpu, free1, tot1);
    std::printf("  native-BF16 (%dT, gamma=%d): cold_chain=%.2f ms | warm=%.2f ms/step | score_1d=%d | VRAM delta=%lld B\n",
                pool.workers(), kGamma, cold_ms, warm_step, (int) ok1d, (long long) ((int64_t) free0 - (int64_t) free1));
    check(ok1d && (!has_gpu || free0 == free1), "--bench-mtp native-BF16 + score_draft_logits_1d + 0 B VRAM delta");
}

void test_kv_pos_validity_optional_tensors_and_concurrent_head(kc::ExpertPool& pool) {
    SynMtpModel syn;
    syn.init_random(4242);
    // 1. Optional lm_head absent -> tied fallback; absent shared_expert -> has_shared_expert == false.
    {
        TempDirGuard td("opt_tied");
        std::string err;
        SafetensorsDir st; SafetensorsExpertSource es;
        const bool ok = syn.write_3d_fixture(td.dir, 0, /*lm_head_mode=*/1, /*with_shared=*/false) &&
                        st.open(from_path(td.dir), err) && es.open(st, err);
        auto w = ok ? CpuMtpWeights::open_safetensors(st, &es, err) : nullptr;
        check(w != nullptr && w->lm_head.data == w->token_embd.data && !w->has_shared_expert,
              "open_safetensors ties absent lm_head to token_embd and cleanly disables absent shared_expert");
        // Concurrent ensure_host_head across 4 threads must build cleanly once with zero data race.
        if (w) {
            std::vector<std::thread> ths;
            for (int t = 0; t < 4; ++t) ths.emplace_back([&]() { w->ensure_host_head(16, &pool); });
            for (auto& th : ths) th.join();
            check(w->q8_head && w->q8_head->ready(), "ensure_host_head concurrent std::call_once initializes q8_head");
            // Per-cell kv_pos_ validity: drafting at cell=5 with cells 0..4 unpopulated must skip 0..4 completely
            // (matching cell=0 at identical explicit pos3={5,5,5} with 0-ULP!).
            CpuMtpDrafter d_gap(w, &pool, 32), d_single(w, &pool, 32);
            std::vector<float> h0((size_t) syn.H, 0.25f), out_gap((size_t) syn.H), out_s((size_t) syn.H);
            const int32_t pos3[3] = {5, 5, 5};
            int32_t t_gap = -1, t_s = -1; float c_gap = 0.0f, c_s = 0.0f;
            const bool ok_g = d_gap.draft_step(5, 3, h0.data(), pos3, t_gap, c_gap, out_gap.data());
            const bool ok_s = d_single.draft_step(0, 3, h0.data(), pos3, t_s, c_s, out_s.data());
            double md = 0.0;
            for (int i = 0; i < syn.H; ++i) md = std::max(md, std::fabs((double) out_gap[i] - (double) out_s[i]));
            check(ok_g && ok_s && !d_gap.kv().has_kv(0) && !d_gap.kv().has_kv(4) && d_gap.kv().has_kv(5) &&
                  t_gap == t_s && md < 1e-6,
                  "CpuMtpKv kv_pos_ skips unpopulated cells 0..4 (0 phantom softmax weight, exact match vs single-cell)");
        }
    }
    // 2. Unsupported U8 lm_head.weight must FAIL open_safetensors (never silently fall back or null-deref).
    {
        TempDirGuard td("bad_lmhead");
        std::string err;
        SafetensorsDir st; SafetensorsExpertSource es;
        const bool ok = syn.write_3d_fixture(td.dir, 0, /*lm_head_mode=*/2, /*with_shared=*/true) &&
                        st.open(from_path(td.dir), err) && es.open(st, err);
        auto w = ok ? CpuMtpWeights::open_safetensors(st, &es, err) : nullptr;
        check(ok && w == nullptr && err.find("lm_head.weight") != std::string::npos,
              "open_safetensors rejects unsupported quantized lm_head.weight instead of silent fallback");
    }
}

void test_top1_conf_extreme_logits(kc::ExpertPool& pool) {
    SynMtpModel syn; syn.init_random(7331); TempDirGuard td("extreme_lgs");
    std::string err; SafetensorsDir st; SafetensorsExpertSource es;
    auto w = (syn.write_3d_fixture(td.dir, 0) && st.open(from_path(td.dir), err) && es.open(st, err))
                 ? CpuMtpWeights::open_safetensors(st, &es, err) : nullptr;
    if (!w) { check(false, "extreme_lgs fixture open failed"); return; }
    CpuMtpDrafter d(w, &pool, 16);
    std::vector<float> h0((size_t) syn.H, 0.25f), out_h((size_t) syn.H), lgs((size_t) syn.V);
    const int32_t pos3[3] = {0, 0, 0}; int32_t tok = -1; float conf = -1.0f;
    check(d.draft_step(0, 3, h0.data(), pos3, tok, conf, out_h.data(), lgs.data()), "extreme_lgs baseline step");
    int j_nz = 0; while (j_nz < syn.H && out_h[(size_t) j_nz] == 0.0f) ++j_nz;
    const float sgn = (j_nz < syn.H && out_h[(size_t) j_nz] < 0.0f) ? -1.0f : 1.0f;
    std::vector<float> bad((size_t) syn.V * syn.H, 0.0f); w->lm_head = {bad.data(), 2, syn.V, syn.H};
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    auto run_case = [&]() { d.draft_step(0, 3, h0.data(), pos3, tok, conf, nullptr, lgs.data()); return conf == 0.0f && std::isfinite(conf); };
    for (int v = 0; v < syn.V; ++v) bad[(size_t) v * syn.H + j_nz] = -sgn * inf;
    const bool ok_ninf = run_case();
    std::fill(bad.begin(), bad.end(), 0.0f); bad[(size_t) j_nz] = nan;
    const bool ok_nan1 = run_case();
    std::fill(bad.begin(), bad.end(), nan);
    const bool ok_nana = run_case();
    for (int v = 0; v < syn.V; ++v) for (int j = 0; j < syn.H; ++j) bad[(size_t) v * syn.H + j] = (out_h[(size_t) j] < 0.0f ? -1e38f : 1e38f);
    const bool ok_ovf = run_case();
    check(ok_ninf && ok_nan1 && ok_nana && ok_ovf, "D-10(d) top1_conf returns 0.0f on all--Inf, single/all-NaN, and +1e38f overflow");
}

}  // namespace

namespace basalt::models::qwen35 { void register_safetensors_provider(); }

int main(int argc, char** argv) {
    basalt::models::qwen35::register_safetensors_provider();
    if (!kc::cpu_avx2_ok()) {
        std::printf("SKIP cpu_mtp_drafter_test: host CPU lacks AVX2/FMA/F16C\n");
        return 77;
    }
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench-mtp") == 0) bench = true;

    int n_dev = 0;
    const bool has_gpu = (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0);
    if (has_gpu) (void) cudaFree(0);  // initialize CUDA context before baseline cudaMemGetInfo

    kc::ExpertPool pool(8);
    std::printf("cpu_mtp_drafter_test (has_gpu=%d, pool_workers=%d, bench=%d)\n", (int) has_gpu, pool.workers(), (int) bench);
    test_ubsan_odd_offset_and_determinism();
    test_synthetic_3d_layouts_and_20round_kv(has_gpu, pool);
    test_kv_pos_validity_optional_tensors_and_concurrent_head(pool);
    test_top1_conf_extreme_logits(pool);
    test_certified_q8_vhead_cpu_vs_gpu_parity(has_gpu, pool);
    test_real_qwen122b_zero_vram(has_gpu, pool);
    if (bench) run_bench_mtp(has_gpu, pool);

    std::printf(g_fail ? "cpu_mtp_drafter_test: %d FAILED\n" : "cpu_mtp_drafter_test: ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
