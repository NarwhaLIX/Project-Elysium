// tests/dense/layer_outer_prefill_parity.cpp - End-to-end GPU parity & offload test for dense::Model + ExpertTier
// + ComputeBufferAlias + Layer-Outer Prefill across Type-47 (NVFP4_SPLIT) and Type-40 (NVFP4).
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/layer_outer_prefill.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/dense/model.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/platform/file.hpp"
#include "dense/internal.hpp"
#include "dense/moe_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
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
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (next() & 0xFFFFFFu) / (float) 0x1000000u);
    }
};

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

constexpr int kLayers = 3;   // {GDN, Attention, GDN} so both GDN+MoE and Attn+MoE run full FFN in prefill
constexpr int kH = 2048;
constexpr int kFf = 512;
constexpr int kE = 16;
constexpr int kK = 4;
constexpr int kVocab = 1024;
constexpr int kMaxCtx = 16640;

struct SyntheticMoE {
    dense::Geometry g;
    dense::Weights w;
    dense::Options o;
    std::vector<void*> dev_bufs;
    std::string exp_path;
    int exp_fd = -1;
    std::shared_ptr<core::ExpertTier> tier;
    dense::ModelPtr model;
    std::unique_ptr<model::ModelSession> session;
    uint64_t blob_bytes = 0;

    ~SyntheticMoE() {
        session.reset();
        model.reset();
        tier.reset();
        for (void* p : dev_bufs) cudaFree(p);
        if (exp_fd >= 0) platform::close_fd(exp_fd);
        if (!exp_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(exp_path, ec);
        }
    }

    template <typename T>
    const T* upload_vec(const std::vector<T>& v) {
        void* p = nullptr;
        if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
        if (cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(p);
            return nullptr;
        }
        dev_bufs.push_back(p);
        return static_cast<const T*>(p);
    }

    dense::Linear make_bf16_linear(Lcg& rng, int64_t rows, int64_t cols, float scale) {
        std::vector<uint16_t> h((size_t) rows * (size_t) cols);
        for (uint16_t& v : h) v = f32_to_bf16(rng.uniform(-scale, scale));
        dense::Linear l;
        l.type = dense::kTypeBf16;
        l.rows = rows;
        l.cols = cols;
        l.w = upload_vec(h);
        return l;
    }

    bool init(int expert_type, int vram_slots, int ram_slots, bool frozen, const char* tag, std::string& err) {
        g.n_layers = kLayers;
        g.n_embd = kH;
        g.n_ff = kFf;
        g.n_vocab = kVocab;
        g.moe_experts = kE;
        g.moe_used = kK;
        g.moe_ff = kFf;
        g.n_head = 8;
        g.n_kv = 2;
        g.head_dim = 256;
        g.rope.rot = 64;
        g.rope.theta = 1000000.0f;
        for (int i = 0; i < 32; ++i) g.rope.axis[i] = 0;
        g.gdn_state = 128;
        g.gdn_k_heads = 16;
        g.gdn_v_heads = 32;
        g.gdn_conv = 4;
        g.gdn_gate = kernels::GdnGate::Silu;
        g.eps = 1e-6f;
        g.kinds = {dense::Mixer::Gdn, dense::Mixer::Attention, dense::Mixer::Gdn};
        g.context_length = kMaxCtx;
        if (err = g.check(); !err.empty()) return false;

        Lcg rng{0xE2A2001ull ^ (uint64_t) expert_type};
        std::vector<uint16_t> emb((size_t) kVocab * kH);
        for (uint16_t& v : emb) v = f32_to_bf16(rng.uniform(-0.25f, 0.25f));
        w.embd = upload_vec(emb);
        std::vector<float> ones_h(kH, 1.0f), ones_hd(g.head_dim, 1.0f), ones_st(g.gdn_state, 1.0f);
        w.out_norm = upload_vec(ones_h);
        w.head = make_bf16_linear(rng, kVocab, kH, 0.04f);

        const int C = g.conv_channels(), VD = g.value_width(), HV = g.gdn_v_heads;
        const int AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        for (int il = 0; il < kLayers; ++il) {
            dense::Layer L;
            L.kind = g.kinds[(size_t) il];
            L.layer_id = il;
            L.experts_type = expert_type;
            L.experts = nullptr;   // offloaded via ExpertTier
            L.attn_norm = upload_vec(ones_h);
            L.ffn_norm = upload_vec(ones_h);
            if (L.kind == dense::Mixer::Gdn) {
                L.qkv = make_bf16_linear(rng, C, kH, 0.02f);
                L.z = make_bf16_linear(rng, VD, kH, 0.02f);
                L.out = make_bf16_linear(rng, kH, VD, 0.02f);
                std::vector<uint16_t> wab((size_t) 2 * HV * kH);
                for (uint16_t& v : wab) v = f32_to_bf16(rng.uniform(-0.02f, 0.02f));
                L.w_ab = upload_vec(wab);
                std::vector<float> dt(HV, -0.5f), ssm_a(HV, -0.25f);
                std::vector<float> conv((size_t) C * g.gdn_conv);
                for (float& v : conv) v = rng.uniform(-0.15f, 0.15f);
                L.dt = upload_vec(dt);
                L.ssm_a = upload_vec(ssm_a);
                L.conv = upload_vec(conv);
                L.gamma = upload_vec(ones_st);
            } else {
                L.q = make_bf16_linear(rng, 2 * AQ, kH, 0.02f);
                L.k = make_bf16_linear(rng, KV, kH, 0.02f);
                L.v = make_bf16_linear(rng, KV, kH, 0.02f);
                L.o = make_bf16_linear(rng, kH, AQ, 0.02f);
                L.q_norm = upload_vec(ones_hd);
                L.k_norm = upload_vec(ones_hd);
            }
            L.gate = make_bf16_linear(rng, kFf, kH, 0.02f);
            L.up = make_bf16_linear(rng, kFf, kH, 0.02f);
            L.down = make_bf16_linear(rng, kH, kFf, 0.02f);
            std::vector<uint16_t> router((size_t) (kE + 1) * kH);
            for (uint16_t& v : router) v = f32_to_bf16(rng.uniform(-0.1f, 0.1f));
            L.router = upload_vec(router);
            w.layers.push_back(L);
        }

        // Write valid synthetic expert blobs (Type-47 NVFP4_SPLIT or Type-40 NVFP4) to temp file.
        blob_bytes = kernels::moe::blob_bytes(expert_type, kH, kFf);
        const size_t file_bytes = (size_t) kLayers * (size_t) kE * (size_t) blob_bytes;
        std::vector<uint8_t> pack(file_bytes, 0);
        static constexpr uint8_t kSc[] = {0x30, 0x34, 0x38, 0x3C, 0x28, 0x2C};
        for (int l = 0; l < kLayers; ++l) {
            for (int e = 0; e < kE; ++e) {
                uint8_t* dst = pack.data() + ((size_t) l * kE + (size_t) e) * (size_t) blob_bytes;
                if (expert_type == kernels::moe::kTypeNvfp4Split) {
                    const size_t pc = (size_t) kH * (size_t) kFf / 2, ps = (size_t) kH * (size_t) kFf / 16;
                    for (size_t i = 0; i < 3 * pc; ++i) dst[i] = (uint8_t) (rng.next() & 0xFFu);
                    for (size_t i = 0; i < 3 * ps; ++i) dst[3 * pc + i] = kSc[rng.next() % 6];
                    const float tail[4] = {0.015f, 0.015f, 0.015f, 0.0f};
                    std::memcpy(dst + 3 * pc + 3 * ps, tail, sizeof(tail));
                } else {
                    const size_t gu_blks = (size_t) 2 * kFf * (kH / 64);
                    const size_t dn_blks = (size_t) kH * (kFf / 64);
                    for (size_t b = 0; b < gu_blks + dn_blks; ++b) {
                        uint8_t* blk = dst + b * 36;
                        for (int s = 0; s < 4; ++s) blk[s] = kSc[rng.next() % 6];
                        for (int c = 4; c < 36; ++c) blk[c] = (uint8_t) (rng.next() & 0xFFu);
                    }
                    const float tail[4] = {0.015f, 0.015f, 0.015f, 0.0f};
                    std::memcpy(dst + kernels::moe::tail_offset(kH, kFf), tail, sizeof(tail));
                }
            }
        }
        const auto u8p = (std::filesystem::temp_directory_path() / (std::string("basalt_lo_parity_") + tag + ".bin")).u8string();
        exp_path.assign(reinterpret_cast<const char*>(u8p.data()), u8p.size());
        {
            std::ofstream f(exp_path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(pack.data()), (std::streamsize) pack.size());
            if (!f) { err = "failed writing synthetic experts file"; return false; }
        }
        exp_fd = platform::open_fd_utf8(exp_path);
        if (exp_fd < 0) { err = "open_fd_utf8 failed"; return false; }

        core::ExpertTierSpec sp;
        sp.area = "basalt lo_parity";
        sp.name = "lo-parity";
        sp.n_layers = kLayers;
        sp.n_expert = kE;
        sp.top_k = kK;
        sp.n_embd = kH;
        sp.n_ff = kFf;
        for (int l = 0; l < kLayers; ++l)
            sp.layers.push_back({expert_type, expert_type, (uint64_t) l * kE * blob_bytes, blob_bytes, 0.0f});
        sp.path = exp_path;
        sp.fd = exp_fd;
        sp.range = core::FileRange(exp_path, 0, file_bytes);
        sp.keep_homes = true;
        sp.lend_segment = 2ull << 20;
        sp.fetch_scratch = 4;
        sp.diag_tier_vram = vram_slots;
        sp.diag_tier_ram = ram_slots;
        sp.diag_tier_frozen = frozen;
        sp.preload_mode = 1;   // eager RAM preload

        tier = std::make_shared<core::ExpertTier>(std::move(sp));
        core::LoadPlan plan;
        core::ExpertTier::Reserve res;
        if (!tier->open(res, nullptr, plan, err)) return false;
        core::Loader loader;
        if (!loader.run(plan, err)) return false;

        o.max_context = kMaxCtx;
        o.sessions = 1;
        o.spec = 4;
        o.arch = "lo_parity";
        o.expert_tier = tier;

        model = dense::make_model(g, w, o, err);
        if (!model) return false;
        if (!dense::attach_drafter(*model, err)) return false;
        session = dense::make_session(*model, err);
        return session != nullptr;
    }

    bool prefill_and_decode1(const std::vector<int32_t>& prompt, int32_t probe_tok, std::vector<float>& logits,
                             int32_t& argmax, uint64_t& expert_io, bool& spilled) {
        model::PrefillRequest pr;
        pr.tokens = prompt.data();
        pr.n_tokens = (int) prompt.size();
        pr.pos = 0;
        const model::Result r1 = session->prefill_chunk(pr);
        if (!r1.ok()) {
            std::fprintf(stderr, "prefill_chunk failed: %s\n", r1.message.c_str());
            return false;
        }
        expert_io = model->last_prefill_expert_io_bytes;
        spilled = model->last_prefill_spilled;

        logits.assign(kVocab, 0.0f);
        model::DecodeRequest dr;
        dr.tokens = &probe_tok;
        dr.n_tokens = 1;
        dr.pos = (int64_t) prompt.size();
        dr.logits = logits.data();
        dr.next_token = &argmax;
        const model::Result r2 = session->decode_window(dr);
        if (!r2.ok()) {
            std::fprintf(stderr, "decode_window failed: %s\n", r2.message.c_str());
            return false;
        }
        for (float v : logits)
            if (!std::isfinite(v)) return false;
        return true;
    }
};

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

bool no_stale_slots(const core::ExpertTier& tier, int64_t max_valid) {
    for (int32_t s : tier.residency_table())
        if (s >= max_valid) return false;
    return true;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("layer_outer_prefill_parity: no GPU, skipped\n");
        return 77;
    }

    // ---- Suite 1: Type-47 (NVFP4_SPLIT) 0-ULP parity across T in {256, 512, 1024, 4096, 16384} ----
    {
        SyntheticMoE syn;
        std::string err;
        // 6 of 16 experts/layer in VRAM homes, 10 of 16 in RAM, frozen during parity so decode uses exact same residency.
        if (!syn.init(kernels::moe::kTypeNvfp4Split, /*vram=*/6, /*ram=*/10, /*frozen=*/true, "t47_par", err)) {
            std::fprintf(stderr, "Suite 1 init failed: %s\n", err.c_str());
            return 1;
        }
        CHECK(syn.tier->main_card_homes() == 6);
        const int64_t init_slots = syn.tier->slots();
        CHECK(init_slots == (int64_t) kLayers * 6);

        // Check Session::experts_by_card()
        const auto cards = syn.session->experts_by_card();
        CHECK(!cards.empty());
        if (!cards.empty()) {
            CHECK(cards[0].slots == init_slots);
            CHECK(cards[0].bytes > 0);
        }

        const int32_t probe = 42;
        std::vector<float> lo_4k_logits;
        int32_t lo_4k_arg = -1;

        for (const int T : {256, 512, 1024, 4096, 16384}) {
            std::vector<int32_t> prompt((size_t) T);
            for (int i = 0; i < T; ++i) prompt[(size_t) i] = (i * 31 + 7) % kVocab;

            // Reference: Chunk-Outer(chunk = 256)
            syn.model->lo_opts = {256, 512ull << 20, 0, /*force_chunk_outer=*/true};
            std::vector<float> ref_logits;
            int32_t ref_arg = -1;
            uint64_t io_co = 0;
            bool sp_co = false;
            CHECK(syn.prefill_and_decode1(prompt, probe, ref_logits, ref_arg, io_co, sp_co));

            // Layer-Outer(tau = 256), Mode A (VRAM ping-pong tape)
            syn.model->lo_opts = {256, 512ull << 20, 0, /*force_chunk_outer=*/false};
            std::vector<float> lo_logits;
            int32_t lo_arg = -1;
            uint64_t io_lo = 0;
            bool sp_lo = false;
            CHECK(syn.prefill_and_decode1(prompt, probe, lo_logits, lo_arg, io_lo, sp_lo));
            CHECK(!sp_lo);
            CHECK(lo_arg == ref_arg);
            CHECK(std::memcmp(lo_logits.data(), ref_logits.data(), (size_t) kVocab * sizeof(float)) == 0);
            CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);
            CHECK(no_stale_slots(*syn.tier, init_slots));

            if (T == 4096) {
                lo_4k_logits = lo_logits;
                lo_4k_arg = lo_arg;
                CHECK(io_lo > 0 && io_co >= 4 * io_lo);
                std::printf("  T=4096 I/O: chunk_outer=%.1f MiB, layer_outer=%.1f MiB (%.1fx reduction)\n",
                            (double) io_co / 1048576.0, (double) io_lo / 1048576.0,
                            io_lo ? (double) io_co / (double) io_lo : 0.0);
            }
            if (T == 16384) {
                CHECK(io_lo > 0 && io_co >= 16 * io_lo);
                std::printf("  T=16384 I/O: chunk_outer=%.1f MiB, layer_outer=%.1f MiB (%.1fx reduction)\n",
                            (double) io_co / 1048576.0, (double) io_lo / 1048576.0,
                            io_lo ? (double) io_co / (double) io_lo : 0.0);
            }

            // Mode B: forced pinned-RAM tape spill (tape_cap = 64 KiB)
            if (T >= 512) {
                syn.model->lo_opts = {256, 64ull << 10, 0, /*force_chunk_outer=*/false};
                std::vector<float> sp_logits;
                int32_t sp_arg = -1;
                uint64_t io_sp = 0;
                bool did_spill = false;
                CHECK(syn.prefill_and_decode1(prompt, probe, sp_logits, sp_arg, io_sp, did_spill));
                CHECK(did_spill);
                CHECK(sp_arg == ref_arg);
                CHECK(std::memcmp(sp_logits.data(), ref_logits.data(), (size_t) kVocab * sizeof(float)) == 0);
                CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);
            }

            // Tight-VRAM multi-pass staging (4 slots < 10 offloaded experts)
            if (T == 512 || T == 1024) {
                const uint64_t b_al = (syn.blob_bytes + 255ull) & ~255ull;
                syn.model->lo_opts = {256, 512ull << 20, 4ull * b_al, /*force_chunk_outer=*/false};
                std::vector<float> mp_logits;
                int32_t mp_arg = -1;
                uint64_t io_mp = 0;
                bool sp_mp = false;
                CHECK(syn.prefill_and_decode1(prompt, probe, mp_logits, mp_arg, io_mp, sp_mp));
                CHECK(mp_arg == ref_arg);
                CHECK(std::memcmp(mp_logits.data(), ref_logits.data(), (size_t) kVocab * sizeof(float)) == 0);
                CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);
            }
            std::printf("  T=%5d: 0-ULP parity PASS (argmax=%d)\n", T, ref_arg);
        }

        // Bounded parity vs default Chunk-Outer(chunk = 4096) at T = 4096
        {
            std::vector<int32_t> prompt(4096);
            for (int i = 0; i < 4096; ++i) prompt[(size_t) i] = (i * 31 + 7) % kVocab;
            syn.model->lo_opts = {4096, 512ull << 20, 0, /*force_chunk_outer=*/true};
            std::vector<float> co4k_logits;
            int32_t co4k_arg = -1;
            uint64_t io_4k = 0;
            bool sp_4k = false;
            CHECK(syn.prefill_and_decode1(prompt, probe, co4k_logits, co4k_arg, io_4k, sp_4k));
            const double cos = cosine_sim(lo_4k_logits, co4k_logits);
            std::printf("  T=4096 vs Chunk-Outer(4096): cos=%.8f, argmax %d vs %d\n", cos, lo_4k_arg, co4k_arg);
            CHECK(cos >= 0.99999);
            CHECK(lo_4k_arg == co4k_arg);
            syn.model->lo_opts = {256, 512ull << 20, 0, false};
        }

        // Multi-turn homes_.main > 0 aliasing + decode windows (T=1 & T=4) + bit-exact greedy repeatability
        auto run_multi_turn = [&](std::vector<int32_t>& picks_out, std::vector<float>& final_logits) -> bool {
            picks_out.clear();
            std::vector<int32_t> turn1(512);
            for (int i = 0; i < 512; ++i) turn1[(size_t) i] = (i * 17 + 3) % kVocab;
            model::PrefillRequest pr1;
            pr1.tokens = turn1.data(); pr1.n_tokens = 512; pr1.pos = 0;
            if (!syn.session->prefill_chunk(pr1).ok()) return false;
            CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);

            int32_t tok1 = 11, pick1 = -1;
            model::DecodeRequest d1;
            d1.tokens = &tok1; d1.n_tokens = 1; d1.pos = 512; d1.next_token = &pick1;
            if (!syn.session->decode_window(d1).ok()) return false;
            picks_out.push_back(pick1);

            int32_t win4[4] = {pick1, (pick1 + 1) % kVocab, (pick1 + 2) % kVocab, (pick1 + 3) % kVocab};
            int32_t row4[4] = {};
            model::DecodeRequest d4;
            d4.tokens = win4; d4.n_tokens = 4; d4.pos = 513; d4.row_tokens = row4;
            if (!syn.session->decode_window(d4).ok()) return false;
            for (int r : row4) picks_out.push_back(r);

            std::vector<int32_t> turn2(4096);
            for (int i = 0; i < 4096; ++i) turn2[(size_t) i] = (i * 29 + 13) % kVocab;
            model::PrefillRequest pr2;
            pr2.tokens = turn2.data(); pr2.n_tokens = 4096; pr2.pos = 517;
            if (!syn.session->prefill_chunk(pr2).ok()) return false;
            CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);
            CHECK(no_stale_slots(*syn.tier, init_slots));

            int32_t tok2 = row4[3], pick2 = -1;
            model::DecodeRequest d2;
            d2.tokens = &tok2; d2.n_tokens = 1; d2.pos = 4613; d2.next_token = &pick2;
            if (!syn.session->decode_window(d2).ok()) return false;
            picks_out.push_back(pick2);

            int32_t win4b[4] = {pick2, (pick2 + 5) % kVocab, (pick2 + 7) % kVocab, (pick2 + 9) % kVocab};
            int32_t row4b[4] = {};
            final_logits.assign(kVocab, 0.0f);
            model::DecodeRequest d4b;
            d4b.tokens = win4b; d4b.n_tokens = 4; d4b.pos = 4614; d4b.row_tokens = row4b; d4b.logits = final_logits.data();
            if (!syn.session->decode_window(d4b).ok()) return false;
            for (int r : row4b) picks_out.push_back(r);
            return true;
        };

        std::vector<int32_t> p1, p2;
        std::vector<float> l1, l2;
        CHECK(run_multi_turn(p1, l1));
        CHECK(run_multi_turn(p2, l2));
        CHECK(p1 == p2);
        CHECK(std::memcmp(l1.data(), l2.data(), (size_t) kVocab * sizeof(float)) == 0);
        std::printf("  Multi-turn homes>0 aliasing + decode(T=1,T=4) greedy repeatability: PASS\n");
    }

    // ---- Suite 2: Live non-frozen promotion + homes_.main > 0 multi-turn aliasing ----
    {
        SyntheticMoE syn;
        std::string err;
        if (!syn.init(kernels::moe::kTypeNvfp4Split, /*vram=*/6, /*ram=*/10, /*frozen=*/false, "t47_live", err)) {
            std::fprintf(stderr, "Suite 2 init failed: %s\n", err.c_str());
            return 1;
        }
        const int64_t init_slots = syn.tier->slots();
        std::vector<int32_t> t1(512, 5), t2(4096, 9);
        model::PrefillRequest pr_a; pr_a.tokens = t1.data(); pr_a.n_tokens = 512; pr_a.pos = 0;
        CHECK(syn.session->prefill_chunk(pr_a).ok());
        int32_t tok = 3, pick = -1;
        model::DecodeRequest d1;
        d1.tokens = &tok; d1.n_tokens = 1; d1.pos = 512; d1.next_token = &pick;
        CHECK(syn.session->decode_window(d1).ok());
        model::PrefillRequest pr_b; pr_b.tokens = t2.data(); pr_b.n_tokens = 4096; pr_b.pos = 513;
        CHECK(syn.session->prefill_chunk(pr_b).ok());
        int32_t win4[4] = {pick, 1, 2, 3}, out4[4] = {};
        model::DecodeRequest d4;
        d4.tokens = win4; d4.n_tokens = 4; d4.pos = 4609; d4.row_tokens = out4;
        CHECK(syn.session->decode_window(d4).ok());
        CHECK(syn.tier->lent_bytes() == 0 && syn.tier->slots() == init_slots);
        CHECK(no_stale_slots(*syn.tier, init_slots));
        CHECK(syn.session->expert_counts().lookups > 0);
        std::printf("  Live non-frozen multi-turn promotion + aliasing: PASS (lookups=%lld)\n",
                    (long long) syn.session->expert_counts().lookups);
    }

    // ---- Suite 3: Type-40 (NVFP4) 0-ULP parity (VRAM tape + tight-VRAM multi-pass) ----
    {
        SyntheticMoE syn;
        std::string err;
        if (!syn.init(kernels::moe::kTypeNvfp4, /*vram=*/6, /*ram=*/10, /*frozen=*/true, "t40_par", err)) {
            std::fprintf(stderr, "Suite 3 init failed: %s\n", err.c_str());
            return 1;
        }
        std::vector<int32_t> prompt(1024);
        for (int i = 0; i < 1024; ++i) prompt[(size_t) i] = (i * 23 + 5) % kVocab;

        syn.model->lo_opts = {256, 512ull << 20, 0, /*force_chunk_outer=*/true};
        std::vector<float> ref_l, lo_l, mp_l;
        int32_t ref_a = -1, lo_a = -1, mp_a = -1;
        uint64_t io_co = 0, io_lo = 0, io_mp = 0;
        bool sp_co = false, sp_lo = false, sp_mp = false;
        CHECK(syn.prefill_and_decode1(prompt, 19, ref_l, ref_a, io_co, sp_co));

        syn.model->lo_opts = {256, 512ull << 20, 0, /*force_chunk_outer=*/false};
        CHECK(syn.prefill_and_decode1(prompt, 19, lo_l, lo_a, io_lo, sp_lo));
        CHECK(lo_a == ref_a);
        CHECK(std::memcmp(lo_l.data(), ref_l.data(), (size_t) kVocab * sizeof(float)) == 0);
        CHECK(io_co >= 2 * io_lo);

        const uint64_t b_al = (syn.blob_bytes + 255ull) & ~255ull;
        syn.model->lo_opts = {256, 512ull << 20, 4ull * b_al, /*force_chunk_outer=*/false};
        CHECK(syn.prefill_and_decode1(prompt, 19, mp_l, mp_a, io_mp, sp_mp));
        CHECK(mp_a == ref_a);
        CHECK(std::memcmp(mp_l.data(), ref_l.data(), (size_t) kVocab * sizeof(float)) == 0);
        std::printf("  Type-40 (NVFP4) 0-ULP parity (VRAM + multi-pass): PASS (argmax=%d)\n", ref_a);
    }

    // ---- Suite 4: D-10(b) TapeGuard unwind sync on mid-layer C++ throw with vram_loan != nullptr ----
    {
        cudaStream_t s = nullptr;
        uint8_t* loan = nullptr;
        uint8_t* work = nullptr;
        CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
        CHECK(cudaMalloc(&loan, 4096) == cudaSuccess && cudaMalloc(&work, 32ull << 20) == cudaSuccess);
        core::LayerOuterConfig cfg{};
        cfg.n_layers = 2; cfg.n_tokens = 4; cfg.pos0 = 0; cfg.tau = 4; cfg.row_bytes = 256;
        cfg.tape_cap_bytes = 4096; cfg.vram_loan = loan; cfg.vram_loan_bytes = 4096; cfg.stream = s;
        core::LayerOuterCallbacks cb{};
        cb.embed_chunk = [](int, int, uint8_t*, std::string&) { return true; };
        cb.run_layer_chunk = [&](int l, int, int, const uint8_t*, uint8_t*, std::string&) -> bool {
            for (int k = 0; k < 64; ++k) (void) cudaMemsetAsync(work, l + k + 1, 32ull << 20, s);
            throw std::runtime_error("injected mid-layer throw");
        };
        bool caught = false;
        cudaError_t q = cudaErrorUnknown;
        std::string err;
        try { (void) core::run_layer_outer_prefill(cfg, cb, nullptr, err); }
        catch (const std::runtime_error&) { caught = true; q = cudaStreamQuery(s); }
        if (q != cudaSuccess) (void) cudaStreamSynchronize(s);
        (void) cudaFree(work); (void) cudaFree(loan); (void) cudaStreamDestroy(s);
        CHECK(caught && q == cudaSuccess);
        std::printf("  D-10(b) TapeGuard vram_loan throw unwind sync: %s (query=%d)\n",
                    (caught && q == cudaSuccess) ? "PASS" : "FAIL", (int) q);
    }

    std::printf("layer_outer_prefill_parity: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
