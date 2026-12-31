// tests/kernels/expert_f32_repro_parity.cu - 0-ULP GPU<->CPU parity, residency-migration invariance,
// fast tensor-core fallback, and CLI --diag-residency-exact parsing tests for expert_f32_repro.cu.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "program/cli/arguments.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace km = basalt::kernels::moe;
namespace kc = basalt::kernels::cpu;

namespace {

int g_fail = 0;
bool g_repro_only = false;
void check(bool ok, const std::string& msg) {
    std::printf("  %-80s %s\n", msg.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::printf("CUDA error (%s): %s\n", w, cudaGetErrorString(e)); std::exit(1); }
}
template <class T> T* dalloc(size_t n) { T* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "alloc"); return p; }
template <class T> void h2d(T* d, const T* h, size_t n) { ck(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice), "h2d"); }
template <class T> void d2h(T* h, const T* d, size_t n) { ck(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h"); }

__global__ void swiglu_probe_kernel(const float* g, const float* u, float* out_d, float* out_f, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out_d[i] = __fmul_rn(__fdiv_rn(g[i], __fadd_rn(1.0f, (float) exp(-(double) g[i]))), u[i]);
    out_f[i] = __fmul_rn(__fdiv_rn(g[i], __fadd_rn(1.0f, expf(-g[i]))), u[i]);
}

uint32_t ulp_diff(float a, float b) {
    uint32_t ua = 0, ub = 0; std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
    if (ua == ub) return 0u;
    if ((ua ^ ub) & 0x80000000u) return ((ua | ub) & 0x7fffffffu) == 0u ? 0u : 0xffffffffu;
    return ua > ub ? ua - ub : ub - ua;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        mx = (!std::isfinite(a[i]) || !std::isfinite(b[i])) ? 1e30f : std::max(mx, std::fabs(a[i] - b[i]));
    return mx;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        const double d = (double) a[i] - (double) b[i]; num += d * d; den += (double) b[i] * (double) b[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::vector<uint8_t> make_split_blob(int H, int F, uint32_t seed, float sg, float su, float sd) {
    const size_t pc = (size_t) H * (size_t) F / 2, ps = pc / 8;
    std::vector<uint8_t> blob(km::blob_bytes(km::kTypeNvfp4Split, H, F), 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < 3 * pc; ++i) blob[i] = (uint8_t) (rng() & 0xFFu);
    static constexpr uint8_t kSc[] = {0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0, 0x28, 0xA8, 0x01, 0x81, 0x05, 0x85, 0x07, 0x87, 0x00, 0x80, 0x7F, 0xFF, 0x3C, 0xBC, 0x44, 0xC4};
    for (size_t i = 0; i < 3 * ps; ++i) blob[3 * pc + i] = kSc[rng() % sizeof(kSc)];
    const float tail[4] = {sg, su, sd, 0.0f};
    std::memcpy(blob.data() + km::tail_offset(km::kTypeNvfp4Split, H, F), tail, 16);
    return blob;
}

std::vector<uint8_t> make_blk_blob(int H, int F, uint32_t seed, float sg, float su, float sd) {
    const size_t gu_row = (size_t) (H / 64) * 36u, up_off = (size_t) F * gu_row;
    std::vector<uint8_t> blob(km::blob_bytes(km::kTypeNvfp4, H, F), 0);
    std::mt19937 rng(seed);
    static constexpr uint8_t kUsc[] = {0x38, 0x30, 0x40, 0x28, 0x01, 0x05, 0x07, 0x00, 0x7F, 0xB8, 0xFF};
    auto fill = [&](size_t off, int rows, int cols) {
        for (int r = 0; r < rows; ++r)
            for (int ib = 0; ib < cols / 64; ++ib) {
                uint8_t* blk = blob.data() + off + ((size_t) r * (cols / 64) + ib) * 36;
                for (int s = 0; s < 4; ++s) blk[s] = kUsc[rng() % sizeof(kUsc)];
                for (int j = 0; j < 32; ++j) blk[4 + j] = (uint8_t) (rng() & 0xFFu);
            }
    };
    fill(0, F, H); fill(up_off, F, H); fill(2 * up_off, H, F);
    const float tail[4] = {sg, su, sd, 0.0f};
    std::memcpy(blob.data() + km::tail_offset(km::kTypeNvfp4, H, F), tail, 16);
    return blob;
}

struct DevPlan {
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *ng = nullptr, *dst = nullptr, *tok = nullptr;
    int pairs = 0;
    explicit DevPlan(int cap)
        : ptr(dalloc<unsigned long long>(std::max(cap, 1))), start(dalloc<int32_t>(cap + 2)),
          ng(dalloc<int32_t>(1)), dst(dalloc<int32_t>(std::max(cap, 1))), tok(dalloc<int32_t>(std::max(cap, 1))) {}
    ~DevPlan() { cudaFree(ptr); cudaFree(start); cudaFree(ng); cudaFree(dst); cudaFree(tok); }
    void upload(const std::vector<unsigned long long>& hp, const std::vector<int32_t>& hs,
                const std::vector<int32_t>& hd, const std::vector<int32_t>& ht, int cap) {
        const int32_t n = (int32_t) hp.size(); pairs = cap;
        if (!hp.empty()) h2d(ptr, hp.data(), hp.size());
        h2d(start, hs.data(), hs.size()); h2d(ng, &n, 1);
        if (!hd.empty()) h2d(dst, hd.data(), hd.size());
        if (!ht.empty()) h2d(tok, ht.data(), ht.size());
    }
    km::TilePlan view() const { return {ptr, start, ng, dst, tok, pairs}; }
};

void check_tc_fallback(const km::Experts& ex, const DevPlan& plan, const float* dx, int M, float* dh, float* dy,
                       const std::vector<float>& y_cpu, const std::string& tag) {
    const int pairs = plan.pairs;
    uint16_t *dxh = dalloc<uint16_t>((size_t) M * ex.hidden), *dh16 = dalloc<uint16_t>((size_t) pairs * ex.ff);
    km::decode_experts_tile(ex, plan.view(), dx, M, dxh, dh16, dh, dy, false, nullptr);
    ck(cudaDeviceSynchronize(), "tc");
    std::vector<float> y_tc((size_t) pairs * ex.hidden); d2h(y_tc.data(), dy, y_tc.size());
    const double rel = rel_l2(y_tc, y_cpu);
    check(rel < 3e-2, tag + " exact=false TC rel_l2=" + std::to_string(rel));
    cudaFree(dxh); cudaFree(dh16);
}

void test_swiglu_0ulp() {
    constexpr int kN = 1000000;
    std::vector<float> hg(kN), hu(kN), cpu(kN), gd(kN), gf(kN);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ud(-12.0f, 12.0f), wide(-95.0f, 95.0f);
    for (int i = 0; i < kN; ++i) { hg[i] = (i % 10 == 0) ? wide(rng) : ud(rng); hu[i] = ud(rng); }
    hg[0] = 0.0f; hg[1] = -0.0f; hg[2] = 1e-7f; hg[3] = -1e-7f; hg[4] = 88.0f; hg[5] = -88.0f;
    for (int i = 0; i < kN; ++i) cpu[i] = (hg[i] / (1.0f + (float) std::exp(-(double) hg[i]))) * hu[i];
    float *dg = dalloc<float>(kN), *du = dalloc<float>(kN), *dd = dalloc<float>(kN), *df = dalloc<float>(kN);
    h2d(dg, hg.data(), kN); h2d(du, hu.data(), kN);
    swiglu_probe_kernel<<<(kN + 255) / 256, 256>>>(dg, du, dd, df, kN);
    ck(cudaDeviceSynchronize(), "swiglu");
    d2h(gd.data(), dd, kN); d2h(gf.data(), df, kN);
    cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(df);
    int md = 0, mf = 0; uint32_t umd = 0, umf = 0;
    for (int i = 0; i < kN; ++i) {
        const uint32_t a = ulp_diff(gd[i], cpu[i]), b = ulp_diff(gf[i], cpu[i]);
        md += a > 0; mf += b > 0; umd = std::max(umd, a); umf = std::max(umf, b);
    }
    std::printf("  [SwiGLU 1M] f64-exp mismatches=%d max_ulp=%u | expf mismatches=%d max_ulp=%u\n", md, umd, mf, umf);
    check(md == 0 && std::memcmp(gd.data(), cpu.data(), kN * 4) == 0 && max_abs_diff(gd, cpu) == 0.0f,
          "SwiGLU (float)exp(-(double)g) 1M inputs literal 0-ULP GPU vs CPU");
}

void test_type47_parity() {
    if (!kc::cpu_avx2_ok()) return;
    for (const auto& [H, F] : std::vector<std::pair<int, int>>{{2048, 512}, {3072, 1024}}) {
        constexpr int kExp = 4;
        const size_t bb = km::blob_bytes(km::kTypeNvfp4Split, H, F);
        std::vector<std::vector<uint8_t>> blobs(kExp);
        uint8_t* d_blobs = dalloc<uint8_t>((size_t) kExp * bb);
        for (int e = 0; e < kExp; ++e) {
            blobs[e] = make_split_blob(H, F, (uint32_t) (H * 17 + F + e * 97), 0.0625f, 0.09375f, 0.03125f);
            h2d(d_blobs + (size_t) e * bb, blobs[e].data(), bb);
        }
        std::mt19937 rng(4700 + H);
        std::normal_distribution<float> nd(0.0f, 0.7f);
        for (int M : {1, 4, 8}) {
            const int K = 2, pairs = M * K;
            std::vector<float> hx((size_t) M * H), y_cpu((size_t) pairs * H, 0.0f), y_gpu((size_t) pairs * H, 0.0f);
            for (float& v : hx) v = nd(rng);
            std::vector<unsigned long long> hp; std::vector<int32_t> hs{0}, hd, ht;
            for (int e = 0; e < kExp; ++e) {
                std::vector<const float*> xp; std::vector<float*> yp;
                for (int t = 0; t < M; ++t)
                    for (int k = 0; k < K; ++k)
                        if (((t * 3 + k * 2 + 1) % kExp) == e) {
                            ht.push_back(t); hd.push_back(t * K + k);
                            xp.push_back(hx.data() + (size_t) t * H); yp.push_back(y_cpu.data() + (size_t) (t * K + k) * H);
                        }
                if (!xp.empty()) {
                    hp.push_back((unsigned long long) (uintptr_t) (d_blobs + (size_t) e * bb));
                    hs.push_back((int32_t) hd.size());
                    kc::nvfp4_split_f32_256_expert(blobs[e].data(), H, F, kc::SwiGlu{}, xp.data(), (int) xp.size(), yp.data());
                }
            }
            hs.push_back(hs.back());
            DevPlan plan(pairs + 2);
            plan.upload(hp, hs, hd, ht, pairs + 2);
            float *dx = dalloc<float>(hx.size()), *dh = dalloc<float>((size_t) (pairs + 2) * F), *dy = dalloc<float>(y_gpu.size());
            h2d(dx, hx.data(), hx.size()); ck(cudaMemset(dy, 0, y_gpu.size() * 4), "zy47");
            const km::Experts ex{d_blobs, bb, kExp, H, F, km::kTypeNvfp4Split};
            km::expert_tile_repro(ex, plan.view(), dx, M, dh, dy, nullptr);
            ck(cudaDeviceSynchronize(), "s47"); d2h(y_gpu.data(), dy, y_gpu.size());
            const float mad = max_abs_diff(y_gpu, y_cpu);
            check(mad == 0.0f && std::memcmp(y_gpu.data(), y_cpu.data(), y_gpu.size() * 4) == 0,
                  "Type-47 " + std::to_string(H) + "x" + std::to_string(F) + " M=" + std::to_string(M) +
                      " 0-ULP GPU vs CPU (mad=" + std::to_string(mad) + ")");
            if (M == 4 && !g_repro_only) {
                plan.upload(hp, hs, hd, ht, pairs);
                check_tc_fallback(ex, plan, dx, M, dh, dy, y_cpu, "Type-47 " + std::to_string(H) + "x" + std::to_string(F));
            }
            cudaFree(dx); cudaFree(dh); cudaFree(dy);
        }
        cudaFree(d_blobs);
    }
}

void test_type40_parity() {
    if (!kc::cpu_avx2_ok()) return;
    constexpr int H = 2048, F = 512, kExp = 3;
    const size_t bb = km::blob_bytes(km::kTypeNvfp4, H, F), gu_row = (size_t) (H / 64) * 36u, d_row = (size_t) (F / 64) * 36u;
    const size_t up_off = (size_t) F * gu_row, down_off = 2 * up_off;
    std::vector<std::vector<uint8_t>> blobs(kExp);
    uint8_t* d_blobs = dalloc<uint8_t>((size_t) kExp * bb);
    for (int e = 0; e < kExp; ++e) {
        blobs[e] = make_blk_blob(H, F, (uint32_t) (4040 + e * 53), 0.08f, 0.07f, 0.04f);
        h2d(d_blobs + (size_t) e * bb, blobs[e].data(), bb);
    }
    std::mt19937 rng(4001); std::normal_distribution<float> nd(0.0f, 0.65f);
    for (int M : {1, 4}) {
        const int K = 2, pairs = M * K;
        std::vector<float> hx((size_t) M * H), y_cpu((size_t) pairs * H, 0.0f), y_gpu((size_t) pairs * H, 0.0f);
        for (float& v : hx) v = nd(rng);
        std::vector<unsigned long long> hp; std::vector<int32_t> hs{0}, hd, ht;
        for (int e = 0; e < kExp; ++e) {
            std::vector<const float*> xp, chp; std::vector<float*> hpt, yp; std::vector<std::vector<float>> hb;
            for (int t = 0; t < M; ++t)
                for (int k = 0; k < K; ++k)
                    if (((t + k) % kExp) == e) {
                        ht.push_back(t); hd.push_back(t * K + k);
                        xp.push_back(hx.data() + (size_t) t * H); yp.push_back(y_cpu.data() + (size_t) (t * K + k) * H);
                    }
            if (!xp.empty()) {
                hp.push_back((unsigned long long) (uintptr_t) (d_blobs + (size_t) e * bb));
                hs.push_back((int32_t) hd.size());
                hb.assign(xp.size(), std::vector<float>((size_t) F, 0.0f));
                for (size_t i = 0; i < xp.size(); ++i) { hpt.push_back(hb[i].data()); chp.push_back(hb[i].data()); }
                float tl[4] = {}; std::memcpy(tl, blobs[e].data() + km::tail_offset(km::kTypeNvfp4, H, F), 16);
                kc::nvfp4_blk_f32_256_gu_rows(blobs[e].data(), gu_row, up_off, H, tl[0], tl[1], kc::SwiGlu{}, xp.data(), (int) xp.size(), hpt.data(), 0, F);
                kc::nvfp4_blk_f32_256_down_rows(blobs[e].data() + down_off, d_row, F, tl[2], chp.data(), (int) chp.size(), yp.data(), 0, H);
            }
        }
        hs.push_back(hs.back());
        DevPlan plan(pairs); plan.upload(hp, hs, hd, ht, pairs);
        float *dx = dalloc<float>(hx.size()), *dh = dalloc<float>((size_t) pairs * F), *dy = dalloc<float>(y_gpu.size());
        h2d(dx, hx.data(), hx.size());
        const km::Experts ex{d_blobs, bb, kExp, H, F, km::kTypeNvfp4};
        km::expert_tile_repro(ex, plan.view(), dx, M, dh, dy, nullptr);
        ck(cudaDeviceSynchronize(), "s40"); d2h(y_gpu.data(), dy, y_gpu.size());
        const float mad = max_abs_diff(y_gpu, y_cpu);
        check(mad == 0.0f && std::memcmp(y_gpu.data(), y_cpu.data(), y_gpu.size() * 4) == 0,
              "Type-40 2048x512 M=" + std::to_string(M) + " 0-ULP GPU vs CPU (mad=" + std::to_string(mad) + ")");
        if (M == 4 && !g_repro_only) check_tc_fallback(ex, plan, dx, M, dh, dy, y_cpu, "Type-40 2048x512");
        cudaFree(dx); cudaFree(dh); cudaFree(dy);
    }
    cudaFree(d_blobs);
}

void test_residency_invariance_and_cli() {
    if (kc::cpu_avx2_ok()) {
        constexpr int H = 2048, F = 512, M = 4, K = 8, E = 16, pairs = M * K;
        const size_t bb = km::blob_bytes(km::kTypeNvfp4Split, H, F);
        std::vector<std::vector<uint8_t>> blobs(E);
        uint8_t* d_blobs = dalloc<uint8_t>((size_t) E * bb);
        for (int e = 0; e < E; ++e) {
            blobs[e] = make_split_blob(H, F, (uint32_t) (9000 + e * 37), 0.05f, 0.07f, 0.04f);
            h2d(d_blobs + (size_t) e * bb, blobs[e].data(), bb);
        }
        std::mt19937 rng(202604); std::normal_distribution<float> nd(0.0f, 0.6f);
        std::vector<float> hx((size_t) M * H), hwgt((size_t) pairs), hsh((size_t) M * H), hsg((size_t) M);
        std::vector<uint16_t> hres0((size_t) M * H);
        for (float& v : hx) v = nd(rng);
        for (float& v : hsh) v = nd(rng) * 0.25f;
        for (float& v : hsg) v = nd(rng);
        for (uint16_t& v : hres0) v = (uint16_t) (0x3C00u + (rng() & 0x03FFu));
        std::vector<int32_t> route((size_t) pairs);
        for (int t = 0; t < M; ++t) {
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                route[t * K + k] = (k < 4) ? ((t + k) % 8) : (8 + ((t + k) % 8));
                hwgt[t * K + k] = 0.1f + 0.05f * (float) (K - k);
                ws += hwgt[t * K + k];
            }
            for (int k = 0; k < K; ++k) hwgt[t * K + k] /= ws;
        }
        float* dx = dalloc<float>(hx.size());
        float* dh = dalloc<float>((size_t) pairs * F);
        float* dy = dalloc<float>((size_t) pairs * H);
        float* dw = dalloc<float>(hwgt.size());
        float* dsh = dalloc<float>(hsh.size());
        float* dsg = dalloc<float>(hsg.size());
        uint16_t* dxh = dalloc<uint16_t>((size_t) M * H);
        uint16_t* dh16 = dalloc<uint16_t>((size_t) pairs * F);
        uint16_t* dres = dalloc<uint16_t>(hres0.size());
        h2d(dx, hx.data(), hx.size());
        h2d(dw, hwgt.data(), hwgt.size());
        h2d(dsh, hsh.data(), hsh.size());
        h2d(dsg, hsg.data(), hsg.size());
        DevPlan plan(pairs);
        const km::Experts ex{d_blobs, bb, E, H, F, km::kTypeNvfp4Split};
        std::vector<std::vector<float>> ys(3, std::vector<float>((size_t) pairs * H));
        std::vector<std::vector<uint16_t>> rs(3, std::vector<uint16_t>((size_t) M * H));
        const int cuts[3] = {16, 8, 0};  // 8 GPU/0 CPU, 4 GPU/4 CPU, 0 GPU/8 CPU
        for (int s = 0; s < 3; ++s) {
            std::vector<float> yh((size_t) pairs * H, 0.0f);
            std::vector<unsigned long long> hp;
            std::vector<int32_t> hs{0}, hd, ht;
            for (int e = 0; e < E; ++e) {
                std::vector<const float*> xp;
                std::vector<float*> yp;
                std::vector<int> dsts, toks;
                for (int t = 0; t < M; ++t) {
                    for (int k = 0; k < K; ++k) {
                        if (route[t * K + k] != e) continue;
                        toks.push_back(t);
                        dsts.push_back(t * K + k);
                        xp.push_back(hx.data() + (size_t) t * H);
                        yp.push_back(yh.data() + (size_t) (t * K + k) * H);
                    }
                }
                if (xp.empty()) continue;
                if (e < cuts[s]) {
                    hp.push_back((unsigned long long) (uintptr_t) (d_blobs + (size_t) e * bb));
                    for (size_t i = 0; i < dsts.size(); ++i) {
                        hd.push_back(dsts[i]);
                        ht.push_back(toks[i]);
                    }
                    hs.push_back((int32_t) hd.size());
                } else {
                    kc::nvfp4_split_f32_256_expert(blobs[e].data(), H, F, kc::SwiGlu{}, xp.data(), (int) xp.size(),
                                                   yp.data());
                }
            }
            hs.push_back(hs.back());
            h2d(dy, yh.data(), yh.size());
            if (!hp.empty()) {
                plan.upload(hp, hs, hd, ht, (int) hd.size());
                km::decode_experts_tile(ex, plan.view(), dx, M, dxh, dh16, dh, dy, true, nullptr);
            }
            h2d(dres, hres0.data(), hres0.size());
            km::combine(dres, dy, dw, dsg, 1, dsh, M, K, H, nullptr);
            ck(cudaDeviceSynchronize(), "msync");
            d2h(ys[s].data(), dy, ys[s].size());
            d2h(rs[s].data(), dres, rs[s].size());
        }
        const float d4 = max_abs_diff(ys[0], ys[1]), d0 = max_abs_diff(ys[0], ys[2]);
        const bool r4 = std::memcmp(rs[0].data(), rs[1].data(), rs[0].size() * 2) == 0;
        const bool r0 = std::memcmp(rs[0].data(), rs[2].data(), rs[0].size() * 2) == 0;
        check(d4 == 0.0f && d0 == 0.0f && r4 && r0,
              "Residency splits (8G/0C == 4G/4C == 0G/8C) 0-ULP y & resid (d4=" + std::to_string(d4) +
                  ", d0=" + std::to_string(d0) + ")");
        cudaFree(dx); cudaFree(dh); cudaFree(dy); cudaFree(dw); cudaFree(dsh); cudaFree(dsg);
        cudaFree(dxh); cudaFree(dh16); cudaFree(dres); cudaFree(d_blobs);
    }
    struct StubQwen35Moe final : basalt::model::ModelAdapter {
        const char* arch() const override { return "qwen35moe"; }
        std::string validate(const basalt::GgufFile&) const override { return {}; }
        basalt::model::ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
        basalt::model::TokenizerSpec tokenizer_spec() const override { return {}; }
        int max_slots() const override { return 1; }
        basalt::program::GpuModes gpu_modes() const override { return {}; }
        basalt::model::TokenNames token_names() const override { return {}; }
        PreTokenizer pretokenizer() const override { return {}; }
        using basalt::model::ModelAdapter::tool_form;
        basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    } stub;
    basalt::program::CommonOptions def, on, rej;
    std::string p = "basalt", f = "--diag-residency-exact";
    char* argv[2] = {p.data(), f.data()};
    const auto code = basalt::program::cli::parse_options(2, argv, on, &stub);
    const auto rej_code = basalt::program::cli::parse_options(2, argv, rej, nullptr);
    check(!def.diag_residency_exact && def.lossy.empty() && !code.has_value() && on.diag_residency_exact && on.lossy.empty() &&
              rej_code.has_value() && *rej_code == 2,
          "CLI --diag-residency-exact scoped to qwen35/qwen35moe, lossy stays empty, rejected for null adapter");
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--repro-only") == 0) g_repro_only = true;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { std::printf("expert_f32_repro_parity: no GPU, skip\n"); return 77; }
    std::printf("expert_f32_repro_parity\n");
    test_swiglu_0ulp();
    test_type47_parity();
    test_type40_parity();
    test_residency_invariance_and_cli();
    std::printf(g_fail ? "expert_f32_repro_parity: %d FAILED\n" : "expert_f32_repro_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
