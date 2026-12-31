// tests/dense/cublas_dec_capture_test.cpp - Cold-context CUDA Graph capture verification for decode cuBLAS
// NVFP4_SPLIT projections under CUDA_MODULE_LOADING=LAZY (ThreadLocal first across [1..128], then Relaxed,
// across 2 non-blocking streams strictly sequentially, verified bit-exact against uncaptured reference).
#include "basalt/dense/model.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "dense/forward_ops.hpp"
#include "dense/internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace basalt::dense;

int g_fail = 0;

void check(bool ok, const char* msg) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", msg);
    if (!ok) ++g_fail;
}

uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float v = 0.0f; std::memcpy(&v, &u, 4);
    return v;
}
float decode_ue4m3(uint8_t c) {
    const uint32_t e = (c >> 3) & 15u, m = c & 7u;
    if (e == 15u && m == 7u) return 0.0f;
    float v = (float) m * 0.001953125f;
    if (e) { const uint32_t bits = ((e + 120u) << 23) | (m << 20); std::memcpy(&v, &bits, 4); }
    return (c & 0x80u) ? -v : v;
}

struct DevBufs {
    std::vector<void*> ptrs;
    ~DevBufs() {
        for (void* p : ptrs) cudaFree(p);
    }
    void* alloc(size_t bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        ptrs.push_back(p);
        return p;
    }
};

Linear make_nvfp4_split_linear(DevBufs& db, int64_t rows, int64_t cols, float scale_val, uint32_t seed) {
    const size_t code_bytes = (size_t) rows * (size_t) cols / 2;
    const size_t scale_bytes = (size_t) rows * (size_t) cols / 16;
    std::vector<uint8_t> host(code_bytes + scale_bytes);
    uint32_t s = seed;
    auto next = [&]() -> uint32_t {
        s = s * 1664525u + 1013904223u;
        return s;
    };
    for (size_t i = 0; i < code_bytes; ++i) host[i] = (uint8_t) (next() >> 24);
    static constexpr uint8_t kSc[6] = {0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu};
    for (size_t i = 0; i < scale_bytes; ++i) host[code_bytes + i] = kSc[(next() >> 24) % 6];

    void* d_w = db.alloc(host.size());
    float* d_sc = static_cast<float*>(db.alloc(sizeof(float)));
    if (d_w) cudaMemcpy(d_w, host.data(), host.size(), cudaMemcpyHostToDevice);
    if (d_sc) cudaMemcpy(d_sc, &scale_val, sizeof(float), cudaMemcpyHostToDevice);

    Linear l;
    l.type = kTypeNvfp4Split;
    l.w = d_w;
    l.rows = rows;
    l.cols = cols;
    l.scale = d_sc;
    return l;
}

Linear make_nvfp4_planes_linear(DevBufs& db, int64_t rows, int64_t cols, float scale_val, uint32_t seed,
                                std::vector<uint8_t>& out_codes, std::vector<uint8_t>& out_scales) {
    const size_t code_b = (size_t) rows * (size_t) cols / 2, scale_b = (size_t) rows * (size_t) cols / 16;
    std::vector<uint8_t> host(code_b + scale_b, 0u);
    uint32_t rng = seed;
    auto next = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
    for (size_t i = 0; i < code_b; ++i) host[i] = (uint8_t) (next() >> 24);
    static constexpr uint8_t kSc[6] = {0x28u, 0x2Cu, 0x30u, 0x34u, 0x38u, 0x3Cu};
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t grp = 0; grp < cols / 16; ++grp) {
            host[code_b + (size_t) basalt::kernels::nvfp4p::scale_index(r, grp, cols)] = kSc[(next() >> 24) % 6];
        }
    }
    out_codes.assign(host.begin(), host.begin() + (std::ptrdiff_t) code_b);
    out_scales.assign(host.begin() + (std::ptrdiff_t) code_b, host.end());
    void* d_w = db.alloc(host.size());
    float* d_sc = static_cast<float*>(db.alloc(sizeof(float)));
    const bool cp_ok = d_w && d_sc && cudaMemcpy(d_w, host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(d_sc, &scale_val, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    Linear l; l.type = kTypeNvfp4Planes; l.w = cp_ok ? d_w : nullptr; l.rows = rows; l.cols = cols; l.scale = cp_ok ? d_sc : nullptr;
    return l;
}

void test_dense_type45_w4a16_default_and_det0ulp() {
    constexpr int64_t kRows = 2560, kCols = 5120;
    constexpr float kScaleVal = 0.39f;
    Geometry g2;
    g2.n_layers = 1; g2.kinds = {Mixer::Attention}; g2.n_embd = (int) kRows; g2.n_ff = (int) kCols; g2.n_vocab = 256;
    g2.n_head = 4; g2.n_kv = 1; g2.head_dim = 256; g2.rope.rot = 64; g2.rope.theta = 1e6f; g2.context_length = 256;
    Options o2; o2.sessions = 1; o2.max_context = 256; o2.arch = "qwen35_b2_test";
    Weights w2; w2.head.type = kTypeBf16; w2.layers.resize(1); w2.layers[0].kind = Mixer::Attention;
    std::string err2;
    ModelPtr m2 = make_model(g2, w2, o2, err2);
    const bool chunk_ok = m2 != nullptr && err2.empty() && m2->ensure_chunk_sized(128, err2) && m2->chunk_ready && err2.empty();
    check(chunk_ok, "B2: make_model + ensure_chunk_sized(128) succeeds");
    if (!chunk_ok) return;
    DevBufs db2;
    std::vector<uint8_t> h_codes, h_scales;
    const Linear l = make_nvfp4_planes_linear(db2, kRows, kCols, kScaleVal, 0x2468ACE1u, h_codes, h_scales);
    std::vector<float> h_x2((size_t) 128 * (size_t) kCols);
    for (size_t i = 0; i < h_x2.size(); ++i) h_x2[i] = (float) (((int) ((i * 37 + 11) % 103)) - 51) * 0.015f;
    float* d_x2 = static_cast<float*>(db2.alloc(h_x2.size() * 4));
    float* d_y2 = static_cast<float*>(db2.alloc((size_t) 128 * (size_t) kRows * 4));
    float* d_y_ref = static_cast<float*>(db2.alloc((size_t) 128 * (size_t) kRows * 4));
    const bool buf_ok = l.w && l.scale && d_x2 && d_y2 && d_y_ref &&
                        cudaMemcpy(d_x2, h_x2.data(), h_x2.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess;
    check(buf_ok, "B2: allocate and upload Type-45 linear (2560x5120) and chunk buffers");
    if (!buf_ok) return;
    check(!ozaki_planes_act_ok(*m2, kTypeNvfp4Planes, kCols) && !ozaki_planes_gemm_ok(*m2, l) && post_scale(l) == nullptr,
          "B2: dense Type-45 default routes to lossless W4A16 with null post_scale");
    m2->g.moe_experts = 256;
    check(ozaki_planes_act_ok(*m2, kTypeNvfp4Planes, kCols) && ozaki_planes_gemm_ok(*m2, l), "B2: MoE Type-45 keeps Ozaki-S3");
    m2->o.diag_w4a16_prefill = true;
    check(!ozaki_planes_act_ok(*m2, kTypeNvfp4Planes, kCols), "B2: --diag-w4a16-prefill disables Ozaki-S3 on MoE");
    m2->g.moe_experts = 0; m2->o.diag_w4a16_prefill = false; m2->o.lossy_fp4_prefill = true;
    check(!ozaki_planes_act_ok(*m2, kTypeNvfp4Planes, kCols) && all_nvfp4(*m2, {&l}), "B2: dense --lossy-fp4-prefill keeps W4A4");
    m2->g.moe_experts = 0; m2->o.lossy_fp4_prefill = false; m2->o.diag_w4a16_prefill = false;
    cudaStream_t s2 = nullptr;
    const bool s2_ok = cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess && s2 != nullptr;
    check(s2_ok, "B2: create non-blocking stream");
    if (!s2_ok) return;
    static constexpr double kE2M1[16] = {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6};
    for (int T : {64, 128}) {
        const size_t n_out = (size_t) T * (size_t) kRows;
        bool io_ok = cudaMemsetAsync(d_y2, 0, n_out * 4, s2) == cudaSuccess;
        chunk_act(*m2, d_x2, kTypeNvfp4Planes, kCols, T, s2); gemm(*m2, l, d_y2, T, s2);
        io_ok = io_ok && cudaMemsetAsync(d_y_ref, 0, n_out * 4, s2) == cudaSuccess;
        lossless_chunk_act(*m2, d_x2, kTypeNvfp4Planes, kCols, T, s2);
        lossless_gemm(*m2, l, m2->cs.xq, d_y_ref, T, s2, true);
        std::vector<float> y_got(n_out), y_ref(n_out), y_rep(n_out);
        io_ok = io_ok && cudaStreamSynchronize(s2) == cudaSuccess &&
                cudaMemcpy(y_got.data(), d_y2, n_out * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(y_ref.data(), d_y_ref, n_out * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        bool fin = io_ok; double abs_sum = 0.0;
        for (float v : y_got) { fin = fin && std::isfinite(v); abs_sum += std::fabs((double) v); }
        check(fin && abs_sum > 0.0 && std::memcmp(y_got.data(), y_ref.data(), n_out * 4) == 0,
              "B2: chunk_act+gemm routes bit-exact to lossless W4A16");
        const std::vector<int> srows = (T == 64) ? std::vector<int>{0, 1, 17, 63} : std::vector<int>{0, 1, 17, 63, 64, 127};
        double sig2 = 0.0, diff2 = 0.0;
        std::vector<double> wrow((size_t) kCols);
        for (int64_t r = 0; r < kRows; ++r) {
            const uint8_t* crow = h_codes.data() + (size_t) r * (size_t) (kCols / 2);
            for (int64_t grp = 0; grp < kCols / 16; ++grp) {
                const double sb = (double) decode_ue4m3(h_scales[(size_t) basalt::kernels::nvfp4p::scale_index(r, grp, kCols)]) * (double) kScaleVal;
                for (int64_t k = 0; k < 16; ++k) {
                    const int64_t c = grp * 16 + k;
                    const uint8_t b = crow[(size_t) (c >> 1)];
                    wrow[(size_t) c] = kE2M1[(c & 1) ? (b >> 4) : (b & 0xFu)] * sb;
                }
            }
            for (int tr : srows) {
                const float* xr = h_x2.data() + (size_t) tr * (size_t) kCols;
                double acc = 0.0;
                for (int64_t c = 0; c < kCols; ++c) acc += wrow[(size_t) c] * (double) xr[(size_t) c];
                const double diff = (double) y_got[(size_t) tr * (size_t) kRows + (size_t) r] - acc;
                sig2 += acc * acc; diff2 += diff * diff;
            }
        }
        const double sqnr = 10.0 * std::log10(sig2 / std::max(diff2, 1e-30));
        std::printf("info B2 T=%d sampled-row FP64 parity SQNR=%.2f dB\n", T, sqnr);
        check(sqnr > 48.0, "B2: sampled-row FP64 parity SQNR > 48.0 dB");
        bool det_ok = true;
        for (int rep = 0; rep < 5; ++rep) {
            std::fill(y_rep.begin(), y_rep.end(), 0.0f);
            det_ok = det_ok && cudaMemsetAsync(d_y2, 0, n_out * 4, s2) == cudaSuccess;
            chunk_act(*m2, d_x2, kTypeNvfp4Planes, kCols, T, s2); gemm(*m2, l, d_y2, T, s2);
            det_ok = det_ok && cudaStreamSynchronize(s2) == cudaSuccess &&
                     cudaMemcpy(y_rep.data(), d_y2, n_out * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::memcmp(y_rep.data(), y_got.data(), n_out * 4) == 0;
        }
        check(det_ok, "B2: 5-repeat 0-ULP determinism (det_0ulp)");
        std::vector<uint16_t> h_init(n_out), h_out(n_out), h_exp(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            h_init[i] = f32_to_bf16_rn((float) (((int) ((i * 19 + 5) % 89)) - 44) * 0.03f);
            h_exp[i] = f32_to_bf16_rn(bf16_to_f32(h_init[i]) + y_got[i]);
        }
        bool res_ok = cudaMemcpyAsync(residual(m2->cs), h_init.data(), n_out * 2, cudaMemcpyHostToDevice, s2) == cudaSuccess;
        chunk_residual(*m2, l, d_x2, kCols, T, s2);
        res_ok = res_ok && cudaStreamSynchronize(s2) == cudaSuccess &&
                 cudaMemcpy(h_out.data(), residual(m2->cs), n_out * 2, cudaMemcpyDeviceToHost) == cudaSuccess;
        check(res_ok && std::memcmp(h_out.data(), h_exp.data(), n_out * 2) == 0, "B2: chunk_residual bit-exact");
    }
    cudaStreamDestroy(s2);
}

bool capture_and_replay(Model& m, const Linear& l, const uint16_t* d_x, float* d_y, int T, cudaStream_t s,
                        cudaStreamCaptureMode mode, std::vector<float>& out) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (cudaStreamBeginCapture(s, mode) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    lossless_gemm(m, l, d_x, d_y, T, s, false);
    const cudaError_t end_err = cudaStreamEndCapture(s, &graph);
    if (end_err != cudaSuccess || !graph) {
        if (graph) cudaGraphDestroy(graph);
        (void) cudaGetLastError();
        return false;
    }
    const bool ok_inst = cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
    cudaGraphDestroy(graph);
    if (!ok_inst || !exec) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t n_floats = (size_t) T * (size_t) l.rows;
    const bool ok_run = cudaMemsetAsync(d_y, 0, n_floats * sizeof(float), s) == cudaSuccess &&
                        cudaGraphLaunch(exec, s) == cudaSuccess &&
                        cudaStreamSynchronize(s) == cudaSuccess;
    cudaGraphExecDestroy(exec);
    if (!ok_run) {
        (void) cudaGetLastError();
        return false;
    }
    out.resize(n_floats);
    return cudaMemcpy(out.data(), d_y, n_floats * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("cublas_dec_capture_test: no GPU, skipped\n");
        return 77;
    }

    {
    Geometry g;
    g.n_layers = 1;
    g.kinds = {Mixer::Attention};
    g.n_embd = 256;
    g.n_ff = 256;
    g.n_vocab = 2560;
    g.n_head = 4;
    g.n_kv = 1;
    g.head_dim = 256;
    g.rope.rot = 64;
    g.rope.theta = 1000000.0f;
    g.context_length = 256;

    Options o;
    o.max_context = 256;
    o.sessions = 4;
    o.arch = "cublas_dec_capture_test";

    DevBufs db;
    Weights w;
    w.head = make_nvfp4_split_linear(db, 2560, 256, 0.05f, 0x10203040u);
    w.layers.resize(1);
    w.layers[0].kind = Mixer::Attention;
    w.layers[0].q = make_nvfp4_split_linear(db, 2560, 256, 0.03f, 0x50607080u);

    std::string err;
    ModelPtr m = make_model(g, w, o, err);
    check(m != nullptr && err.empty(), "make_model succeeds with NVFP4_SPLIT head & layer[0].q");
    if (!m) {
        std::printf("  err=%s\n", err.c_str());
        return 1;
    }
    check(m->rows == 128, "o.sessions = 4 sizes m.rows == 128");

    const int kTs[] = {1, 3, 6, 15, 31, 32, 33, 49, 64, 65, 97, 128};
    constexpr size_t kNumT = sizeof(kTs) / sizeof(kTs[0]);
    std::vector<uint16_t> h_x((size_t) 128 * 256);
    for (size_t i = 0; i < h_x.size(); ++i) {
        const float v = (float) (((int) (i * 29 + 7) % 101) - 50) * 0.02f;
        h_x[i] = f32_to_bf16_rn(v);
    }
    uint16_t* d_x = static_cast<uint16_t*>(db.alloc(h_x.size() * sizeof(uint16_t)));
    float* d_y = static_cast<float*>(db.alloc((size_t) 128 * 2560 * sizeof(float)));
    check(d_x != nullptr && d_y != nullptr, "allocate device input/output buffers");
    if (!d_x || !d_y) return 1;
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cudaStream_t s_a = nullptr, s_b = nullptr;
    check(cudaStreamCreateWithFlags(&s_a, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s_b, cudaStreamNonBlocking) == cudaSuccess,
          "create 2 non-blocking streams");

    // 1. ThreadLocal capture FIRST on coldest context across [1..32] and (32..128], strictly sequentially across 2 streams
    std::vector<std::vector<float>> tl_a(kNumT), tl_b(kNumT), rl_a(kNumT);
    bool tl_ok = true;
    for (size_t i = 0; i < kNumT; ++i) {
        const int T = kTs[i];
        const bool ok_a = capture_and_replay(*m, m->w.layers[0].q, d_x, d_y, T, s_a, cudaStreamCaptureModeThreadLocal, tl_a[i]);
        const bool ok_b = ok_a && capture_and_replay(*m, m->w.layers[0].q, d_x, d_y, T, s_b, cudaStreamCaptureModeThreadLocal, tl_b[i]);
        if (!ok_a || !ok_b) tl_ok = false;
    }
    check(tl_ok, "cold-context ThreadLocal capture + replay across T={1..128} on 2 streams sequentially");

    // Also exercise w.head (2560x256, full 2048 + tail 512) under cold ThreadLocal capture on s_b
    std::vector<float> head_tl, head_ref;
    const bool head_tl_ok = capture_and_replay(*m, m->w.head, d_x, d_y, 33, s_b, cudaStreamCaptureModeThreadLocal, head_tl);
    check(head_tl_ok, "cold-context ThreadLocal capture + replay for NVFP4_SPLIT w.head (T=33)");

    // 2. Relaxed capture SECOND (still before any uncaptured reference call)
    bool rl_ok = true;
    for (size_t i = 0; i < kNumT; ++i) {
        if (!capture_and_replay(*m, m->w.layers[0].q, d_x, d_y, kTs[i], s_a, cudaStreamCaptureModeRelaxed, rl_a[i])) {
            rl_ok = false;
        }
    }
    check(rl_ok, "Relaxed capture + replay across T={1..128} before any eager call");

    // 3. Uncaptured eager reference LAST + bit-exact replay parity
    bool parity_ok = true, nonzero_ok = true;
    for (size_t i = 0; i < kNumT; ++i) {
        const int T = kTs[i];
        const size_t n_floats = (size_t) T * 2560;
        cudaMemsetAsync(d_y, 0, n_floats * sizeof(float), s_a);
        lossless_gemm(*m, m->w.layers[0].q, d_x, d_y, T, s_a, false);
        cudaStreamSynchronize(s_a);
        std::vector<float> ref(n_floats);
        cudaMemcpy(ref.data(), d_y, n_floats * sizeof(float), cudaMemcpyDeviceToHost);
        double abs_sum = 0.0;
        for (float v : ref) {
            if (!std::isfinite(v)) parity_ok = false;
            abs_sum += std::fabs((double) v);
        }
        if (abs_sum <= 0.0) nonzero_ok = false;
        if (tl_a[i].size() != n_floats || tl_b[i].size() != n_floats || rl_a[i].size() != n_floats ||
            std::memcmp(tl_a[i].data(), ref.data(), n_floats * sizeof(float)) != 0 ||
            std::memcmp(tl_b[i].data(), ref.data(), n_floats * sizeof(float)) != 0 ||
            std::memcmp(rl_a[i].data(), ref.data(), n_floats * sizeof(float)) != 0) {
            parity_ok = false;
        }
    }
    {
        const size_t n_floats = (size_t) 33 * 2560;
        cudaMemsetAsync(d_y, 0, n_floats * sizeof(float), s_b);
        lossless_gemm(*m, m->w.head, d_x, d_y, 33, s_b, false);
        cudaStreamSynchronize(s_b);
        head_ref.resize(n_floats);
        cudaMemcpy(head_ref.data(), d_y, n_floats * sizeof(float), cudaMemcpyDeviceToHost);
        if (head_tl.size() != n_floats || std::memcmp(head_tl.data(), head_ref.data(), n_floats * sizeof(float)) != 0) {
            parity_ok = false;
        }
    }
    check(nonzero_ok && parity_ok, "bit-exact replay parity (ThreadLocal s_a, ThreadLocal s_b, Relaxed s_a == eager ref)");

    cudaStreamDestroy(s_a);
    cudaStreamDestroy(s_b);
    }

    test_dense_type45_w4a16_default_and_det0ulp();
    std::printf("cublas_dec_capture_test: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
