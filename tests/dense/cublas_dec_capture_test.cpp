// tests/dense/cublas_dec_capture_test.cpp - Cold-context CUDA Graph capture verification for decode cuBLAS
// NVFP4_SPLIT projections under CUDA_MODULE_LOADING=LAZY (ThreadLocal first across [1..128], then Relaxed,
// across 2 non-blocking streams strictly sequentially, verified bit-exact against uncaptured reference).
#include "basalt/dense/model.hpp"
#include "dense/internal.hpp"

#include <cuda_runtime.h>

#include <cmath>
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
    std::printf("cublas_dec_capture_test: %s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
