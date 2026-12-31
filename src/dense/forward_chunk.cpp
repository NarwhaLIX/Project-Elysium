// src/dense/forward_chunk.cpp - a prompt chunk of the dense stack: its start, its layers, its finish, and the block
// drafter's context from a chunk and from a window.
#include "forward_ops.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/log.hpp"
#include <cublas_v2.h>
#include <cstdlib>

namespace basalt::dense {

namespace {
struct CublasDec {
    cublasHandle_t h = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
};

struct DecGemmShape {
    int64_t rn;
    int64_t cols;
    int64_t full_rows;
    bool operator==(const DecGemmShape& o) const {
        return rn == o.rn && cols == o.cols && full_rows == o.full_rows;
    }
};

bool layer_has_any_linear(const Layer& L) {
    for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) {
        if (l->w != nullptr) return true;
    }
    return false;
}

bool layer_has_no_linears(const Layer& L) { return !layer_has_any_linear(L); }

bool any_layer_populated(const std::vector<Layer>& layers, size_t from) {
    for (size_t i = from; i < layers.size(); ++i) {
        if (layer_has_any_linear(layers[i])) return true;
    }
    return false;
}

std::vector<DecGemmShape> collect_decode_nvfp4_split_shapes(const Model& m) {
    std::vector<DecGemmShape> out;
    if (m.lb == 0 && m.w.layers.size() > 1 && layer_has_no_linears(m.w.layers[0]) &&
        any_layer_populated(m.w.layers, 1)) {
        return out;
    }
    auto add_unique = [&](int64_t rn, int64_t cols, int64_t full_rows) {
        if (rn <= 0 || cols <= 0 || full_rows <= 0) return;
        const DecGemmShape sh{rn, cols, full_rows};
        if (std::find(out.begin(), out.end(), sh) == out.end()) out.push_back(sh);
    };
    auto add_lin = [&](const Linear& l) {
        if (l.w == nullptr || l.type != kTypeNvfp4Split || l.rows <= 0 || l.cols <= 0) return;
        const int64_t step = std::min<int64_t>(l.rows, kDequantSliceRows);
        add_unique(step, l.cols, l.rows);
        if (l.rows > kDequantSliceRows && (l.rows % kDequantSliceRows) != 0) {
            add_unique(l.rows % kDequantSliceRows, l.cols, l.rows);
        }
    };
    auto add_layer = [&](const Layer& L) {
        for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) {
            add_lin(*l);
        }
    };
    const int l0 = std::max(0, m.lb);
    const int l1 = std::min<int>(m.le, (int) m.w.layers.size());
    for (int il = l0; il < l1; ++il) add_layer(m.w.layers[(size_t) il]);
    if (m.lb == 0) {
        add_lin(m.w.head);
        if (m.o.drafter == Drafter::Mtp) {
            add_lin(m.w.mtp.fc);
            add_layer(m.w.mtp.layer);
        }
        if (m.o.drafter == Drafter::Block) {
            for (const Linear& l : m.w.dflash.fc) add_lin(l);
            for (const BlockDrafter::Layer& D : m.w.dflash.layers) {
                for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f}) {
                    add_lin(*l);
                }
            }
        }
    }
    return out;
}

void cublas_bf16_gemm(cublasHandle_t h, const uint16_t* w_bf16, int64_t rows, int64_t cols, const uint16_t* x_bf16,
                      int T, float* y, int64_t ld_y) {
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) rows, T, (int) cols, &alpha,
                                           w_bf16, CUDA_R_16BF, (int) cols, x_bf16, CUDA_R_16BF, (int) cols,
                                           &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) { basalt::log::error("basalt", "dense: cublasGemmEx failed (%d)", (int) st); std::abort(); }
}
}  // namespace

bool init_cublas(Model& m, std::string& err) {
    const core::OnDevice on(m.dev);
    auto* dec = new CublasDec();
    m.cublas_dec = dec;
    if (cublasCreate(&dec->h) != CUBLAS_STATUS_SUCCESS) {
        destroy_cublas(m);
        err = m.o.arch + ": cublasCreate failed";
        return false;
    }
    cublasHandle_t pre = nullptr;
    if (cublasCreate(&pre) != CUBLAS_STATUS_SUCCESS) {
        destroy_cublas(m);
        err = m.o.arch + ": cublasCreate failed";
        return false;
    }
    m.cublas_pre = pre;
    if (cublasSetMathMode(pre, CUBLAS_DEFAULT_MATH) != CUBLAS_STATUS_SUCCESS) {
        destroy_cublas(m);
        err = m.o.arch + ": cublasSetMathMode failed";
        return false;
    }

    const std::vector<DecGemmShape> shapes = collect_decode_nvfp4_split_shapes(m);
    if (shapes.empty()) return true;

    int cc_major = 0;
    (void) cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, m.dev);
    const size_t want_ws = (cc_major >= 9) ? (32ull << 20) : (4ull << 20);
    if (cudaMalloc(&dec->ws, want_ws) != cudaSuccess) {
        destroy_cublas(m);
        (void) cudaGetLastError();
        err = m.o.arch + ": out of device memory for decode cuBLAS workspace";
        return false;
    }
    dec->ws_bytes = want_ws;
    if (cublasSetStream(dec->h, nullptr) != CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(dec->h, dec->ws, dec->ws_bytes) != CUBLAS_STATUS_SUCCESS) {
        destroy_cublas(m);
        err = m.o.arch + ": configuring decode cuBLAS handle failed";
        return false;
    }

    float* y_buf = nullptr;
    size_t y_cap = 0;
    auto consider_y = [&](float* ptr, size_t cap) {
        if (ptr != nullptr && cap > y_cap) {
            y_buf = ptr;
            y_cap = cap;
        }
    };
    const size_t W = m.rows > 0 ? (size_t) m.rows : 0;
    const size_t H = m.g.n_embd > 0 ? (size_t) m.g.n_embd : 0;
    const size_t V = m.g.n_vocab > 0 ? (size_t) m.g.n_vocab : 0;
    const size_t AQ = (m.g.n_head > 0 && m.g.head_dim > 0) ? (size_t) m.g.n_head * (size_t) m.g.head_dim : 0;
    const size_t FF = m.g.n_ff > 0 ? (size_t) m.g.n_ff : 0;
    const size_t C = (m.g.gdn_layers() > 0 && m.g.conv_channels() > 0) ? (size_t) m.g.conv_channels() : 0;
    if (W > 0) {
        if (V > 0) consider_y(m.ws.hl, W * V);
        if (AQ > 0) consider_y(m.ws.qfull, W * 2 * AQ);
        if (FF > 0) consider_y(m.ws.g, W * FF);
        if (C > 0) consider_y(m.ws.rq, W * C);
        if (H > 0) consider_y(m.ws.tmp, W * H);
    }
    const int64_t widest_dec = std::max<int64_t>(
        {2 * (int64_t) m.g.n_embd, (int64_t) m.g.n_ff, (int64_t) m.g.value_width(), (int64_t) AQ});
    if (!m.ws.bf16_w || !m.ws.xq || !y_buf || y_cap < 1 || widest_dec < 64 || m.rows <= 0) {
        destroy_cublas(m);
        err = m.o.arch + ": decode scratch unavailable for cuBLAS warmup";
        return false;
    }

    const auto* wq_u8 = static_cast<const uint8_t*>(m.ws.xq);
    kernels::dequant_nvfp4_split_to_bf16(wq_u8, wq_u8 + 32, y_buf, 0, 1, 64, m.ws.bf16_w, nullptr, false);
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaStreamSynchronize(nullptr);
        destroy_cublas(m);
        (void) cudaGetLastError();
        err = m.o.arch + ": decode NVFP4 dequant warmup failed";
        return false;
    }

    const int max_n = (m.o.sessions <= 1) ? std::min(m.rows, kWindow) : m.rows;
    const auto* x16 = static_cast<const uint16_t*>(m.ws.xq);
    const float alpha = 1.0f, beta = 0.0f;
    for (const DecGemmShape& sh : shapes) {
        if (sh.cols > widest_dec || sh.rn > kDequantSliceRows) continue;
        for (int n_w = 1; n_w <= max_n; ++n_w) {
            const int64_t ld_y = ((size_t) sh.full_rows * (size_t) n_w <= y_cap) ? sh.full_rows : sh.rn;
            if ((size_t) ld_y * (size_t) n_w > y_cap) continue;
            const cublasStatus_t st = cublasGemmEx(
                dec->h, CUBLAS_OP_T, CUBLAS_OP_N, (int) sh.rn, n_w, (int) sh.cols, &alpha,
                m.ws.bf16_w, CUDA_R_16BF, (int) sh.cols, x16, CUDA_R_16BF, (int) sh.cols,
                &beta, y_buf, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                (void) cudaStreamSynchronize(nullptr);
                destroy_cublas(m);
                (void) cudaGetLastError();
                err = m.o.arch + ": decode cuBLAS warmup failed (" + std::to_string((int) st) + ")";
                return false;
            }
        }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        destroy_cublas(m);
        (void) cudaGetLastError();
        err = m.o.arch + ": decode cuBLAS warmup sync failed";
        return false;
    }
    return true;
}

void destroy_cublas(Model& m) {
    const core::OnDevice on(m.dev);
    if (m.cublas_dec) {
        auto* dec = static_cast<CublasDec*>(m.cublas_dec);
        if (dec->h) cublasDestroy(dec->h);
        if (dec->ws) cudaFree(dec->ws);
        delete dec;
        m.cublas_dec = nullptr;
    }
    if (m.cublas_pre) {
        cublasDestroy(static_cast<cublasHandle_t>(m.cublas_pre));
        m.cublas_pre = nullptr;
    }
}

void lossless_chunk_act(Model& m, const float* x, int, int64_t cols, int T, cudaStream_t s) {
    kernels::to_bf16(x, static_cast<uint16_t*>(m.cs.xq), (int64_t) T * cols, s);
}

void lossless_gemm(Model& m, const Linear& l, const void* x_bf16, float* y, int T, cudaStream_t s, bool prefill) {
    auto* dec = prefill ? nullptr : static_cast<CublasDec*>(m.cublas_dec);
    cublasHandle_t h = prefill ? static_cast<cublasHandle_t>(m.cublas_pre) : (dec ? dec->h : nullptr);
    if (!h) {
        basalt::log::error("basalt", "dense: cuBLAS handle is null");
        std::abort();
    }
    if (const cublasStatus_t st = cublasSetStream(h, s); st != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "dense: cublasSetStream failed (%d)", (int) st);
        std::abort();
    }
    if (!prefill && dec && dec->ws) {
        if (const cublasStatus_t st = cublasSetWorkspace(h, dec->ws, dec->ws_bytes); st != CUBLAS_STATUS_SUCCESS) {
            basalt::log::error("basalt", "dense: cublasSetWorkspace failed (%d)", (int) st);
            std::abort();
        }
    }
    const auto* x16 = static_cast<const uint16_t*>(x_bf16);
    if (l.type == kTypeBf16) {
        cublas_bf16_gemm(h, static_cast<const uint16_t*>(l.w), l.rows, l.cols, x16, T, y, l.rows);
        return;
    }
    // Bounded transient row-slice dequant in pre-allocated arena scratch (graph-capture safe, 0 persistent VRAM)
    const int64_t step = std::min<int64_t>(l.rows, kDequantSliceRows);
    uint16_t* buf = prefill ? m.cs.bf16_w : m.ws.bf16_w;
    const auto* w_u8 = static_cast<const uint8_t*>(l.w);
    const uint8_t* w_sc = w_u8 + (size_t) l.rows * (size_t) l.cols / 2;
    const bool tiled = (l.type == kTypeNvfp4Planes);
    for (int64_t r0 = 0; r0 < l.rows; r0 += step) {
        const int64_t rn = std::min<int64_t>(step, l.rows - r0);
        if (l.type == kTypeF8) kernels::dequant_f8_to_bf16(w_u8, l.scale, l.row_scales, r0, rn, l.cols, buf, s);
        else kernels::dequant_nvfp4_split_to_bf16(w_u8, w_sc, l.scale, r0, rn, l.cols, buf, s, tiled);
        cublas_bf16_gemm(h, buf, rn, l.cols, x16, T, y + r0, l.rows);
    }
}

void lossless_prod_add(Model& m, const Linear& l, const void* y_bf16, uint16_t* resid, int T, cudaStream_t s) {
    lossless_gemm(m, l, y_bf16, m.ws.tmp, T, s, false);
    kernels::add_scaled(resid, m.ws.tmp, nullptr, (int64_t) T * l.rows, s);
}

void moe_apply_chunk(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T,
                     cudaStream_t s, cudaEvent_t shared_ready) {
    namespace fp4 = prefill::fp4;
    const Geometry& g = m.g;
    MoeScratch& ms = m.moe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(L.experts_type, H, F), E, H, F, L.experts_type};
    const bool type40_ozaki = (L.experts_type == kernels::moe::kTypeNvfp4) && !m.o.lossy_fp4_prefill && !m.o.diag_w4a16_prefill && (((H | F) & 127) == 0);
    const bool use_ozaki = !m.o.diag_w4a16_prefill && ((L.experts_type == kTypeNvfp4Split) || type40_ozaki);
    const int pair_cap = (use_ozaki || (L.experts_type == kernels::moe::kTypeNvfp4 && m.o.lossy_fp4_prefill)) ? 32768 : kernels::kPlanMaxPairs;
    const int max_tile = m.moe_tile_rows > 0 ? m.moe_tile_rows : kMoeTile;
    const int tile_cap = std::min(max_tile, std::max(1, pair_cap / K));
    for (int t0 = 0; t0 < T; t0 += tile_cap) {
        const int n = std::min(tile_cap, T - t0), pairs = n * K;
        const float* x = xn + (size_t) t0 * H;
        kernels::bf16_rows_dot(x, L.router, ms.logits, n, ld, H, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        if (use_ozaki) {
            if (!type40_ozaki) {
                if (static std::atomic<bool> warned{false}; m.o.lossy_fp4_prefill && !warned.exchange(true, std::memory_order_relaxed))
                    basalt::log::warn("basalt elysium", "--lossy-fp4-prefill ignored on NVFP4_SPLIT routed experts; lossless Ozaki-S3 stays active");
            }
            if (!ms.a4x || !ms.a4h) {
                basalt::log::error("basalt", "dense: ozaki scratch a4x/a4h not allocated");
                std::abort();
            }
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            const bool small_m = (int64_t) pairs <= (int64_t) E * 12;
            fp4::ozaki_plan_blocks(ms.bounds, E, ms.blk_off, small_m, s);
            if (type40_ozaki) fp4::ozaki_quantize_type40_f32(x, nullptr, n, H, H, ms.a4x, s);
            else fp4::ozaki_quantize_f32(x, nullptr, n, H, H, ms.a4x, s);
            auto* h_bf16 = reinterpret_cast<uint16_t*>(ms.gu);
            fp4::OzakiMoeArgs p{};
            p.base = L.experts; p.stride = ex.blob; p.blobs = L.expert_blobs; p.bounds = ms.bounds; p.blk_off = ms.blk_off;
            p.ids = ms.tok; p.n_experts = E; p.hidden = H; p.ff = F; p.blocks = fp4::ozaki_max_blocks(pairs, E, small_m);
            p.w_rows = 2 * F; p.w_cols = H; p.a4 = ms.a4x; p.a4_rows = n; p.dst_bf16 = h_bf16; p.ld_dst = F;
            p.swiglu = true; p.small_m = small_m;
            if (type40_ozaki) { p.tail_off = kernels::moe::tail_offset(H, F); fp4::ozaki_moe_type40(p, s); }
            else fp4::ozaki_moe_split(p, s);
            if (type40_ozaki) fp4::ozaki_quantize_type40_bf16(h_bf16, nullptr, pairs, F, F, ms.a4h, s);
            else fp4::ozaki_quantize_bf16(h_bf16, nullptr, pairs, F, F, ms.a4h, s);
            fp4::OzakiMoeArgs d = p;
            d.swiglu = false; d.ids = nullptr; d.dst_ids = ms.dst; d.w_rows = H; d.w_cols = F;
            d.a4 = ms.a4h; d.a4_rows = pairs; d.dst_bf16 = nullptr; d.dst_f32 = ms.y; d.ld_dst = H;
            if (type40_ozaki) { d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36); fp4::ozaki_moe_type40(d, s); }
            else fp4::ozaki_moe_split(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else if (L.experts_type != kernels::moe::kTypeNvfp4 || !m.o.lossy_fp4_prefill) {
            kernels::moe_plan(ms.idx, n, K, E, L.expert_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
            const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, pairs};
            kernels::moe::gate_up_tile(ex, tp, x, n, ms.xh, ms.h16, s);
            kernels::moe::down_tile(ex, tp, ms.h16, ms.y, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else {
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            fp4::plan_blocks(ms.bounds, E, ms.tile_off, ms.blk_off, s);
            fp4::quantize_tokens(x, n, H, H, ms.a4x, ms.gsx, s, true);
            auto* h16 = reinterpret_cast<uint16_t*>(ms.gu);
            fp4::Product p{};
            p.base = L.experts; p.stride = ex.blob; p.blk_off = ms.blk_off; p.blocks = fp4::max_blocks(pairs, E);
            p.n = E; p.w_rows = 2 * F; p.w_cols = H; p.a4 = ms.a4x; p.gs = ms.gsx; p.bounds = ms.bounds; p.ids = ms.tok;
            p.tokens = n; p.swiglu = true; p.tail_off = kernels::moe::tail_offset(H, F); p.dst_f16 = h16; p.ld_dst = F; p.two = true;
            fp4::run(p, s);
            fp4::quantize_f16(h16, ms.bounds, ms.tile_off, E, ms.a4h, ms.gsh, F, F, pairs, s);
            fp4::Product d = p;
            d.swiglu = false; d.ids = nullptr; d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36); d.w_rows = H; d.w_cols = F;
            d.a4 = ms.a4h; d.gs = ms.gsh; d.tile_off = ms.tile_off; d.dst_f16 = reinterpret_cast<uint16_t*>(ms.y);
            d.dst = nullptr; d.dst_ids = ms.dst; d.ld_dst = H;
            fp4::run(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine_f16(resid + (size_t) t0 * H, d.dst_f16, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        }
    }
}

void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    const int32_t own[2] = {0, T};
    cudaMemcpyAsync(b.bounds, bounds ? bounds : own, sizeof own, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (tokens == nullptr && rows == nullptr) return;   // the residual is placed by the caller
    // the chunk's input rows in FP32 (tmp), then the BF16 residual (the BF16 embedding rows exactly)
    if (rows != nullptr) {
        cudaMemcpyAsync(b.tmp, rows, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, T, H, b.tmp, s);
    }
    kernels::to_bf16(b.tmp, residual(b), (int64_t) T * H, s);
    // the drafter's history needs the chunk's inputs: its next-token embeddings are the chunk's own rows 1..T-1
    if (st.mtp_kc != nullptr) cudaMemcpyAsync(b.cat, b.tmp, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    const cudaStream_t s = st.stream;
    // A chunk gives no logits (a prompt's last token runs as a decode window), so the last layer's rows are read only by
    // a drafter: the MTP history takes every row's final hidden state, a block drafter the rows of its target layers.
    // When neither reads them, the last layer leaves only what the session keeps: an attention layer its cells; its FFN
    // is not run.
    const bool last_read = read_last || st.mtp_kc != nullptr || (m.o.cpu_mtp && m.cpu_mtp != nullptr) ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), g.n_layers - 1) !=
                                        taps->target_layers.end());
    // K/V streaming: the next attention layer that attends gets its earlier far cells staged meanwhile
    const auto prefetch_from = [&](int il0) {
        if (m.stage.at >= pos) return;
        for (int j = il0; j < l1; ++j)
            if (w.layers[(size_t) j].kind == Mixer::Attention) {
                if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, s);
                return;
            }
    };
    prefetch_from(l0);
    size_t next_target = 0;
    if (taps)
        while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < l0) ++next_target;
    for (int il = l0; il < l1; ++il) {
        const Layer& L = w.layers[(size_t) il];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) {
            chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s);
        } else {
            const int ai = m.attn_index[(size_t) il];
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread, st.far_kv[(size_t) ai]);
            if (!unread) prefetch_from(il + 1);
        }
        if (unread) break;
        chunk_ffn(m, L, T, s);
        if (taps && next_target < taps->target_layers.size() && taps->target_layers[next_target] == il)
            chunk_tap(m, st, T, *taps, next_target++);
    }
}

void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j) {
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    const Linear& fc = taps.fc[j];
    kernels::to_f32(residual(b), b.xn, (int64_t) T * H, s);   // the target layer's rows for the drafter's fc
    chunk_act(m, b.xn, fc.type, H, T, s);
    gemm(m, fc, j == 0 ? b.dacc : b.tmp, T, s);
    if (j > 0) kernels::add_scaled(b.dacc, b.tmp, nullptr, (int64_t) T * H, s);
}

void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos) {
    const BlockDrafter& bd = m.w.dflash;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    kernels::rms_norm_rows(dacc, bd.hidden_norm, b.xn, n, H, bd.eps, s);
    chunk_act(m, b.xn, bd.layers[0].k.type, H, n, s);
    std::vector<int32_t> p3;
    text_positions(p3, n, pos, 0);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    struct ChunkOps {   // the chunk's products of the keys and values (chunk_act's activations)
        Model& m;
        const BlockDrafter& bd;
        cudaStream_t s;
        spec::dflash2::LayerVecs layer(int l) const {
            const BlockDrafter::Layer& D = bd.layers[(size_t) l];
            return {D.attn_norm, D.ffn_norm, D.q_norm, D.k_norm, D.base_a, D.base_f};
        }
        void kv(int l, const void*, float* k, float* v, int rows) {
            gemm(m, bd.layers[(size_t) l].k, k, rows, s);
            gemm(m, bd.layers[(size_t) l].v, v, rows, s);
        }
    } ops{m, bd, s};
    spec::dflash2::context_layers(ops, (int) bd.layers.size(), block_shape(m, bd), nullptr, b.k, b.v, b.pos, n, st.dk.data(),
                                  st.dv.data(), pos, st.dctx_cap, s);
}

bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    if (m.o.drafter == Drafter::Block) block_ctx_chunk(m, st, b.dacc, T, pos);   // the chunk's rows become its context
    if (!cuda_ok("dense chunk", err)) return false;
    if (st.mtp_kc == nullptr) return true;
    // the drafter's pairs (main's normed row at cell c, the input row at c + 1): the waiting tail first
    kernels::rms_norm_rows(residual(b), w.out_norm, b.hn + H, T, H, g.eps, s);
    const bool tail = st.tail_cell == pos - 1 && pos > 0;
    const int32_t prev_tail[3] = {st.tail_pos3[0], st.tail_pos3[1], st.tail_pos3[2]};
    if (tail) cudaMemcpyAsync(b.hn, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(st.tail, b.hn + (size_t) T * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    st.tail_cell = pos + T - 1;
    if (pos3 != nullptr) {
        const int32_t* last = pos3 + (size_t) (T - 1) * 3;
        st.tail_pos3[0] = last[0];
        st.tail_pos3[1] = last[1];
        st.tail_pos3[2] = last[2];
    } else {
        st.tail_pos3[0] = st.tail_pos3[1] = st.tail_pos3[2] = (int32_t) (pos + T - 1 + st.rope_delta);
    }
    // the embeddings moved past the normed rows: emb rows [T][H] at b.cat, normed rows at b.hn (+H when no tail)
    const int n = tail ? T : T - 1;
    if (n <= 0) return true;
    std::vector<int32_t> mtp_pos3;
    if (pos3 != nullptr) {
        mtp_pos3.resize((size_t) n * 3);
        size_t dst = 0;
        if (tail) {
            mtp_pos3[0] = prev_tail[0];
            mtp_pos3[1] = prev_tail[1];
            mtp_pos3[2] = prev_tail[2];
            dst = 3;
        }
        if (T > 1) std::copy(pos3, pos3 + (size_t) (T - 1) * 3, mtp_pos3.data() + dst);
    }
    return mtp_chunk(m, st, tail ? b.hn : b.hn + H, nullptr, tail ? b.cat : b.cat + H, n, tail ? pos - 1 : pos, err,
                     pos3 != nullptr ? mtp_pos3.data() : nullptr);
}

bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced) {
    if (m.split) return split_chunk(m, st, tokens, rows, T, pos, pos3, err);
    if (!m.ensure_chunk(err)) return false;
    chunk_start(m, st, tokens, rows, T, pos3);
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    if (!paced) {
        chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps);
    } else {
        constexpr int kSlice = 2;   // layers a slice launches
        for (int l0 = 0, i = 0; l0 < m.g.n_layers; l0 += kSlice, ++i) {
            if (i >= 2) cudaEventSynchronize(m.pace[i % 2]);   // the slice before the last has run
            // the slice's share of the step budget: its rows times its part of the layers
            const int64_t cost = ((int64_t) T * std::min(kSlice, m.g.n_layers - l0) + m.g.n_layers - 1) / m.g.n_layers;
            model::beside_take(cost);
            chunk_layers(m, st, T, pos, l0, std::min(m.g.n_layers, l0 + kSlice), taps);
            cudaEventRecord(m.pace[i % 2], st.stream);
        }
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err) {
    if (n <= 0 || n > kWindow) {
        err = "block drafter context: invalid row count";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    int32_t p3[kWindow * 3];
    for (int t = 0; t < n; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(b.bpos, p3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bool all_wg = on_wg(bd.layers[0].k.type);
    for (const BlockDrafter::Layer& D : bd.layers)
        all_wg = all_wg && D.k.type == bd.layers[0].k.type && D.v.type == bd.layers[0].k.type;
    auto run_body = [&]() {
        kernels::PdlScope pdl(true, true);
        const void* xq = wnorm(m, st.dacc, bd.hidden_norm, all_wg ? nullptr : b.xn, bd.layers[0].k.type, H, n, bd.eps, s);
        BlockOps ops{m, bd, s};
        ops.kx = all_wg ? nullptr : b.xn;
        spec::dflash2::context_layers(ops, (int) bd.layers.size(), block_shape(m, bd), xq, b.bk, b.bv, b.bpos, n,
                                      st.dk.data(), st.dv.data(), pos, st.dctx_cap, s, b.pos0);
    };
    cudaGraphExec_t& ge = st.bctx_wg[n];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter context graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("block drafter context", err);
    }
    run_body();
    if (!cuda_ok("block drafter context", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        run_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
        } else {
            if (graph) cudaGraphDestroy(graph);
            ge = nullptr;
        }
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter context", err);
}

}  // namespace basalt::dense
