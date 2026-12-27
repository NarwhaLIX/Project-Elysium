// src/dense/forward.cpp - a decode window of the dense stack: its commit, its layers' body, and its launch as a graph.
#include "forward_ops.hpp"

namespace basalt::dense {

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    if (m.n_gdn == 0 || n <= 0) return;
    cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    if (b.rec_vtilde && b.rec_cumg) {
        a.v_tilde = b.rec_vtilde + (size_t) st.rec_row * g.value_width();
        a.cum_g = b.rec_cumg + (size_t) st.rec_row * g.gdn_v_heads;
        a.v_stride = (size_t) m.rows * g.value_width();
        if (st.acc_path_len > 0 && b.acc_path) {
            int32_t* d_path = b.acc_path + st.rec_row;
            cudaMemcpyAsync(d_path, st.acc_path_host, (size_t) std::min(n, st.acc_path_len) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s);
            a.acc_path = d_path;
        }
    }
    st.acc_path_len = 0;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    a.n_keep = st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

namespace {

// The window's layers on the device, all from device inputs, so they capture once per row count.
void window_layers_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree = nullptr) {
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s);
}

void window_head(Model& m, SessionState& st, int T, uint32_t head_skip_mask) {
    if (m.lb > 0) return;   // the second card of a split has no head
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    run_head_masked(m, b.x, b.xn, st.logits, T, head_skip_mask, need_xn, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree = nullptr,
                 uint32_t head_skip_mask = 0u) {
    window_layers_body(m, st, T, pos, tree);
    window_head(m, st, T, head_skip_mask);
}

}  // namespace

namespace {

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones).  `tokens` null: the card takes its rows from the other (a split's second card).
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree = nullptr, uint32_t head_skip_mask = 0) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    // a one-row window writes the other state buffer (st.alt_ready); the graph is the one of the buffer in use
    st.alt_ready = T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // a lone window's GDN rows from the window scratch's first row
    const uint32_t tail_only = (T >= 2 && T <= 32) ? ((1u << (T - 1)) - 1u) : 0u;
    const bool use_tail_wg = head_skip_mask != 0u && head_skip_mask == tail_only && tree == nullptr && m.lb == 0;
    const bool uncaptured_skip = head_skip_mask != 0u && !use_tail_wg && tree == nullptr && m.lb == 0 && m.hand == nullptr;
    if (m.tier != nullptr || uncaptured_skip) {
        window_body(m, st, T, pos, nullptr, head_skip_mask);
        return cuda_ok("dense window", err);
    }
    const uint32_t graph_mask = use_tail_wg ? tail_only : 0u;
    cudaGraphExec_t& wg = (use_tail_wg ? st.body_wg : (tree ? st.tree_wg : st.wg))[st.gdn != st.gdn_first ? 1 : 0][T];
    if (wg) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
        return cuda_ok("dense window", err);
    }
    // The first window of T rows runs as launched, then is captured for the next ones.  A layer split's window waits on the
    // other card's inside its graph: it is captured first and only its graph runs, so no kernel loads lazily (which waits for
    // the card to idle) while a wait holds the card.
    const bool split = m.hand != nullptr;
    if (!split) {
        window_body(m, st, T, pos, tree, graph_mask);
        if (!cuda_ok("dense window", err)) return false;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree, graph_mask);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree, uint32_t head_skip_mask) {
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree, 0u)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree, head_skip_mask);
}

}  // namespace basalt::dense
