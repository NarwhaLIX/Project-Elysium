// src/core/layer_outer_prefill.cpp - see include/basalt/core/layer_outer_prefill.hpp.
#include "basalt/core/layer_outer_prefill.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {

constexpr size_t kHostAlign = 4096;

struct TapeGuard {
    cudaStream_t stream = nullptr;
    uint8_t* dev_owned = nullptr;
    uint8_t* host_pinned = nullptr;
    uint8_t* host_aligned = nullptr;
    bool armed_sync = false;

    ~TapeGuard() {
        if (armed_sync) (void) cudaStreamSynchronize(stream);
        if (dev_owned) (void) cudaFree(dev_owned);
        if (host_pinned) (void) cudaFreeHost(host_pinned);
        if (host_aligned) platform::free_aligned(host_aligned);
    }

    TapeGuard(const TapeGuard&) = delete;
    TapeGuard& operator=(const TapeGuard&) = delete;
    explicit TapeGuard(cudaStream_t s) : stream(s) {}
};

bool check_cuda(cudaError_t e, const char* op, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("layer_outer_prefill: ") + op + " failed: " + cudaGetErrorString(e);
    return false;
}

bool validate_config(const LayerOuterConfig& cfg, const LayerOuterCallbacks& cb,
                     uint64_t& single_tape, uint64_t& full_tape, std::string& err) {
    if (cfg.n_layers <= 0) {
        err = "layer_outer_prefill: n_layers must be > 0";
        return false;
    }
    if (cfg.n_tokens <= 0) {
        err = "layer_outer_prefill: n_tokens must be > 0";
        return false;
    }
    if (cfg.pos0 < 0 || cfg.pos0 > std::numeric_limits<int64_t>::max() - cfg.n_tokens) {
        err = "layer_outer_prefill: invalid pos0 range";
        return false;
    }
    if (cfg.tau <= 0) {
        err = "layer_outer_prefill: tau must be > 0";
        return false;
    }
    if (cfg.row_bytes == 0) {
        err = "layer_outer_prefill: row_bytes must be > 0";
        return false;
    }
    if (!cb.embed_chunk || !cb.run_layer_chunk) {
        err = "layer_outer_prefill: embed_chunk and run_layer_chunk callbacks are required";
        return false;
    }
    const uint64_t t_u64 = (uint64_t) cfg.n_tokens;
    const uint64_t rb_u64 = (uint64_t) cfg.row_bytes;
    if (t_u64 > (std::numeric_limits<uint64_t>::max() / 2ull) / rb_u64) {
        err = "layer_outer_prefill: tape size overflow";
        return false;
    }
    single_tape = t_u64 * rb_u64;
    full_tape = 2ull * single_tape;
    if (full_tape > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "layer_outer_prefill: tape exceeds addressable size_t";
        return false;
    }
    return true;
}

bool run_vram_tape(const LayerOuterConfig& cfg, const LayerOuterCallbacks& cb,
                   const std::vector<LayerOuterChunk>& chunks, uint8_t* dev_base,
                   uint64_t single_tape, TapeGuard& guard, LayerOuterStats& st, std::string& err) {
    const uint64_t rb = (uint64_t) cfg.row_bytes;
    uint8_t* tape[2] = {dev_base, dev_base + single_tape};

    for (const LayerOuterChunk& ch : chunks) {
        if (cb.stop && cb.stop()) {
            err = "layer_outer_prefill: cancelled";
            return false;
        }
        if (!cb.embed_chunk(ch.c0, ch.n, tape[0] + (uint64_t) ch.c0 * rb, err)) return false;
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cb.stop && cb.stop()) {
            err = "layer_outer_prefill: cancelled";
            return false;
        }
        if (cb.begin_layer && !cb.begin_layer(l, err)) return false;
        const uint8_t* src_buf = tape[l & 1];
        uint8_t* dst_buf = tape[(l + 1) & 1];
        bool ok = true;
        for (const LayerOuterChunk& ch : chunks) {
            if (cb.stop && cb.stop()) {
                err = "layer_outer_prefill: cancelled";
                ok = false;
                break;
            }
            const uint64_t off = (uint64_t) ch.c0 * rb;
            if (!cb.run_layer_chunk(l, ch.c0, ch.n, src_buf + off, dst_buf + off, err)) {
                ok = false;
                break;
            }
        }
        if (cb.end_layer) {
            std::string end_err;
            if (!cb.end_layer(l, end_err) && ok) {
                err = std::move(end_err);
                ok = false;
            }
        }
        if (!ok) return false;
        ++st.layers_run;
        if (cb.progress) {
            cb.progress((int) (((int64_t) cfg.n_tokens * (l + 1)) / cfg.n_layers));
        }
    }

    if (cb.finish_chunk) {
        const uint8_t* final_buf = tape[cfg.n_layers & 1];
        for (const LayerOuterChunk& ch : chunks) {
            if (cb.stop && cb.stop()) {
                err = "layer_outer_prefill: cancelled";
                return false;
            }
            if (!cb.finish_chunk(ch.c0, ch.n, final_buf + (uint64_t) ch.c0 * rb, err)) return false;
        }
    }
    const bool synced = check_cuda(cudaStreamSynchronize(cfg.stream), "cudaStreamSynchronize", err);
    if (synced) guard.armed_sync = false;
    return synced;
}

bool run_host_spill_tape(const LayerOuterConfig& cfg, const LayerOuterCallbacks& cb,
                         const std::vector<LayerOuterChunk>& chunks, int max_chunk_n,
                         uint64_t single_tape, uint64_t full_tape, TapeGuard& guard,
                         LayerOuterStats& st, std::string& err) {
    const uint64_t rb = (uint64_t) cfg.row_bytes;
    st.spilled_to_host = true;

    if (cudaHostAlloc((void**) &guard.host_pinned, (size_t) full_tape, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        guard.host_pinned = nullptr;
        guard.host_aligned = (uint8_t*) platform::alloc_aligned((size_t) full_tape, kHostAlign);
        if (!guard.host_aligned) {
            err = "layer_outer_prefill: failed to allocate host spill tape (" +
                  std::to_string((unsigned long long) full_tape) + " bytes)";
            return false;
        }
        basalt::log::warn("basalt elysium",
                          "layer_outer_prefill: pinned host tape (%llu B) unavailable; using aligned pageable host tape",
                          (unsigned long long) full_tape);
    }
    guard.armed_sync = true;
    uint8_t* host_base = guard.host_pinned ? guard.host_pinned : guard.host_aligned;
    uint8_t* host_tape[2] = {host_base, host_base + single_tape};

    const uint64_t chunk_bytes = (uint64_t) max_chunk_n * rb;
    const uint64_t stage_bytes = 2ull * chunk_bytes;
    uint8_t* stage_base = nullptr;
    if (cfg.vram_loan != nullptr && cfg.vram_loan_bytes >= stage_bytes) {
        stage_base = cfg.vram_loan;
        guard.armed_sync = true;
    } else {
        if (!check_cuda(cudaMalloc((void**) &guard.dev_owned, (size_t) stage_bytes), "cudaMalloc(stage)", err)) {
            return false;
        }
        stage_base = guard.dev_owned;
        guard.armed_sync = true;
    }
    uint8_t* dev_in = stage_base;
    uint8_t* dev_out = stage_base + chunk_bytes;

    for (const LayerOuterChunk& ch : chunks) {
        if (cb.stop && cb.stop()) {
            err = "layer_outer_prefill: cancelled";
            return false;
        }
        if (!cb.embed_chunk(ch.c0, ch.n, dev_in, err)) return false;
        const uint64_t bytes = (uint64_t) ch.n * rb;
        if (!check_cuda(cudaMemcpyAsync(host_tape[0] + (uint64_t) ch.c0 * rb, dev_in, (size_t) bytes,
                                        cudaMemcpyDeviceToHost, cfg.stream),
                        "cudaMemcpyAsync(embed D2H)", err)) {
            return false;
        }
        st.host_spill_bytes += bytes;
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cb.stop && cb.stop()) {
            err = "layer_outer_prefill: cancelled";
            return false;
        }
        if (cb.begin_layer && !cb.begin_layer(l, err)) return false;
        const uint8_t* h_src = host_tape[l & 1];
        uint8_t* h_dst = host_tape[(l + 1) & 1];
        bool ok = true;
        for (const LayerOuterChunk& ch : chunks) {
            if (cb.stop && cb.stop()) {
                err = "layer_outer_prefill: cancelled";
                ok = false;
                break;
            }
            const uint64_t off = (uint64_t) ch.c0 * rb;
            const uint64_t bytes = (uint64_t) ch.n * rb;
            if (!check_cuda(cudaMemcpyAsync(dev_in, h_src + off, (size_t) bytes, cudaMemcpyHostToDevice, cfg.stream),
                            "cudaMemcpyAsync(layer H2D)", err) ||
                !cb.run_layer_chunk(l, ch.c0, ch.n, dev_in, dev_out, err) ||
                !check_cuda(cudaMemcpyAsync(h_dst + off, dev_out, (size_t) bytes, cudaMemcpyDeviceToHost, cfg.stream),
                            "cudaMemcpyAsync(layer D2H)", err)) {
                ok = false;
                break;
            }
            st.host_spill_bytes += 2ull * bytes;
        }
        if (cb.end_layer) {
            std::string end_err;
            if (!cb.end_layer(l, end_err) && ok) {
                err = std::move(end_err);
                ok = false;
            }
        }
        if (!ok) return false;
        ++st.layers_run;
        if (cb.progress) {
            cb.progress((int) (((int64_t) cfg.n_tokens * (l + 1)) / cfg.n_layers));
        }
    }

    if (cb.finish_chunk) {
        const uint8_t* h_final = host_tape[cfg.n_layers & 1];
        for (const LayerOuterChunk& ch : chunks) {
            if (cb.stop && cb.stop()) {
                err = "layer_outer_prefill: cancelled";
                return false;
            }
            const uint64_t off = (uint64_t) ch.c0 * rb;
            const uint64_t bytes = (uint64_t) ch.n * rb;
            if (!check_cuda(cudaMemcpyAsync(dev_in, h_final + off, (size_t) bytes, cudaMemcpyHostToDevice, cfg.stream),
                            "cudaMemcpyAsync(finish H2D)", err)) {
                return false;
            }
            st.host_spill_bytes += bytes;
            if (!cb.finish_chunk(ch.c0, ch.n, dev_in, err)) return false;
        }
    }
    const bool synced = check_cuda(cudaStreamSynchronize(cfg.stream), "cudaStreamSynchronize", err);
    if (synced) guard.armed_sync = false;
    return synced;
}

}  // namespace

std::vector<LayerOuterChunk> layer_outer_chunks(int64_t pos0, int n_tokens, int tau) {
    std::vector<LayerOuterChunk> out;
    if (n_tokens <= 0 || tau <= 0 || pos0 < 0) return out;
    for (int at = 0; at < n_tokens;) {
        const int64_t p = pos0 + at;
        const int n = (int) std::min<int64_t>((int64_t) tau - (p % tau), (int64_t) (n_tokens - at));
        out.push_back(LayerOuterChunk{at, n, p});
        at += n;
    }
    return out;
}

bool run_layer_outer_prefill(const LayerOuterConfig& cfg, const LayerOuterCallbacks& cb,
                             LayerOuterStats* stats, std::string& err) {
    err.clear();
    LayerOuterStats st{};
    struct PublishStats {
        LayerOuterStats* dst;
        const LayerOuterStats& src;
        ~PublishStats() {
            if (dst) *dst = src;
        }
    } publish{stats, st};

    uint64_t single_tape = 0;
    uint64_t full_tape = 0;
    if (!validate_config(cfg, cb, single_tape, full_tape, err)) return false;

    const std::vector<LayerOuterChunk> chunks = layer_outer_chunks(cfg.pos0, cfg.n_tokens, cfg.tau);
    if (chunks.empty()) {
        err = "layer_outer_prefill: empty chunk grid";
        return false;
    }
    int max_chunk_n = 0;
    for (const LayerOuterChunk& ch : chunks) max_chunk_n = std::max(max_chunk_n, ch.n);

    st.chunks = (int) chunks.size();
    st.tape_bytes = full_tape;

    TapeGuard guard(cfg.stream);
    const uint64_t vram_cap = cfg.vram_loan != nullptr
                                  ? std::min(cfg.vram_loan_bytes, cfg.tape_cap_bytes)
                                  : cfg.tape_cap_bytes;

    uint8_t* vram_base = nullptr;
    if (full_tape <= vram_cap) {
        if (cfg.vram_loan != nullptr) {
            vram_base = cfg.vram_loan;
            guard.armed_sync = true;
        } else if (cudaMalloc((void**) &guard.dev_owned, (size_t) full_tape) == cudaSuccess) {
            vram_base = guard.dev_owned;
            guard.armed_sync = true;
        } else {
            (void) cudaGetLastError();
            guard.dev_owned = nullptr;
            basalt::log::warn("basalt elysium",
                              "layer_outer_prefill: VRAM tape (%llu B) allocation failed; spilling tape to host RAM",
                              (unsigned long long) full_tape);
        }
    }

    if (vram_base != nullptr) {
        return run_vram_tape(cfg, cb, chunks, vram_base, single_tape, guard, st, err);
    }
    return run_host_spill_tape(cfg, cb, chunks, max_chunk_n, single_tape, full_tape, guard, st, err);
}

}  // namespace basalt::core
