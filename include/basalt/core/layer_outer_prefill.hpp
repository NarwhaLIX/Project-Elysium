// include/basalt/core/layer_outer_prefill.hpp - generic layer-outer offloaded prefill scheduler.
//
// Executes prompt prefill in layer-outer order over a canonical token chunk grid (chunk size `tau`, default 256,
// aligned to absolute token positions) so each layer's offloaded weights can be staged ONCE across all prompt chunks.
// Parameterized strictly by `row_bytes` and caller callbacks, with zero dependency on any specific expert tier or
// model architecture (supporting standard single-stream hidden states as well as wide multi-stream residual layouts).
//
// Two storage modes for the ping-pong activation tape (`2 * n_tokens * row_bytes`):
//   Mode A (VRAM-resident): when the ping-pong tape fits within the VRAM tape budget (borrowed `vram_loan` or owned
//     device allocation capped by `tape_cap_bytes`), all layers ping-pong strictly in VRAM.
//   Mode B (Pinned-RAM spill): when the full tape exceeds the VRAM cap (or device allocation fails), the ping-pong
//     tape resides in pinned host memory (with aligned pageable fallback) and only a small `2 * max_chunk_n * row_bytes`
//     device staging pair is held on the GPU.
//
// Callbacks MUST enqueue any GPU work touching `in_dev` / `out_dev` / `dst_dev` / `src_dev` on `cfg.stream`.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// Default chunk size for layer-outer prefill (multiple of 64 to keep recurrent WY scratch compact).
inline constexpr int kLayerOuterTau = 256;

/// Configuration for `run_layer_outer_prefill`.
struct LayerOuterConfig {
    int n_layers = 0;
    int n_tokens = 0;
    int64_t pos0 = 0;
    int tau = kLayerOuterTau;
    size_t row_bytes = 0;
    /// Optional caller-owned VRAM buffer lent for the ping-pong tape (Mode A) or chunk staging (Mode B).
    uint8_t* vram_loan = nullptr;
    uint64_t vram_loan_bytes = 0;
    /// Upper bound on VRAM used by the ping-pong tape; tapes larger than this spill to pinned host RAM.
    uint64_t tape_cap_bytes = 512ull << 20;
    cudaStream_t stream = nullptr;
};

/// Model-agnostic callbacks driving embedding, per-layer staging, chunk execution, and finalization.
struct LayerOuterCallbacks {
    /// Required: embed chunk `[c0, c0 + n)` into `dst_dev` (`n * row_bytes` bytes on device).
    std::function<bool(int c0, int n, uint8_t* dst_dev, std::string& err)> embed_chunk;
    /// Optional: invoked once before layer `layer` processes all chunks (e.g. stage layer weights once).
    std::function<bool(int layer, std::string& err)> begin_layer;
    /// Required: run `layer` on chunk `[c0, c0 + n)` from `in_dev` to `out_dev` (each `n * row_bytes` bytes).
    std::function<bool(int layer, int c0, int n, const uint8_t* in_dev, uint8_t* out_dev, std::string& err)> run_layer_chunk;
    /// Optional: invoked once after layer `layer` finishes (or aborts after `begin_layer` succeeded).
    std::function<bool(int layer, std::string& err)> end_layer;
    /// Optional: consume final hidden state of chunk `[c0, c0 + n)` after all layers complete.
    std::function<bool(int c0, int n, const uint8_t* src_dev, std::string& err)> finish_chunk;
    /// Optional: progress callback reporting cumulative completed token-equivalents.
    std::function<void(int done_tokens)> progress;
    /// Optional: cancellation predicate; returning true aborts cleanly between chunks/layers.
    std::function<bool()> stop;
};

/// Execution telemetry returned by `run_layer_outer_prefill`.
struct LayerOuterStats {
    int chunks = 0;
    int layers_run = 0;
    uint64_t tape_bytes = 0;
    bool spilled_to_host = false;
    uint64_t host_spill_bytes = 0;
};

/// One chunk on the canonical absolute-position grid.
struct LayerOuterChunk {
    int c0 = 0;
    int n = 0;
    int64_t pos = 0;
};

/// Canonical chunk grid matching chunk-outer prefill: each chunk ends at the next multiple of `tau` of absolute
/// position (`pos0 + c0`), or at `pos0 + n_tokens`.
std::vector<LayerOuterChunk> layer_outer_chunks(int64_t pos0, int n_tokens, int tau);

/// Runs layer-outer prefill over `[pos0, pos0 + n_tokens)` across `n_layers` layers.
/// Synchronizes `cfg.stream` before releasing any owned buffers and before returning.
bool run_layer_outer_prefill(const LayerOuterConfig& cfg, const LayerOuterCallbacks& cb,
                             LayerOuterStats* stats, std::string& err);

}  // namespace basalt::core
