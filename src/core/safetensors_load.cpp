// src/core/safetensors_load.cpp - bounded 2 x 8 MiB pinned-staging GPU uploader with automatic pageable fallback.
#include "basalt/core/safetensors_load.hpp"

#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <utility>

namespace basalt::core {
namespace {

struct DevCtx {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool pending[2] = {false, false};
};

struct BatchResources {
    uint8_t* pinned[2] = {nullptr, nullptr};
    std::vector<uint8_t> pageable;
    bool using_pinned = false;
    std::map<int, DevCtx> devs;

    ~BatchResources() {
        for (auto& [dev, ctx] : devs) {
            const OnDevice on(dev);
            if (ctx.stream) (void) cudaStreamSynchronize(ctx.stream);
            for (int s = 0; s < 2; ++s) if (ctx.ev[s]) (void) cudaEventDestroy(ctx.ev[s]);
            if (ctx.stream) (void) cudaStreamDestroy(ctx.stream);
        }
        for (int s = 0; s < 2; ++s) if (pinned[s]) (void) cudaFreeHost(pinned[s]);
    }

    DevCtx* ensure_dev(int dev, std::string& err) {
        if (auto it = devs.find(dev); it != devs.end()) return &it->second;
        const OnDevice on(dev);
        DevCtx ctx;
        cudaError_t ce = cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking);
        if (ce != cudaSuccess) {
            err = "safetensors_load: stream create failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
            return nullptr;
        }
        for (int s = 0; s < 2; ++s) {
            ce = cudaEventCreateWithFlags(&ctx.ev[s], cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                if (ctx.ev[0]) (void) cudaEventDestroy(ctx.ev[0]);
                (void) cudaStreamDestroy(ctx.stream);
                err = "safetensors_load: event create failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
                return nullptr;
            }
        }
        return &devs.emplace(dev, ctx).first->second;
    }

    bool wait_slab(int slot, std::string& err) {
        for (auto& [dev, ctx] : devs) {
            if (!ctx.pending[slot]) continue;
            const OnDevice on(dev);
            const cudaError_t ce = cudaEventSynchronize(ctx.ev[slot]);
            ctx.pending[slot] = false;
            if (ce != cudaSuccess) {
                err = "safetensors_load: event sync failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }

    void alloc_staging(uint64_t slab_bytes, bool force_pageable) {
        if (!force_pageable) {
            const cudaError_t e0 = cudaHostAlloc((void**) &pinned[0], (size_t) slab_bytes, cudaHostAllocDefault);
            const cudaError_t e1 = (e0 == cudaSuccess)
                                       ? cudaHostAlloc((void**) &pinned[1], (size_t) slab_bytes, cudaHostAllocDefault)
                                       : e0;
            if (e0 == cudaSuccess && e1 == cudaSuccess) { using_pinned = true; return; }
            for (int s = 0; s < 2; ++s) if (pinned[s]) { (void) cudaFreeHost(pinned[s]); pinned[s] = nullptr; }
            (void) cudaGetLastError();
        }
        using_pinned = false;
        pageable.resize((size_t) slab_bytes);
    }

    bool copy_pinned_chunk(int dev, DevCtx* ctx, void* dst, const uint8_t* src, uint64_t n, int& slot, std::string& err) {
        const int s = slot;
        slot ^= 1;
        if (!wait_slab(s, err)) return false;
        if (src) std::memcpy(pinned[s], src, (size_t) n);
        const OnDevice on(dev);
        cudaError_t ce = cudaMemcpyAsync(dst, pinned[s], (size_t) n, cudaMemcpyHostToDevice, ctx->stream);
        if (ce == cudaSuccess) ce = cudaEventRecord(ctx->ev[s], ctx->stream);
        if (ce != cudaSuccess) {
            err = "safetensors_load: H2D async copy failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
            return false;
        }
        ctx->pending[s] = true;
        return true;
    }

    bool copy_pageable(int dev, DevCtx* ctx, void* dst, const uint8_t* src, uint64_t n, std::string& err) {
        const OnDevice on(dev);
        cudaError_t ce = cudaMemcpyAsync(dst, src, (size_t) n, cudaMemcpyHostToDevice, ctx->stream);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(ctx->stream);
        if (ce != cudaSuccess) {
            err = "safetensors_load: pageable H2D copy failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
};

}  // namespace

SafetensorsLoadBatch::SafetensorsLoadBatch(std::string label) : label_(std::move(label)) {}

void SafetensorsLoadBatch::add_transform(void* dst_dev, uint64_t dst_bytes, int device,
                                         std::function<bool(uint8_t* out, std::string& err)> fn) {
    tasks_.push_back(StTransformTask{dst_dev, nullptr, dst_bytes, device, std::move(fn)});
}
void SafetensorsLoadBatch::add_host_transform(uint8_t* dst_host, uint64_t dst_bytes,
                                              std::function<bool(uint8_t* out, std::string& err)> fn) {
    tasks_.push_back(StTransformTask{nullptr, dst_host, dst_bytes, -1, std::move(fn)});
}
void SafetensorsLoadBatch::add_zero_fill(void* dst_dev, uint64_t bytes, int device) {
    if (bytes > 0) zeros_.push_back(StZeroFill{dst_dev, bytes, device});
}
uint64_t SafetensorsLoadBatch::total_bytes() const {
    uint64_t sum = 0;
    for (const StTransformTask& t : tasks_) sum += t.dst_bytes;
    for (const StZeroFill& z : zeros_) sum += z.bytes;
    return sum;
}

bool SafetensorsLoadBatch::execute(std::string& err) const {
    if (empty()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    BatchResources res;
    bool has_dev = false;
    uint64_t max_small = 0;
    for (const StTransformTask& t : tasks_) {
        if (t.dst_dev != nullptr && t.dst_bytes > 0) {
            has_dev = true;
            max_small = std::max(max_small, std::min(t.dst_bytes, kSlabBytes));
        }
    }
    if (has_dev) res.alloc_staging(std::max<uint64_t>(max_small, 4096ull), force_pageable_);

    int last_dev = -2;
    auto announce = [&](int dev) {
        if (dev == last_dev) return;
        last_dev = dev;
        LoadProgress::into(dev >= 0 ? LoadProgress::cuda(dev) : "ram");
    };

    uint64_t zero_bytes = 0, xform_bytes = 0;
    for (const StZeroFill& z : zeros_) {
        if (!z.dst_dev || z.bytes == 0) continue;
        announce(z.device);
        DevCtx* ctx = res.ensure_dev(z.device, err);
        if (!ctx) return false;
        const OnDevice on(z.device);
        const cudaError_t ce = cudaMemsetAsync(z.dst_dev, 0, (size_t) z.bytes, ctx->stream);
        if (ce != cudaSuccess) {
            err = "safetensors_load: cudaMemsetAsync failed on dev " + std::to_string(z.device) + ": " + cudaGetErrorString(ce);
            return false;
        }
        zero_bytes += z.bytes;
    }

    int slot = 0;
    for (const StTransformTask& t : tasks_) {
        if (!t.fn) { err = "safetensors_load: empty transform callback"; return false; }
        if (t.dst_dev == nullptr) {
            announce(-1);
            if (!t.fn(t.dst_host, err)) return false;
            xform_bytes += t.dst_bytes;
            continue;
        }
        if (t.dst_bytes == 0) { if (!t.fn(nullptr, err)) return false; continue; }
        announce(t.device);
        DevCtx* ctx = res.ensure_dev(t.device, err);
        if (!ctx) return false;
        if (t.dst_bytes <= kSlabBytes) {
            if (res.using_pinned) {
                const int s = slot;
                if (!res.wait_slab(s, err) || !t.fn(res.pinned[s], err)) return false;
                if (!res.copy_pinned_chunk(t.device, ctx, t.dst_dev, nullptr, t.dst_bytes, slot, err)) return false;
            } else {
                if (!t.fn(res.pageable.data(), err) ||
                    !res.copy_pageable(t.device, ctx, t.dst_dev, res.pageable.data(), t.dst_bytes, err))
                    return false;
            }
        } else {
            std::vector<uint8_t> big((size_t) t.dst_bytes);
            if (!t.fn(big.data(), err)) return false;
            if (res.using_pinned) {
                for (uint64_t off = 0; off < t.dst_bytes;) {
                    const uint64_t chunk = std::min(kSlabBytes, t.dst_bytes - off);
                    if (!res.copy_pinned_chunk(t.device, ctx, static_cast<uint8_t*>(t.dst_dev) + off,
                                               big.data() + off, chunk, slot, err))
                        return false;
                    off += chunk;
                }
            } else if (!res.copy_pageable(t.device, ctx, t.dst_dev, big.data(), t.dst_bytes, err)) {
                return false;
            }
        }
        xform_bytes += t.dst_bytes;
    }

    for (auto& [dev, ctx] : res.devs) {
        const OnDevice on(dev);
        const cudaError_t ce = cudaStreamSynchronize(ctx.stream);
        if (ce != cudaSuccess) {
            err = "safetensors_load: stream sync failed on dev " + std::to_string(dev) + ": " + cudaGetErrorString(ce);
            return false;
        }
        ctx.pending[0] = ctx.pending[1] = false;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info("basalt safetensors",
                      "%s: uploaded %.2f MiB transformed + %.2f MiB zero-fill (%zu tasks, %s staging) in %.1f ms",
                      label_.c_str(), (double) xform_bytes / (double) (1ull << 20),
                      (double) zero_bytes / (double) (1ull << 20), tasks_.size() + zeros_.size(),
                      has_dev ? (res.using_pinned ? "pinned 2x8MiB" : "pageable") : "host-only", ms);
    return true;
}

void SafetensorsLoadBatch::attach(LoadPlan& reads) {
    if (empty()) return;
    auto held = std::make_shared<SafetensorsLoadBatch>(std::move(*this));
    reads.after_reads([held](std::string& err) -> bool { return held->execute(err); });
}

}  // namespace basalt::core
