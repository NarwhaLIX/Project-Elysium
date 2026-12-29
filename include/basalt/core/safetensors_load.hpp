// include/basalt/core/safetensors_load.hpp - bounded pinned-staging GPU uploader for direct HF .safetensors transforms.
#pragma once

#include "basalt/core/loader.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {

/// One host-transformed buffer upload (device destination, or host destination when `dst_dev == nullptr`).
struct StTransformTask {
    void* dst_dev = nullptr;
    uint8_t* dst_host = nullptr;
    uint64_t dst_bytes = 0;
    int device = 0;
    std::function<bool(uint8_t* out, std::string& err)> fn;
};

/// One device zero-fill span (e.g. row-padded embedding/head tails).
struct StZeroFill {
    void* dst_dev = nullptr;
    uint64_t bytes = 0;
    int device = 0;
};

/// Batches host-transformed tensor uploads and device zero-fills into a single `LoadPlan::after_reads()` step.
/// Uses bounded 2 x 8 MiB pinned staging slabs (freed immediately on return) with automatic pageable fallback,
/// multi-GPU `OnDevice` scoping, and per-device stream synchronization.
class SafetensorsLoadBatch {
public:
    static constexpr uint64_t kSlabBytes = 8ull << 20;

    explicit SafetensorsLoadBatch(std::string label = "safetensors");

    void add_transform(void* dst_dev, uint64_t dst_bytes, int device,
                       std::function<bool(uint8_t* out, std::string& err)> fn);
    void add_host_transform(uint8_t* dst_host, uint64_t dst_bytes,
                            std::function<bool(uint8_t* out, std::string& err)> fn);
    void add_zero_fill(void* dst_dev, uint64_t bytes, int device);

    /// Fault-injection hook for tests: force the pageable fallback path without failing cudaHostAlloc.
    void set_force_pageable(bool on) { force_pageable_ = on; }

    bool empty() const { return tasks_.empty() && zeros_.empty(); }
    size_t task_count() const { return tasks_.size(); }
    size_t zero_count() const { return zeros_.size(); }
    uint64_t total_bytes() const;

    /// Executes all queued zero-fills and transforms synchronously across their target devices.
    bool execute(std::string& err) const;

    /// Moves this batch into a single `reads.after_reads(...)` step (no-op if empty).
    void attach(LoadPlan& reads);

private:
    std::string label_;
    std::vector<StTransformTask> tasks_;
    std::vector<StZeroFill> zeros_;
    bool force_pageable_ = false;
};

}  // namespace basalt::core
