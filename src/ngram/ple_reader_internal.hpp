// src/ngram/ple_reader_internal.hpp - shared internal state for ple_reader.cpp and ple_reader_split.cpp.
#pragma once

#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::ngram {

inline constexpr size_t LATENCY_RING = 65536;
inline constexpr uint32_t WAYS = 8;
inline constexpr uint32_t EMPTY = 0xFFFFFFFFu;
inline constexpr double COLLECT_SPIN_US = 2000;

struct RowCache {
    struct Entry { uint32_t row = EMPTY, slot = 0; };
    static constexpr size_t block_rows = 4096;
    std::vector<Entry> index;
    std::vector<std::unique_ptr<uint8_t[]>> blocks;
    size_t width = 0;
    uint64_t sets = 0, used = 0;

    void init(uint64_t rows, uint32_t rb = ROW_BYTES) {
        sets = rows / WAYS; used = 0; width = rb;
        const size_t cap = sets * WAYS;
        index = std::vector<Entry>(cap);
        blocks = decltype(blocks)((cap + block_rows - 1) / block_rows);
    }
    uint8_t* address(uint32_t slot) { return blocks[slot / block_rows].get() + (slot % block_rows) * width; }
    uint8_t* touch(uint32_t row, const uint8_t* src) {
        if (!sets) return nullptr;
        const uint64_t x = row * 0x9E3779B97F4A7C15ull;
        Entry* first = index.data() + ((x ^ (x >> 29)) % sets) * WAYS;
        size_t i = 0;
        while (i < WAYS && first[i].row != row && first[i].row != EMPTY) ++i;
        const bool hit = i < WAYS && first[i].row == row;
        if (i == WAYS) --i;
        uint32_t slot = first[i].slot;
        if (!hit) {
            if (!src) return nullptr;
            if (first[i].row == EMPTY) {
                slot = uint32_t(used);
                const size_t b = slot / block_rows;
                if (!blocks[b]) {
                    blocks[b].reset(new(std::nothrow) uint8_t[std::min(block_rows, index.size() - b * block_rows) * width]);
                    if (!blocks[b]) return nullptr;
                }
                ++used;
            }
            std::memcpy(address(slot), src, width);
        }
        for (; i; --i) first[i] = first[i - 1];
        first[0] = {row, slot};
        return address(slot);
    }
    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) { touch(row, bytes); }
};

struct Use { uint32_t row = 0, in_page = 0; uint8_t* dst = nullptr; uint32_t bytes = 0; int32_t split_row = -1; uint64_t stage_off = 0; };

struct UseList {
    Use first{}; bool has_first = false; std::vector<Use> extra;
    bool empty() const { return !has_first; }
    size_t size() const { return (has_first ? 1u : 0u) + extra.size(); }
    void clear() { has_first = false; extra.clear(); }
    void reserve(size_t n) { if (n > 1) extra.reserve(n - 1); }
    void push_back(const Use& u) { if (!has_first) { first = u; has_first = true; } else extra.push_back(u); }
    const Use& operator[](size_t i) const { return i == 0 ? first : extra[i - 1]; }
};

template <class T, size_t N>
struct SmallPod {
    T fixed[N]; std::vector<T> heap; size_t count = 0; bool on_heap = false;
    T* data() { return on_heap ? heap.data() : fixed; }
    const T* data() const { return on_heap ? heap.data() : fixed; }
    size_t size() const { return on_heap ? heap.size() : count; }
    bool empty() const { return size() == 0; }
    T* begin() { return data(); }
    T* end() { return data() + size(); }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size(); }
    T& operator[](size_t i) { return data()[i]; }
    const T& operator[](size_t i) const { return data()[i]; }
    void spill(size_t cap) {
        const size_t n = std::min(count, N);
        heap.reserve(std::max(cap, n));
        for (size_t i = 0; i < n; ++i) heap.push_back(fixed[i]);
        on_heap = true;
    }
    void reserve(size_t cap) { if (on_heap) heap.reserve(cap); else if (cap > N) spill(cap); }
    void resize(size_t n) { if (on_heap) heap.resize(n); else if (n <= N) count = n; else { spill(n); heap.resize(n); } }
    void push_back(const T& v) {
        if (!on_heap && count < N) fixed[count++] = v;
        else { if (!on_heap) spill(std::max<size_t>(N * 2, count + 1)); heap.push_back(v); }
    }
};

struct Job { uint64_t offset = 0; int file_idx = 0; uint32_t ticket = 0; UseList uses; double issued_us = 0; bool keepalive = false; };
struct SplitRow { uint32_t row = 0; uint8_t* dst = nullptr; uint32_t pending_parts = 0; uint64_t stage_off = 0; };
struct TicketState {
    uint32_t pending = 0;
    std::vector<std::pair<uint32_t, uint8_t*>> split;
    std::vector<SplitRow> split_rows;
    std::vector<uint8_t> split_stage;
    std::string error;
};

struct PleReader::Impl {
    platform::DirectFile file;
    const uint8_t *mapped_data = nullptr, *mapped_scales = nullptr;
    bool ram_mode = false, split_mode = false, stop = false;
    uint64_t table_offset = 0, keepalive_first_page = 0, keepalive_end_page = 0, n_rows = 0;
    uint32_t row_bytes = ROW_BYTES, code_row_bytes = 0, scale_row_bytes = 0, max_inflight = 0, next_ticket = 1;
    RowAssembleFn assemble = nullptr;
    const void* assemble_ctx = nullptr;
    std::vector<SplitSegment> segments;
    uint8_t* slab = nullptr;
    std::vector<uint32_t> free_slots;
    std::vector<Job> inflight;
    std::vector<platform::Completion> delayed;
    std::deque<Job> queue;
    std::unordered_map<uint32_t, TicketState> tickets;
    RowCache cache; ReaderStats stats; size_t ring_pos = 0;
    double delay_us = 0, keep_us = 0, keep_window_us = 0, last_issue_us = 0, last_read_us = 0;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    std::string error; std::mutex mu; std::condition_variable cv_work, cv_done;
    std::atomic<uint64_t> done_gen{0}; std::thread worker;
    struct Sent { uint32_t slot; bool ok; double submit_us; };
    std::vector<Sent> sending; std::vector<platform::ReadRequest> batch_reqs; std::vector<size_t> batch_idx;

    uint8_t* slot_buf(uint32_t s) { return slab + (size_t) s * PAGE; }
    void signal_done() { done_gen.fetch_add(1, std::memory_order_release); cv_done.notify_all(); }
    bool busy() const { return free_slots.size() < max_inflight || !delayed.empty(); }
    void cancel_queued(); void record_latency(double us); void submit_queued(std::unique_lock<std::mutex>& lk);
    double keepalive_due(double now) const; void queue_keepalive();
    bool finish(const platform::Completion& c); bool process(const platform::Completion* got, int n);
    bool release_delayed(); void worker_loop();
    PleReader::Ticket issue_split(const uint32_t* rows, size_t n, uint8_t* out_raw);
    bool finish_split_uses(const Job& j, const uint8_t* buf, TicketState* ts);
    bool start_direct_worker(PleReader& self, uint32_t inflight_cap, uint64_t cache_rows, std::string& err);
};

}  // namespace basalt::ngram
