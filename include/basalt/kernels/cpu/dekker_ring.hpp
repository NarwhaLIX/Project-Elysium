// include/basalt/kernels/cpu/dekker_ring.hpp - pure C++20 preemption-immune 1024-slot ABA-safe Dekker ring.
//
// Zero OS macros or platform headers: uses standard C++20 std::atomic<uint32_t>::wait / notify_all (WaitOnAddress on
// Windows 11, futex on Linux) and basalt::platform::cpu_relax().
//
// Protocol summary:
//   - Slot seq == 0 is permanently reserved as the invalid/empty sentinel; published sequences wrap 1..UINT32_MAX.
//   - Producer invalidates target slot (s.seq = 0, seq_cst) and waits ONLY for late workers still inside that exact
//     slot 1024 dispatches ago (s.active_workers == 0, seq_cst). Preempted workers from the immediately preceding
//     batch NEVER stall publication or completion.
//   - Worker sleep/wakeup uses a seq_cst Dekker pair between `waiters_` and `job_seq_` / `shutdown_`, keeping the hot
//     spinning path 100% syscall-free and mutex-free with zero lost wakeups.
#pragma once

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>

namespace basalt::kernels::cpu {

inline constexpr uint32_t kDekkerRingSize = 1024u;
inline constexpr uint32_t kDekkerRingMask = kDekkerRingSize - 1u;
inline constexpr uint32_t kDekkerSpinIters = 4000u;

struct alignas(64) DekkerSlot {
    alignas(64) std::atomic<uint32_t> next_task{0};
    alignas(64) std::atomic<uint32_t> done_tasks{0};
    alignas(64) std::atomic<uint32_t> active_workers{0};
    alignas(64) std::atomic<uint32_t> seq{0};   // 0 = invalid sentinel; valid published seqs skip 0 on wrap
    alignas(64) uint32_t n_tasks = 0;
    int mode = 0;
    void* ctx = nullptr;
};

class DekkerRing {
public:
    DekkerRing() : slots_(new DekkerSlot[kDekkerRingSize]) {}
    DekkerRing(const DekkerRing&) = delete;
    DekkerRing& operator=(const DekkerRing&) = delete;

    static constexpr uint32_t next_seq_value(uint32_t cur) noexcept {
        const uint32_t next = cur + 1u;
        return next == 0u ? 1u : next;
    }

    uint32_t current_seq() const noexcept { return job_seq_.load(std::memory_order_acquire); }
    uint32_t peek_next_seq() const noexcept { return next_seq_value(job_seq_.load(std::memory_order_relaxed)); }
    uint32_t waiters() const noexcept { return waiters_.load(std::memory_order_relaxed); }
    bool is_shutdown() const noexcept { return shutdown_.load(std::memory_order_acquire) != 0u; }

    DekkerSlot& slot(uint32_t seq) noexcept { return slots_[seq & kDekkerRingMask]; }
    const DekkerSlot& slot(uint32_t seq) const noexcept { return slots_[seq & kDekkerRingMask]; }

    /// Producer: publish a new slot with ABA-safe seq_cst Dekker reuse protection.
    uint32_t publish_slot(uint32_t n_tasks, int mode, void* ctx = nullptr) noexcept {
        const uint32_t next = next_seq_value(job_seq_.load(std::memory_order_relaxed));
        DekkerSlot& s = slots_[next & kDekkerRingMask];

        // Invalidate target slot before checking active_workers (seq_cst Dekker pair with enter_and_run).
        s.seq.store(0u, std::memory_order_seq_cst);
        while (s.active_workers.load(std::memory_order_seq_cst) != 0u) {
            basalt::platform::cpu_relax();
        }

        s.n_tasks = n_tasks;
        s.mode = mode;
        s.ctx = ctx;
        s.next_task.store(0u, std::memory_order_relaxed);
        s.done_tasks.store(0u, std::memory_order_relaxed);
        s.seq.store(next, std::memory_order_release);

        // Publish global sequence and wake parked waiters (seq_cst Dekker pair with wait_for_job).
        job_seq_.store(next, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) != 0u) {
            job_seq_.notify_all();
        }
        return next;
    }

    /// Worker: spin up to kDekkerSpinIters pauses, optionally spin with periodic yields for `extra_spin`, then block
    /// via C++20 std::atomic<uint32_t>::wait. Returns true with updated `seen_seq` on new work, or false on shutdown.
    template <class OnSleep, class OnWake>
    bool wait_for_job(uint32_t& seen_seq, std::chrono::microseconds extra_spin,
                      std::chrono::microseconds yield_every, OnSleep&& on_sleep, OnWake&& on_wake) noexcept {
        for (uint32_t spin = 0; spin < kDekkerSpinIters; ++spin) {
            if (shutdown_.load(std::memory_order_acquire) != 0u) return false;
            const uint32_t cur = job_seq_.load(std::memory_order_acquire);
            if (cur != seen_seq) {
                seen_seq = cur;
                return true;
            }
            basalt::platform::cpu_relax();
        }
        if (extra_spin.count() > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            auto yield_at = t0 + yield_every;
            uint32_t sub = 0;
            for (;;) {
                if (shutdown_.load(std::memory_order_acquire) != 0u) return false;
                const uint32_t cur = job_seq_.load(std::memory_order_acquire);
                if (cur != seen_seq) {
                    seen_seq = cur;
                    return true;
                }
                basalt::platform::cpu_relax();
                if ((++sub & 63u) != 0u) continue;
                const auto now = std::chrono::steady_clock::now();
                if (now - t0 >= extra_spin) break;
                if (now >= yield_at) {
                    std::this_thread::yield();
                    yield_at = now + yield_every;
                }
            }
        }
        on_sleep();
        for (;;) {
            if (shutdown_.load(std::memory_order_acquire) != 0u) {
                on_wake();
                return false;
            }
            waiters_.fetch_add(1u, std::memory_order_seq_cst);
            const uint32_t cur = job_seq_.load(std::memory_order_seq_cst);
            if (cur == seen_seq && shutdown_.load(std::memory_order_seq_cst) == 0u) {
                job_seq_.wait(cur, std::memory_order_acquire);
            }
            waiters_.fetch_sub(1u, std::memory_order_release);
            if (shutdown_.load(std::memory_order_acquire) != 0u) {
                on_wake();
                return false;
            }
            const uint32_t now_seq = job_seq_.load(std::memory_order_acquire);
            if (now_seq != seen_seq) {
                on_wake();
                seen_seq = now_seq;
                return true;
            }
        }
    }

    bool wait_for_job(uint32_t& seen_seq,
                      std::chrono::microseconds extra_spin = std::chrono::microseconds{0},
                      std::chrono::microseconds yield_every = std::chrono::microseconds{50}) noexcept {
        return wait_for_job(seen_seq, extra_spin, yield_every, [] {}, [] {});
    }

    /// Worker: seq_cst Dekker enter/verify/leave around slot execution.
    template <class Fn>
    bool enter_and_run(uint32_t seen_seq, Fn&& fn) {
        DekkerSlot& s = slots_[seen_seq & kDekkerRingMask];
        s.active_workers.fetch_add(1u, std::memory_order_seq_cst);
        const bool valid = (s.seq.load(std::memory_order_seq_cst) == seen_seq);
        if (valid) fn(s, seen_seq);
        s.active_workers.fetch_sub(1u, std::memory_order_release);
        return valid;
    }

    /// Steal next task index from `s`, or -1 if invalidated or exhausted.
    static int steal_task(DekkerSlot& s, uint32_t my_seq) noexcept {
        if (s.seq.load(std::memory_order_acquire) != my_seq) return -1;
        const uint32_t i = s.next_task.fetch_add(1u, std::memory_order_relaxed);
        return i < s.n_tasks ? (int) i : -1;
    }

    /// Record completion of one stolen task.
    static void complete_task(DekkerSlot& s) noexcept {
        s.done_tasks.fetch_add(1u, std::memory_order_release);
    }

    /// Producer: return immediately once `done_tasks >= target` (preempted workers never stall the caller).
    void wait_slot_done(uint32_t seq, uint32_t target) const noexcept {
        const DekkerSlot& s = slots_[seq & kDekkerRingMask];
        while (s.done_tasks.load(std::memory_order_acquire) < target) {
            basalt::platform::cpu_relax();
        }
    }

    /// Producer: participate in work stealing on `seq` and wait for all `n_tasks` to complete.
    template <class Fn>
    void help_and_wait(uint32_t seq, Fn&& exec) {
        DekkerSlot& s = slots_[seq & kDekkerRingMask];
        for (;;) {
            const int i = steal_task(s, seq);
            if (i < 0) break;
            exec(i);
            complete_task(s);
        }
        wait_slot_done(seq, s.n_tasks);
    }

    /// Producer: close further task claims on `seq` and return the exact number of already-claimed tasks.
    uint32_t abort_slot_begin(uint32_t seq) noexcept {
        DekkerSlot& s = slots_[seq & kDekkerRingMask];
        const uint32_t prev = s.next_task.exchange(s.n_tasks, std::memory_order_acq_rel);
        return (std::min)(prev, s.n_tasks);
    }

    /// Producer: abort further claims on `seq` and wait for every already-claimed task to finish.
    uint32_t abort_slot(uint32_t seq) noexcept {
        const uint32_t claimed = abort_slot_begin(seq);
        wait_slot_done(seq, claimed);
        return claimed;
    }

    /// Teardown: wake all workers to exit. Caller MUST join all worker threads before destroying DekkerRing.
    void request_shutdown() noexcept {
        shutdown_.store(1u, std::memory_order_seq_cst);
        job_seq_.fetch_add(1u, std::memory_order_seq_cst);
        job_seq_.notify_all();
    }

private:
    alignas(64) std::atomic<uint32_t> job_seq_{0};
    alignas(64) std::atomic<uint32_t> shutdown_{0};
    alignas(64) std::atomic<uint32_t> waiters_{0};
    alignas(64) std::unique_ptr<DekkerSlot[]> slots_;
};

}  // namespace basalt::kernels::cpu
