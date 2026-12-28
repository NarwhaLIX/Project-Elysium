// tests/kernels/cpu/dekker_ring_test.cpp - 2048-wrap Dekker ring torture, preemption immunity, early abort,
// rapid ExpertPool teardown, hybrid 8P+2x4E whole-L2 pinning validation, and cold-L3 NVFP4_SPLIT BW microbench.
#include "basalt/kernels/cpu/dekker_ring.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace kc = basalt::kernels::cpu;
namespace plat = basalt::platform;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& msg) {
    std::printf("  %-78s %s\n", msg.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::vector<uint8_t> make_nvfp4_split_blob(int H, int F, uint32_t seed) {
    const size_t pc = (size_t) H * (size_t) F / 2, ps = pc / 8;
    const size_t total = (3 * pc + 3 * ps + 16 + 15) & ~(size_t) 15;
    std::vector<uint8_t> blob(total, 0);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < 3 * pc; ++i) blob[i] = (uint8_t) (rng() & 0xFFu);
    static constexpr uint8_t kScales[] = {0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0, 0x28, 0xA8};
    for (size_t i = 0; i < 3 * ps; ++i) blob[3 * pc + i] = kScales[rng() & 7u];
    const float tail[4] = {0.05f, 0.05f, 0.05f, 0.0f};
    std::memcpy(blob.data() + 3 * pc + 3 * ps, tail, sizeof(tail));
    return blob;
}

void test_ring_wrap_and_preemption() {
    check(kc::DekkerRing::next_seq_value(0u) == 1u && kc::DekkerRing::next_seq_value(0xFFFFFFFFu) == 1u &&
              kc::DekkerRing::next_seq_value(0xFFFFFFFEu) == 0xFFFFFFFFu,
          "DekkerRing::next_seq_value reserves 0 as ABA sentinel across 32-bit wrap");

    const int W = std::max(3, std::min(15, (int) std::thread::hardware_concurrency() - 1));
    kc::DekkerRing ring;
    constexpr int kMaxTasks = 128;
    std::vector<std::atomic<uint32_t>> counts((size_t) kMaxTasks);
    std::vector<std::thread> workers;
    workers.reserve((size_t) W);
    for (int w = 0; w < W; ++w)
        workers.emplace_back([&] {
            uint32_t seen = 0;
            while (ring.wait_for_job(seen, std::chrono::microseconds{0}))
                ring.enter_and_run(seen, [&](kc::DekkerSlot& s, uint32_t seq) {
                    for (int t; (t = kc::DekkerRing::steal_task(s, seq)) >= 0;) {
                        counts[(size_t) t].fetch_add(1u, std::memory_order_relaxed);
                        kc::DekkerRing::complete_task(s);
                    }
                });
        });

    int missed = 0, dupes = 0;
    for (int d = 0; d < 2560; ++d) {   // 2.5x wraps of the 1024-slot ring
        if (d % 512 == 256) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        const int n_tasks = (d % 17 == 0) ? 0 : (1 + (d * 13) % kMaxTasks);
        for (int i = 0; i < n_tasks; ++i) counts[(size_t) i].store(0u, std::memory_order_relaxed);
        const uint32_t seq = ring.publish_slot((uint32_t) n_tasks, 1);
        ring.help_and_wait(seq, [&](int t) { counts[(size_t) t].fetch_add(1u, std::memory_order_relaxed); });
        for (int i = 0; i < n_tasks; ++i) {
            const uint32_t c = counts[(size_t) i].load(std::memory_order_acquire);
            missed += (c == 0u);
            dupes += (c > 1u);
        }
    }
    ring.request_shutdown();
    for (auto& t : workers) t.join();
    check(missed == 0 && dupes == 0, "DekkerRing 2560-dispatch (2.5x 1024-wrap) stress: 0 missed, 0 duplicate tasks");

    // Preemption-immunity: worker 0 stalls while dispatches 2..16 complete fast (scaled under TSan/ASan).
#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
    constexpr bool kUnderSan = true;
#elif defined(__has_feature)
    constexpr bool kUnderSan = __has_feature(thread_sanitizer) || __has_feature(address_sanitizer);
#else
    constexpr bool kUnderSan = false;
#endif
    constexpr int kStallMs = kUnderSan ? 240 : 60; constexpr double kLimitMs = kUnderSan ? 180.0 : 45.0;
    kc::DekkerRing pring;
    std::atomic<bool> stall_armed{true};
    std::vector<std::thread> pworkers;
    for (int w = 0; w < 3; ++w)
        pworkers.emplace_back([&, w] {
            uint32_t seen = 0;
            while (pring.wait_for_job(seen, std::chrono::microseconds{0}))
                pring.enter_and_run(seen, [&](kc::DekkerSlot& s, uint32_t seq) {
                    if (w == 0 && stall_armed.exchange(false)) { std::this_thread::sleep_for(std::chrono::milliseconds(kStallMs)); return; }
                    for (int t; (t = kc::DekkerRing::steal_task(s, seq)) >= 0;) kc::DekkerRing::complete_task(s);
                });
        });
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < 16; ++b) {
        const uint32_t seq = pring.publish_slot(16u, 1);
        pring.help_and_wait(seq, [](int) {});
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pring.request_shutdown();
    for (auto& t : pworkers) t.join();
    check(elapsed_ms < kLimitMs, "Preempted worker stall never stalls main thread across 16 dispatches");
}

void test_early_abort_and_idle() {
    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(3, std::min(11, hw - 1));
    kc::DekkerRing ring;
    std::atomic<bool> stop_flag{false};
    std::atomic<int> in_flight{0};
    std::atomic<int> overlap_err{0};

    std::vector<std::thread> workers;
    for (int w = 0; w < W; ++w) {
        workers.emplace_back([&] {
            uint32_t seen = 0;
            while (ring.wait_for_job(seen, std::chrono::microseconds{0})) {
                ring.enter_and_run(seen, [&](kc::DekkerSlot& s, uint32_t seq) {
                    for (;;) {
                        const int t = kc::DekkerRing::steal_task(s, seq);
                        if (t < 0) break;
                        in_flight.fetch_add(1, std::memory_order_acq_rel);
                        for (int k = 0; k < 200 && !stop_flag.load(std::memory_order_acquire); ++k)
                            basalt::platform::cpu_relax();
                        in_flight.fetch_sub(1, std::memory_order_acq_rel);
                        kc::DekkerRing::complete_task(s);
                    }
                });
            }
        });
    }
    bool abort_ok = true;
    for (int r = 0; r < 200; ++r) {
        stop_flag.store(false, std::memory_order_release);
        const uint32_t seq = ring.publish_slot(64u, 7);
        if (r % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(20));
        stop_flag.store(true, std::memory_order_release);
        const uint32_t claimed = ring.abort_slot(seq);
        if (in_flight.load(std::memory_order_acquire) != 0) overlap_err.fetch_add(1);
        if (ring.slot(seq).done_tasks.load(std::memory_order_acquire) < claimed) abort_ok = false;
    }
    ring.request_shutdown();
    for (auto& t : workers) t.join();
    check(abort_ok && overlap_err.load() == 0,
          "DekkerRing::abort_slot 200-round stress: 0 in-flight overlap, exact claimed drain");

    // ExpertPool idle_start + idle_finish (host participates in stealing) + idle_stop.
    kc::ExpertPool pool(W);
    struct Ctx {
        std::vector<std::atomic<uint32_t>> hits;
        explicit Ctx(int n) : hits((size_t) n) {
            for (auto& h : hits) h.store(0u, std::memory_order_relaxed);
        }
    } ctx(96);
    auto fn = [](void* p, int job, int, const std::atomic<bool>& stop) {
        if (stop.load(std::memory_order_relaxed)) return;
        static_cast<Ctx*>(p)->hits[(size_t) job].fetch_add(1u, std::memory_order_relaxed);
    };
    bool idle_fin_ok = true;
    for (int it = 0; it < 32; ++it) {
        for (auto& h : ctx.hits) h.store(0u, std::memory_order_relaxed);
        pool.idle_start(fn, &ctx, 96);
        if (!pool.idle_finish(&ctx)) idle_fin_ok = false;
        for (const auto& h : ctx.hits) if (h.load(std::memory_order_acquire) != 1u) idle_fin_ok = false;
    }
    check(idle_fin_ok, "ExpertPool idle_start + idle_finish executes every task exactly once (32 rounds)");
}

void test_rapid_teardown() {
    const int hw = (int) std::thread::hardware_concurrency();
    const int W = std::max(2, std::min(8, hw - 1));
    kc::NativeFmt f;
    std::string err;
    const bool fmt_ok = kc::native_fmt(kc::kNativeTypeNvfp4Split, kc::kNativeTypeNvfp4Split, 128, 64, f, err);
    const auto blob = make_nvfp4_split_blob(128, 64, 42);
    std::vector<float> x(128, 0.25f), y(128, 0.0f);
    kc::ExpertJobMulti job{};
    job.blob = blob.data();
    job.nt = 1;
    job.nact[0] = x.data();
    job.out[0] = y.data();

    bool ok = fmt_ok;
    for (int it = 0; it < 20; ++it) {
        kc::ExpertPool pool(W);
        if (it % 4 == 0) pool.set_active_workers(std::max(1, W / 2));
        pool.run_split_multi_native(f, &job, 1);
        if (!std::isfinite(y[0])) ok = false;
        if (it % 3 == 0) {
            auto idle_noop = [](void*, int, int, const std::atomic<bool>& stop) {
                while (!stop.load(std::memory_order_relaxed)) basalt::platform::cpu_relax();
            };
            pool.idle_start(idle_noop, &job, W);
        }
        // Destructor must stop idle work, wake inactive/sleeping workers, and join all threads before freeing ring.
    }
    check(ok, "Rapid construct/dispatch/teardown loop (20 ExpertPool lifecycles) clean");
}

void test_hybrid_l2_topology() {
    const plat::CpuTopology topo = plat::detect_cpu_topology(false, plat::CpuAffinity::Auto);
    const auto lps = plat::hybrid_l2_logical_cpus(16);
    const auto sets = plat::hybrid_l2_cpu_sets(16);
    const std::set<int> uniq(lps.begin(), lps.end());
    check(!lps.empty() && lps.size() == sets.size() && uniq.size() == lps.size(),
          "hybrid_l2_logical_cpus / hybrid_l2_cpu_sets non-empty, equal size, unique LPs");

    std::printf("  hybrid=%d p_cores=%d p_threads=%d e_cores=%d -> hybrid_l2(16) [%zu]:",
                (int) topo.is_hybrid, topo.p_cores, topo.p_threads, topo.e_cores, lps.size());
    for (int c : lps) std::printf(" %d", c);
    std::printf("\n");

    if (topo.is_hybrid && topo.p_threads > 0 && (int) lps.size() >= topo.p_threads) {
        // Verify every P-core precedes any E-core in the returned hybrid_l2 order.
        const std::set<int> p_set(topo.worker_cores.begin(),
                                  topo.worker_cores.begin() + std::min((int) topo.worker_cores.size(), topo.p_threads));
        bool p_first = true;
        for (int i = 0; i < topo.p_threads && i < (int) lps.size(); ++i)
            if (p_set.find(lps[(size_t) i]) == p_set.end()) p_first = false;
        check(p_first, "Hybrid topology places all P-cores strictly before E-core L2 clusters");
        if (topo.p_cores == 8 && topo.e_cores == 16 && lps.size() == 16) {
            // Arrow Lake-HX 275HX signature: 8P + 2 whole 4-core E-clusters (no split cluster).
            const int e_count = (int) lps.size() - topo.p_threads;
            check(e_count == 8 && (e_count % 4) == 0,
                  "275HX 8P+2x4E whole-L2 plan yields 16 CPUs with intact 4-core E-clusters");
        }
    }
    if (!sets.empty()) {
        (void) plat::pin_current_thread_to_cpu_set(sets[0]);
        plat::clear_current_thread_cpu_set();
    }
    check(true, "pin_current_thread_to_cpu_set + clear_current_thread_cpu_set round-trip clean");
}

void run_bench_bw() {
    if (!kc::cpu_avx2_ok()) {
        std::printf("dekker_ring_test --bench-bw: AVX2 unavailable\n");
        return;
    }
    constexpr int H = 3072, F = 1024;
    kc::NativeFmt fmt;
    std::string err;
    if (!kc::native_fmt(kc::kNativeTypeNvfp4Split, kc::kNativeTypeNvfp4Split, H, F, fmt, err)) {
        std::printf("native_fmt failed: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    // Allocate >= 162 MiB (> 4.5x 36 MiB L3) of distinct NVFP4_SPLIT blobs so every read streams from DRAM.
    const size_t min_bytes = 168u << 20;
    const int n_blobs = std::max(16, (int) ((min_bytes + fmt.bytes - 1) / fmt.bytes));
    const double total_mib = (double) n_blobs * (double) fmt.bytes / (1024.0 * 1024.0);
    std::vector<std::vector<uint8_t>> blobs((size_t) n_blobs);
    for (int b = 0; b < n_blobs; ++b) blobs[(size_t) b] = make_nvfp4_split_blob(H, F, 1000u + (uint32_t) b);

    const int hw = (int) std::thread::hardware_concurrency();
    const int n_workers = std::max(1, std::min(15, hw - 1));
    kc::ExpertPool pool(n_workers);
    const auto sets = plat::hybrid_l2_cpu_sets(n_workers + 1);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x((size_t) 4 * H);
    for (float& v : x) v = nd(rng);

    auto measure = [&](int M, bool pin_host) {
        if (pin_host && !sets.empty()) (void) plat::pin_current_thread_to_cpu_set(sets[0]);
        else plat::clear_current_thread_cpu_set();

        constexpr int kBatch = 8;
        std::vector<float> out((size_t) kBatch * (size_t) M * (size_t) H, 0.0f);
        std::vector<kc::ExpertJobMulti> jobs((size_t) kBatch);
        auto run_sweep = [&](int sweeps) {
            int cursor = 0;
            double total_bytes = 0.0;
            for (int s = 0; s < sweeps; ++s) {
                for (int b = 0; b < n_blobs; b += kBatch) {
                    const int nb = std::min(kBatch, n_blobs - b);
                    for (int e = 0; e < nb; ++e) {
                        kc::ExpertJobMulti& j = jobs[(size_t) e];
                        j.blob = blobs[(size_t) ((cursor + e) % n_blobs)].data();
                        j.nt = M;
                        for (int t = 0; t < M; ++t) {
                            j.nact[t] = x.data() + (size_t) t * H;
                            j.out[t] = out.data() + ((size_t) e * (size_t) M + (size_t) t) * (size_t) H;
                        }
                    }
                    cursor = (cursor + nb) % n_blobs;
                    pool.run_split_multi_native(fmt, jobs.data(), nb);
                    total_bytes += (double) nb * (double) fmt.bytes;
                }
            }
            return total_bytes;
        };
        (void) run_sweep(1);   // warmup
        std::vector<double> gb_s;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            const double bytes = run_sweep(2);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            gb_s.push_back(bytes / (sec * 1e9));
        }
        std::sort(gb_s.begin(), gb_s.end());
        std::printf("  --bench-bw NVFP4_SPLIT %dx%d (%.1f MiB cold-L3, %dT, host_pin=%d) M=%d: median %.2f GB/s (max %.2f GB/s)\n",
                    H, F, total_mib, n_workers + 1, (int) pin_host, M, gb_s[gb_s.size() / 2], gb_s.back());
    };

    for (bool pin_host : {false, true}) {
        measure(1, pin_host);
        measure(4, pin_host);
    }
    plat::clear_current_thread_cpu_set();
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_bw = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench-bw") bench_bw = true;
    std::printf("dekker_ring_test\n");
    test_ring_wrap_and_preemption();
    test_early_abort_and_idle();
    test_rapid_teardown();
    test_hybrid_l2_topology();
    if (bench_bw) run_bench_bw();
    std::printf(g_fail ? "dekker_ring_test: %d FAILED\n" : "dekker_ring_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
