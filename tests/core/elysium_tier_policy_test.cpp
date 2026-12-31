// tests/core/elysium_tier_policy_test.cpp - Wave E2b Track 1 CPU unit tests:
// kBusShareMin=0.15f bus floor, coupled-IMC helpers, ServeAdmissionGuard, and CLI flag parsing.
#include "basalt/core/tier_policy.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "arguments.hpp"
#include "batch_plan.hpp"
#include "preempt_policy.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using namespace basalt::core::policy;
using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

void test_ddr5_all_cpu_bus_floor() {
    CHECK(kBusShareMin == 0.15f);
    for (int p = 0; p <= 24; ++p) {
        for (int f = 0; f <= 12; ++f) {
            CHECK(adaptive_bus_count(p, f, 0.0f) == adaptive_bus_count(p, f, kBusShareMin));
            CHECK(adaptive_bus_count(p, f, -0.5f) == adaptive_bus_count(p, f, kBusShareMin));
        }
    }
    // Floor share (0.15f) keeps at least 1 probe fetch when pinned > 0 and m >= 2.
    CHECK(adaptive_bus_count(6, 0, kBusShareMin) == 1);
    CHECK(adaptive_bus_count(2, 0, kBusShareMin) == 1);
    CHECK(adaptive_bus_count(1, 0, kBusShareMin) == 0);
    CHECK(adaptive_bus_count(0, 6, kBusShareMin) == 0);

    // Sustained bus contention converges smoothly down to kBusShareMin (0.15f) and preserves 1 probe fetch.
    float share = kBusShareInit;
    for (uint32_t i = 0; i < kBusShareFastObs; ++i) share = update_bus_share(share, /*bus_busy=*/true, i);
    CHECK(share == kBusShareMin);
    CHECK(adaptive_bus_count(8, 0, share) == 1);

    // D-04: lower-bound 1-in-64 re-probe breaks left == 0 when !imc_off && nf == 0 && np >= 2.
    uint32_t tick = 0;
    int lower_probes = 0;
    for (int i = 0; i < 128; ++i) {
        const int left = adaptive_bus_reprobe(0, 4, 0, /*imc_off=*/false, [&] { return tick++; });
        if (i == 0 || i == 64) CHECK(left == 1);
        else CHECK(left == 0);
        lower_probes += (left == 1);
    }
    CHECK(lower_probes == 2);
    CHECK(update_bus_share(share, /*bus_busy=*/false, kBusShareFastObs) > kBusShareMin);

    // Lower-bound re-probe stays off when imc_off, nf > 0, or np < 2; upper-bound 1-in-32 still probes np - 1.
    uint32_t noop_tick = 0;
    for (int i = 0; i < 128; ++i) {
        CHECK(adaptive_bus_reprobe(0, 4, 0, /*imc_off=*/true, [&] { return noop_tick++; }) == 0);
        CHECK(adaptive_bus_reprobe(0, 4, 1, /*imc_off=*/false, [&] { return noop_tick++; }) == 0);
        CHECK(adaptive_bus_reprobe(0, 1, 0, /*imc_off=*/false, [&] { return noop_tick++; }) == 0);
    }
    CHECK(noop_tick == 0u);
    uint32_t hi_tick = 0;
    CHECK(adaptive_bus_reprobe(4, 4, 0, /*imc_off=*/false, [&] { return hi_tick++; }) == 3);
    CHECK(adaptive_bus_reprobe(4, 4, 0, /*imc_off=*/false, [&] { return hi_tick++; }) == 4);
}

void test_coupled_imc_helpers() {
    // 2-channel consumer laptop (alpha > 1.0): AllCPU gate active when memory-bound (max_m_e < m_star).
    CHECK(coupled_imc_all_cpu_gate(1.25, 1, 6));
    CHECK(coupled_imc_all_cpu_gate(1.25, 5, 6));
    CHECK(!coupled_imc_all_cpu_gate(1.25, 6, 6));
    CHECK(!coupled_imc_all_cpu_gate(1.25, 12, 6));

    // Multi-channel server (alpha <= 1.0): never forces AllCPU; keeps adaptive fetch_scratch splitting.
    CHECK(!coupled_imc_all_cpu_gate(1.0, 1, 6));
    CHECK(!coupled_imc_all_cpu_gate(0.75, 1, 6));
    CHECK(!coupled_imc_all_cpu_gate(1.25, 1, 0));
}

void test_serve_admission_guard() {
    std::string why;
    // Default disabled guard refuses nothing.
    CHECK(!admission_guard_refuse(0, true, 500.0, ServeAdmissionGuard{}, &why));

    // --min-expert-slots guards MoE sessions without blocking dense models (!has_expert_slots).
    const ServeAdmissionGuard slot_guard{64, 0.0};
    why.clear();
    CHECK(admission_guard_refuse(48, true, 0.0, slot_guard, &why));
    CHECK(!why.empty());
    CHECK(!admission_guard_refuse(64, true, 0.0, slot_guard, &why));
    CHECK(!admission_guard_refuse(128, true, 0.0, slot_guard, &why));
    CHECK(!admission_guard_refuse(0, false, 0.0, slot_guard, &why));

    // --max-itl-ms guards calibrated latency predictions and skips uncalibrated / non-finite values.
    const ServeAdmissionGuard itl_guard{0, 50.0};
    why.clear();
    CHECK(admission_guard_refuse(128, true, 65.0, itl_guard, &why));
    CHECK(!why.empty());
    CHECK(!admission_guard_refuse(128, true, 50.0, itl_guard, &why));
    CHECK(!admission_guard_refuse(128, true, 32.5, itl_guard, &why));
    CHECK(!admission_guard_refuse(128, true, 0.0, itl_guard, &why));
    CHECK(!admission_guard_refuse(128, true, std::numeric_limits<double>::quiet_NaN(), itl_guard, &why));

    // Combined guard wired to a calibrated DraftCost predictor.
    DraftCost dcost;
    dcost.set_experts(128, 8);
    for (int i = 0; i < 40; ++i) {
        const int rows = 1 + (i % 4);
        dcost.observe(rows, 20.0 + 15.0 * (double) rows);
    }
    CHECK(dcost.ready());
    const double itl_r2 = dcost.predict(2);
    const double itl_r4 = dcost.predict(4);
    CHECK(itl_r2 > 35.0 && itl_r2 < 65.0);
    CHECK(itl_r4 > 65.0 && itl_r4 < 95.0);
    const ServeAdmissionGuard both{32, 65.0};
    CHECK(!admission_guard_refuse(64, true, itl_r2, both));
    CHECK(admission_guard_refuse(64, true, itl_r4, both));
    CHECK(admission_guard_refuse(16, true, itl_r2, both));
}

void test_cli_flags() {
    auto parse = [](std::vector<std::string> args, basalt::program::CommonOptions& o, const basalt::model::ModelAdapter* ad = nullptr) {
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        std::string prog = "basalt";
        argv.push_back(prog.data());
        for (std::string& s : args) argv.push_back(s.data());
        return basalt::program::cli::parse_options((int) argv.size(), argv.data(), o, ad);
    };

    {
        basalt::program::CommonOptions o;
        CHECK(o.min_expert_slots == 0 && o.max_itl_ms == 0.0);
        const auto code = parse({"--min-expert-slots", "96", "--max-itl-ms", "42.5"}, o);
        CHECK(!code.has_value());
        CHECK(o.min_expert_slots == 96);
        CHECK(std::fabs(o.max_itl_ms - 42.5) < 1e-9);
        CHECK(o.lossy.empty());
    }
    {
        basalt::program::CommonOptions o;
        const auto code = parse({"--min-expert-slots", "-7"}, o);
        CHECK(!code.has_value());
        CHECK(o.min_expert_slots == 0);   // clamped to min = 0
    }
    {
        basalt::program::CommonOptions o;
        const auto code = parse({"--max-itl-ms", "-1.0"}, o);
        CHECK(code.has_value() && *code == 2);
    }
    {
        basalt::program::CommonOptions o;
        const auto code = parse({"--max-itl-ms", "nan"}, o);
        CHECK(code.has_value() && *code == 2);
    }
    {
        basalt::program::CommonOptions o;
        const auto code = parse({"--min-expert-slots", "12x"}, o);
        CHECK(code.has_value() && *code == 2);
    }
    {
        basalt::program::CommonOptions o;
        CHECK(!parse({"--script-filter", "off"}, o).has_value());
        CHECK(o.script_filter == basalt::program::CommonOptions::ScriptFilter::off && o.lossy.empty());
    }
    {
        basalt::program::CommonOptions o;
        CHECK(!parse({"--script-filter", "auto"}, o).has_value());
        CHECK(o.script_filter == basalt::program::CommonOptions::ScriptFilter::auto_mode);
        CHECK(o.lossy.size() == 1 && o.lossy[0].flag == "--script-filter");
    }
    {
        basalt::program::CommonOptions o;
        CHECK(!parse({"--script-filter", "ban-cjk", "--script-filter", "ban-latin"}, o).has_value());
        CHECK(o.script_filter == basalt::program::CommonOptions::ScriptFilter::ban_latin);
        CHECK(o.lossy.size() == 1 && o.lossy[0].flag == "--script-filter");
    }
    {
        basalt::program::CommonOptions o;
        CHECK(!parse({"--script-filter", "auto", "--script-filter", "off"}, o).has_value());
        CHECK(o.script_filter == basalt::program::CommonOptions::ScriptFilter::off && o.lossy.empty());
    }
    struct StubAdapter final : basalt::model::ModelAdapter {
        const char* n; explicit StubAdapter(const char* name) : n(name) {}
        const char* arch() const override { return n; } std::string validate(const basalt::GgufFile&) const override { return {}; }
        basalt::model::ModelDesc describe(const basalt::GgufFile&) const override { return {}; } basalt::model::TokenizerSpec tokenizer_spec() const override { return {}; }
        int max_slots() const override { return 1; } basalt::program::GpuModes gpu_modes() const override { return {1, 1, 1}; }
        basalt::model::TokenNames token_names() const override { return {}; } PreTokenizer pretokenizer() const override { return {}; }
        basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    };
    using basalt::program::TreeWyMode;
    for (const char* a : {"qwen35", "qwen35moe"}) {
        const StubAdapter ad(a);
        for (const auto& [arg, want] : std::vector<std::pair<std::string, TreeWyMode>>{{"auto", TreeWyMode::Auto}, {"on", TreeWyMode::On}, {"off", TreeWyMode::Off}}) {
            basalt::program::CommonOptions o; CHECK(!parse({"--tree-wy", arg}, o, &ad).has_value() && o.tree_wy == want && o.lossy.empty());
        }
        basalt::program::CommonOptions bad; CHECK(parse({"--tree-wy", "bogus"}, bad, &ad) == 2);
    }
    for (const char* r : {"qwen4exp", "gemma4", "mistral5"}) { const StubAdapter ad(r); basalt::program::CommonOptions o; CHECK(parse({"--tree-wy", "on"}, o, &ad) == 2); }
    { basalt::program::CommonOptions o; CHECK(parse({"--tree-wy", "on"}, o, nullptr) == 2); }
}

}  // namespace

int main() {
    test_ddr5_all_cpu_bus_floor();
    test_coupled_imc_helpers();
    test_serve_admission_guard();
    test_cli_flags();
    std::printf("elysium_tier_policy_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
