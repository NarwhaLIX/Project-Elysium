// tests/dense/tree_wy_policy_test.cpp - Wave G6 pure-host unit test (ZERO CUDA runtime):
// Exhaustively verifies tree_wy_force_linear (24 combos), tree_wy_alloc_specla (6 combos),
// default TreeWyMode across options/requests, and --tree-wy flag-table scoping across all 11 architectures.
#include "basalt/dense/model.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

void test_force_linear_and_alloc_specla() {
    using basalt::dense::tree_wy_alloc_specla;
    using basalt::dense::tree_wy_force_linear;
    using basalt::program::TreeWyMode;

    // Defaults remain TreeWyMode::Auto across all plumbing layers.
    CHECK(basalt::program::CommonOptions{}.tree_wy == TreeWyMode::Auto);
    CHECK(basalt::model::LoadRequest{}.tree_wy == TreeWyMode::Auto);
    CHECK(basalt::dense::Options{}.tree_wy == TreeWyMode::Auto);

    // Exhaustive 24-combination truth table for tree_wy_force_linear(mode, split, far_host, tiered).
    int force_cases = 0;
    for (const TreeWyMode mode : {TreeWyMode::Auto, TreeWyMode::On, TreeWyMode::Off}) {
        for (const bool split : {false, true}) {
            for (const bool far_host : {false, true}) {
                for (const bool tiered : {false, true}) {
                    const bool want = split || far_host || mode == TreeWyMode::Off ||
                                      (mode == TreeWyMode::Auto && tiered);
                    CHECK(tree_wy_force_linear(mode, split, far_host, tiered) == want);
                    ++force_cases;
                }
            }
        }
    }
    CHECK(force_cases == 24);

    // Explicit S3-04 & mode boundary spot-checks.
    CHECK(!tree_wy_force_linear(TreeWyMode::Auto, false, false, false));   // VRAM-fit auto: branching tree allowed
    CHECK(tree_wy_force_linear(TreeWyMode::Auto, false, false, true));     // S3-04: offloaded MoE auto forces linear
    CHECK(!tree_wy_force_linear(TreeWyMode::On, false, false, true));      // explicit on overrides tiered offload
    CHECK(tree_wy_force_linear(TreeWyMode::On, true, false, false));       // layer split always forces linear
    CHECK(tree_wy_force_linear(TreeWyMode::On, false, true, false));       // streamed far KV always forces linear
    CHECK(tree_wy_force_linear(TreeWyMode::Off, false, false, false));     // explicit off forces linear

    // Exhaustive 6-combination truth table for tree_wy_alloc_specla(mode, tiered).
    int alloc_cases = 0;
    for (const TreeWyMode mode : {TreeWyMode::Auto, TreeWyMode::On, TreeWyMode::Off}) {
        for (const bool tiered : {false, true}) {
            const bool want = mode == TreeWyMode::On || (mode == TreeWyMode::Auto && !tiered);
            CHECK(tree_wy_alloc_specla(mode, tiered) == want);
            ++alloc_cases;
        }
    }
    CHECK(alloc_cases == 6);
    CHECK(tree_wy_alloc_specla(TreeWyMode::Auto, false));
    CHECK(!tree_wy_alloc_specla(TreeWyMode::Auto, true));
    CHECK(tree_wy_alloc_specla(TreeWyMode::On, false));
    CHECK(tree_wy_alloc_specla(TreeWyMode::On, true));
    CHECK(!tree_wy_alloc_specla(TreeWyMode::Off, false));
    CHECK(!tree_wy_alloc_specla(TreeWyMode::Off, true));
}

void test_flag_table_scoping_all_11_archs() {
    using basalt::model::Flag;
    using basalt::model::FlagArgs;
    using basalt::model::FlagKind;
    using basalt::model::FlagRow;
    using basalt::model::FlagValue;
    using basalt::model::find_flag;
    using basalt::model::read_flag;

    const char* const accepted[] = {"qwen35", "qwen35moe"};
    for (const char* arch : accepted) {
        const FlagRow* row = find_flag("--tree-wy", arch);
        CHECK(row != nullptr);
        if (!row) continue;
        CHECK(row->id == Flag::tree_wy);
        CHECK(row->kind == FlagKind::Choice);
        CHECK(!row->common);

        for (const char* mode : {"auto", "on", "off"}) {
            std::string prog = "basalt", flag = "--tree-wy", val = mode;
            char* argv[] = {prog.data(), flag.data(), val.data()};
            int idx = 1;
            FlagArgs args(3, argv, idx);
            FlagValue out;
            int code = 0;
            CHECK(read_flag(*row, arch, args, out, code));
            CHECK(code == 0);
            CHECK(out.text != nullptr && std::strcmp(out.text, mode) == 0);
            CHECK(idx == 2);
        }

        for (const char* bad : {"bogus", "", "true"}) {
            std::string prog = "basalt", flag = "--tree-wy", val = bad;
            char* argv[] = {prog.data(), flag.data(), val.data()};
            int idx = 1;
            FlagArgs args(3, argv, idx);
            FlagValue out;
            int code = 0;
            CHECK(!read_flag(*row, arch, args, out, code));
            CHECK(code == 2);
        }
    }

    const char* const rejected[] = {
        "qwen4exp", "gemma4", "mistral5", "deepseek41", "ernie55",
        "glm5next", "hy4flash", "inkling2", "museglimmer", nullptr,
    };
    for (const char* arch : rejected) {
        CHECK(find_flag("--tree-wy", arch) == nullptr);
    }
}

}  // namespace

int main() {
    test_force_linear_and_alloc_specla();
    test_flag_table_scoping_all_11_archs();
    std::printf("tree_wy_policy_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
