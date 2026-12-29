// tests/program/e1_seed_and_direct_hf_test.cpp - Wave E1 pure-host CPU unit tests:
// CLI/serve/bench --seed + --greedy parity and qwen35/qwen35moe gpu_modes() + --suffix-draft.
#include "arguments.hpp"
#include "bench_options.hpp"
#include "request.hpp"
#include "basalt/program/gpu_select.hpp"
#include "basalt/program/options.hpp"
#ifdef BASALT_HAS_QWEN35
#include "models/qwen35/adapter.hpp"
#endif

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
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

std::vector<char*> make_argv(std::vector<std::string>& storage) {
    std::vector<char*> out;
    out.reserve(storage.size());
    for (std::string& s : storage) out.push_back(s.data());
    return out;
}

std::optional<int> parse_cli(std::initializer_list<const char*> args, basalt::program::CommonOptions& o,
                             const basalt::model::ModelAdapter* adapter = nullptr) {
    std::vector<std::string> st;
    st.emplace_back("basalt");
    for (const char* a : args) st.emplace_back(a);
    std::vector<char*> av = make_argv(st);
    return basalt::program::cli::parse_options((int) av.size(), av.data(), o, adapter);
}

bool parse_bench(std::initializer_list<const char*> args, bench_detail::Options& o, std::string& err) {
    std::vector<std::string> st;
    st.emplace_back("basalt-bench");
    for (const char* a : args) st.emplace_back(a);
    std::vector<char*> av = make_argv(st);
    err.clear();
    return bench_detail::parse_args((int) av.size(), av.data(), o, err);
}

void test_cli_seed_and_greedy() {
    using basalt::program::CommonOptions;
    {
        CommonOptions o;
        CHECK(!parse_cli({"--seed", "0"}, o).has_value());
        CHECK(o.seed_given && o.seed == 0ull && !o.greedy && !o.greedy_given);
    }
    {
        CommonOptions o;
        CHECK(!parse_cli({"--seed", "42"}, o).has_value());
        CHECK(o.seed_given && o.seed == 42ull && !o.greedy && !o.greedy_given);
    }
    {
        CommonOptions o;
        CHECK(!parse_cli({"--seed", "18446744073709551615"}, o).has_value());
        CHECK(o.seed_given && o.seed == std::numeric_limits<uint64_t>::max() && !o.greedy);
    }
    // Reject invalid values.
    for (const char* bad : {"-1", "abc", "18446744073709551616", "1.5", ""}) {
        CommonOptions o;
        const auto rc = parse_cli({"--seed", bad}, o);
        CHECK(rc.has_value() && *rc == 2);
    }
    // Order-invariant --greedy + --seed preservation.
    {
        CommonOptions o1, o2;
        CHECK(!parse_cli({"--seed", "42", "--greedy"}, o1).has_value());
        CHECK(!parse_cli({"--greedy", "--seed", "42"}, o2).has_value());
        CHECK(o1.greedy && o1.greedy_given && o1.seed_given && o1.seed == 42ull);
        CHECK(o2.greedy && o2.greedy_given && o2.seed_given && o2.seed == 42ull);
    }
    std::printf("ok   test_cli_seed_and_greedy\n");
}

void test_bench_seed() {
    std::string err;
    {
        bench_detail::Options o;
        CHECK(parse_bench({"--model", "x.basalt", "--seed", "0"}, o, err));
        CHECK(o.seed_set && o.seed == 0ull);
    }
    {
        bench_detail::Options o;
        CHECK(parse_bench({"--model", "x.basalt", "--seed", "18446744073709551615"}, o, err));
        CHECK(o.seed_set && o.seed == std::numeric_limits<unsigned long long>::max());
    }
    {
        bench_detail::Options o;
        CHECK(parse_bench({"--model", "x.basalt"}, o, err));
        CHECK(!o.seed_set && o.seed == 0ull);
    }
    for (const char* bad : {"-1", "abc", "18446744073709551616"}) {
        bench_detail::Options o;
        CHECK(!parse_bench({"--model", "x.basalt", "--seed", bad}, o, err));
    }
    // --community must refuse --seed 0 too.
    {
        bench_detail::Options o;
        CHECK(!parse_bench({"--community", "--model", "x.basalt", "--submitter", "tester", "--seed", "0"}, o, err));
        CHECK(err.find("--seed") != std::string::npos);
    }
    std::printf("ok   test_bench_seed\n");
}

void test_serve_request_seed() {
    using basalt::program::CommonOptions;
    using basalt::program::serve::parse_request_seed;
    using basalt::program::serve::resolve_request_seed;

    unsigned long long v = 99;
    CHECK(parse_request_seed("0", v) && v == 0ull);
    CHECK(parse_request_seed("1", v) && v == 1ull);
    CHECK(parse_request_seed("-5", v) && v == static_cast<unsigned long long>(static_cast<uint64_t>(int64_t{-5})));
    CHECK(parse_request_seed("-9223372036854775808", v) && v == (1ull << 63));
    CHECK(parse_request_seed("9223372036854775808", v) && v == (1ull << 63));
    CHECK(parse_request_seed("18446744073709551615", v) && v == std::numeric_limits<unsigned long long>::max());
    for (const char* bad : {"", "abc", "1.5", "18446744073709551616", "-9223372036854775809", "+1", " 1", "-"}) {
        unsigned long long tmp = 123;
        CHECK(!parse_request_seed(bad, tmp));
    }

    // Request omitting seed inherits server --seed (including server --seed 0).
    {
        CommonOptions o;
        o.seed = 0; o.seed_given = true; o.greedy = false; o.greedy_given = false;
        basalt::kernels::SamplerParams sp{};
        resolve_request_seed(o, 0.7f, false, 0ull, sp, 0xCAFEull);
        CHECK(!sp.greedy && sp.seed == 0ull && !sp.draw_drafts && sp.use_gumbel_fgs);
    }
    // Request explicit seed overrides server --seed.
    {
        CommonOptions o;
        o.seed = 100; o.seed_given = true;
        basalt::kernels::SamplerParams sp{};
        resolve_request_seed(o, 0.7f, true, 7ull, sp, 0xCAFEull);
        CHECK(!sp.greedy && sp.seed == 7ull && !sp.draw_drafts && sp.use_gumbel_fgs);
    }
    // Neither given -> fallback CSPRNG, draw_drafts=true, use_gumbel_fgs=false.
    {
        CommonOptions o;
        basalt::kernels::SamplerParams sp{};
        resolve_request_seed(o, 0.7f, false, 0ull, sp, 0xBEEFull);
        CHECK(!sp.greedy && sp.seed == 0xBEEFull && sp.draw_drafts && !sp.use_gumbel_fgs);
    }
    // Server --greedy forces sp.greedy=true, temperature=0, think_temperature=-1, and use_gumbel_fgs=false.
    {
        CommonOptions o;
        o.greedy = true; o.greedy_given = true; o.seed = 42; o.seed_given = true;
        basalt::kernels::SamplerParams sp{};
        sp.temperature = 0.7f; sp.think_temperature = 0.6f;
        resolve_request_seed(o, 0.7f, false, 0ull, sp, 0xCAFEull);
        CHECK(sp.greedy && sp.temperature == 0.0f && sp.think_temperature == -1.0f &&
              sp.seed == 42ull && !sp.draw_drafts && !sp.use_gumbel_fgs);
    }
    {
        CommonOptions o;
        o.seed = 42; o.seed_given = true;
        basalt::kernels::SamplerParams sp{};
        resolve_request_seed(o, 0.0f, false, 0ull, sp, 0xCAFEull);
        CHECK(sp.greedy && sp.seed == 42ull && !sp.draw_drafts && !sp.use_gumbel_fgs);
    }
    std::printf("ok   test_serve_request_seed\n");
}

#ifdef BASALT_HAS_QWEN35
void test_qwen35_adapters() {
    using namespace basalt::program;
    const auto dense_a = basalt::models::qwen35::make_adapter();
    const auto moe_a = basalt::models::qwen35::make_moe_adapter();
    CHECK(std::string(dense_a->arch()) == "qwen35");
    CHECK(std::string(moe_a->arch()) == "qwen35moe");

    const GpuModes dm = dense_a->gpu_modes();
    const GpuModes mm = moe_a->gpu_modes();
    CHECK(dm.peer == 2 && dm.split == 8 && dm.tensor == 0);
    CHECK(mm.peer == 0 && mm.split == 0 && mm.tensor == 0);

    std::vector<GpuCard> cards(2);
    cards[0].token = "0"; cards[0].smi = 0; cards[0].name = "GPU0"; cards[0].cc_major = 12; cards[0].vram = 24ull << 30;
    cards[1].token = "1"; cards[1].smi = 1; cards[1].name = "GPU1"; cards[1].cc_major = 12; cards[1].vram = 24ull << 30;
    for (GpuMode mode : {GpuMode::Peer, GpuMode::Split, GpuMode::Tensor}) {
        GpuChoice c;
        c.mode = mode;
        c.cards = {0, 1};
        const std::string why = check_gpu_modes(c, "qwen35moe", mm, cards);
        CHECK(!why.empty() && why.find("one card") != std::string::npos);
    }

    // Drafter-less path (empty model): --suffix-draft 3 keeps spec at default_spec(); suffix_draft=0 disables spec.
    {
        CommonOptions o_m_on, o_m_off, o_d_on, o_d_off;
        o_m_on.suffix_draft = 3;
        o_m_off.suffix_draft = 0;
        o_d_on.suffix_draft = 3;
        o_d_off.suffix_draft = 0;
        CHECK(moe_a->planned_spec(o_m_on) == 8);
        CHECK(moe_a->planned_spec(o_m_off) == 0);
        CHECK(dense_a->planned_spec(o_d_on) == 16);
        CHECK(dense_a->planned_spec(o_d_off) == 0);
        CHECK(!moe_a->finish_flags(o_m_on).has_value() && o_m_on.spec == 8);
        CHECK(!moe_a->finish_flags(o_m_off).has_value() && o_m_off.spec == 0);
        CHECK(!dense_a->finish_flags(o_d_on).has_value() && o_d_on.spec == 16);
        CHECK(!dense_a->finish_flags(o_d_off).has_value() && o_d_off.spec == 0);
    }
    // Explicit --spec 6 with --suffix-draft 3 stays active without drafter; without suffix-draft it warns and zeroes.
    {
        CommonOptions o_keep, o_drop;
        o_keep.spec = 6; o_keep.spec_given = true; o_keep.suffix_draft = 3;
        o_drop.spec = 6; o_drop.spec_given = true; o_drop.suffix_draft = 0;
        CHECK(!moe_a->finish_flags(o_keep).has_value() && o_keep.spec == 6);
        CHECK(!moe_a->finish_flags(o_drop).has_value() && o_drop.spec == 0);
    }
    std::printf("ok   test_qwen35_adapters\n");
}
#endif

}  // namespace

int main() {
    test_cli_seed_and_greedy();
    test_bench_seed();
    test_serve_request_seed();
#ifdef BASALT_HAS_QWEN35
    test_qwen35_adapters();
#endif
    if (g_fail) {
        std::fprintf(stderr, "e1_seed_and_direct_hf_test: FAILED (%d)\n", g_fail);
        return 1;
    }
    std::printf("e1_seed_and_direct_hf_test: ok\n");
    return 0;
}
