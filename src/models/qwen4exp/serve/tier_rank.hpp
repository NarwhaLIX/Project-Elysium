#pragma once

#include "basalt/core/rls_cache_policy.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;
    std::span<const float> score = {};

    std::span<const float> rank_scores() const { return score.empty() ? usage : score; }
    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        score_.assign(input.score.begin(), input.score.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(score_, input.score) && same(res_, input.res) && same(profile_, input.profile) &&
               same(peer_, input.peer) && same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_, score_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        const auto scores = input.rank_scores();
        if (scores.size() != input.res.size()) return false;
        swaps.reserve(std::min(std::max(base, cap), scores.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(scores.size());
        vict_.reserve(scores.size());
        once_.reserve(scores.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = scores[i];
                const float raw = input.usage.size() == scores.size() ? input.usage[i] : u;
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (raw >= 1.5f && u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (raw >= once_bar && u >= once_bar && !input.on_peer(i))
                    once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        const auto scores = input.rank_scores();
        if (scores.size() != input.res.size()) return false;
        swaps.reserve(scores.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += scores[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += scores[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = scores[i];
                const float raw = input.usage.size() == scores.size() ? input.usage[i] : u;
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (raw >= 2.0f && u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

private:
    struct Entry { float usage; int32_t rank, layer, expert; };
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

inline void sync_rls_scores(const basalt::core::RlsCachePolicy& rls, std::span<const float> usage,
                            std::vector<float>& out, double fallback_layer_mass = 0.0, std::span<const float> seed = {}) {
    const auto canon = [](float v) -> float { return (std::isfinite(v) && v > 0.0f) ? v : +0.0f; };
    if (rls.empty()) {
        out.resize(usage.size());
        for (size_t i = 0; i < usage.size(); ++i) out[i] = canon(usage[i]);
        return;
    }
    const int L = rls.n_layers(), E = rls.n_expert();
    const size_t total = (size_t) L * (size_t) E;
    out.resize(total);
    const bool has_u = usage.size() == total, has_s = seed.size() == total;
    const double fb = (std::isfinite(fallback_layer_mass) && fallback_layer_mass > 0.0) ? fallback_layer_mass : 0.0;
    double s_stack[1024];
    std::vector<double> s_heap;
    double* s_buf = s_stack;
    if (E > 1024) {
        s_heap.resize((size_t) E);
        s_buf = s_heap.data();
    }
    for (int l = 0; l < L; ++l) {
        const size_t off = (size_t) l * (size_t) E;
        double s_sum = 0.0, u_sum = has_u ? 0.0 : fb;
        for (int e = 0; e < E; ++e) {
            const double raw_s = rls.score(l, e);
            const double s = (std::isfinite(raw_s) && raw_s > 0.0) ? raw_s : 0.0;
            s_buf[e] = s;
            s_sum += s;
            const float u = has_u ? canon(usage[off + (size_t) e]) : 0.0f, sd = has_s ? canon(seed[off + (size_t) e]) : 0.0f;
            if (has_u && u > sd) u_sum += (double) (u - sd);
        }
        if (s_sum > 1e-12 && u_sum > 0.0) {
            const double scale = u_sum / s_sum;
            for (int e = 0; e < E; ++e) {
                const double base = has_s ? (double) canon(seed[off + (size_t) e]) : 0.0;
                out[off + (size_t) e] = canon(static_cast<float>(base + s_buf[e] * scale));
            }
        } else if (const auto fb_s = (s_sum <= 1e-12 && has_u) ? usage : (has_s ? seed : std::span<const float>{}); !fb_s.empty())
            for (int e = 0; e < E; ++e) out[off + (size_t) e] = canon(fb_s[off + (size_t) e]);
        else std::fill_n(out.data() + off, (size_t) E, +0.0f);
    }
}

}  // namespace basalt::models::qwen4exp::serve
