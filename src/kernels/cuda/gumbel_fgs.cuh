// src/kernels/cuda/gumbel_fgs.cuh - exact position-keyed FP64 Gumbel-Max, cancellation-safe Fast Gumbel Screening (FGS),
// DICE margin stopping, CSPRNG seed generation (P0-07), and duplicate sibling tree deduplication (P1-09).
//
// Mathematical invariants (02_MOAT §1.1):
//   - om_u = ((h >> 11) + 0.5) * 2^-53 in (0, 1), keyed strictly on (request_seed, seq_pos, vocab_id) — NEVER on draft
//     length M or batch size. Guarantees 0-ULP M=1 == M=K trajectory lockstep and truncation/tree invariance (D_TV = 0).
//   - Gumbel noise computed strictly via -log(-log1p(-om_u)) (NEVER 1.0 - om_u, which rounds to 1.0 at h>>11 == 0 and
//     produces +inf; log1p(-om_u) yields exact finite 37.429947750237047... at h>>11 == 0).
//   - FGS screen tests om_u <= exp(-((B - 1e-9) - log_p)) directly, avoiding FP64 1.0 - eps == 1.0 cancellation.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_GUMBEL_HD __host__ __device__ __forceinline__
#define BASALT_GUMBEL_HD_INLINE __host__ __device__ inline
#else
#define BASALT_GUMBEL_HD inline
#define BASALT_GUMBEL_HD_INLINE inline
#endif

#if !defined(__CUDA_ARCH__)
#include <random>
#endif

namespace basalt::kernels {

/// Bit-exact host/device Philox 4x32-10 uniform matching philox.cuh (purpose 0 = kPhiloxPick).
BASALT_GUMBEL_HD float philox_uniform_hd(uint64_t seed, uint64_t counter, uint32_t purpose = 0u) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10u; ++i) {
        const uint64_t p0 = (uint64_t) 0x9E3779B9u * (uint64_t) c0;
        const uint64_t p1 = (uint64_t) 0xBB67AE85u * (uint64_t) c2;
        const uint32_t n0 = (uint32_t) (p1 >> 32) ^ c1 ^ i;
        const uint32_t n1 = (uint32_t) p1;
        const uint32_t n2 = (uint32_t) (p0 >> 32) ^ c3 ^ purpose;
        const uint32_t n3 = (uint32_t) p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

/// SplitMix64 bijective mixing function (host & device).
BASALT_GUMBEL_HD uint64_t gumbel_splitmix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/// Convert a 64-bit uniform hash to om_u = (1 - u) strictly in (0, 1) using top 53 bits + 0.5 ULP offset.
/// At (h >> 11) == 0, om_u = 2^-54 > 0.
BASALT_GUMBEL_HD double gumbel_om_u_from_hash(uint64_t h) {
    constexpr double kInv2Pow53 = 1.1102230246251565404236316680908203125e-16;   // 1.0 / 9007199254740992.0
    return ((double) (h >> 11) + 0.5) * kInv2Pow53;
}

/// Deterministic position-keyed FP64 om_u strictly from (request_seed, seq_pos, vocab_id).
BASALT_GUMBEL_HD double gumbel_om_u(uint64_t seed, uint64_t seq_pos, uint32_t vocab_id) {
    const uint64_t h = gumbel_splitmix64(seed ^ (seq_pos * 0x9E3779B97F4A7C15ULL) ^ (uint64_t) vocab_id);
    return gumbel_om_u_from_hash(h);
}

/// Cancellation-free FP64 standard Gumbel(0, 1) noise directly from om_u = (1 - u).
/// Never computes u = 1.0 - om_u; finite 37.42994775023705 even when (h >> 11) == 0.
BASALT_GUMBEL_HD double gumbel_noise_from_om_u(double om_u) {
    return -::log(-::log1p(-om_u));
}

/// Exact FP64 cancellation-safe Fast Gumbel Screening (FGS) upper bound test.
/// Since om_u <= -log1p(-om_u) on (0, 1), a candidate can exceed (ref_score - 1e-9) ONLY if
/// om_u <= exp(-((ref_score - 1e-9) - log_p)). Never evaluates 1.0 - exp(...).
BASALT_GUMBEL_HD bool gumbel_fgs_screen(double om_u, double log_p, double ref_score) {
    if (ref_score <= -1e298) return true;
    const double gap = (ref_score - 1e-9) - log_p;
    if (gap <= 0.0) return true;
    if (gap >= 709.0) return false;
    return om_u <= ::exp(-gap);
}

/// Exact FP64 Gumbel-Max / FGS pick over a distribution probs[0..n) (optionally unnormalized by `norm`) with token IDs ids[0..n).
/// Strictly independent of draft length M or batch size; ties break deterministically to the lowest vocab_id.
/// When dice_margin_out != nullptr, screens against the 2nd-highest realized score so m_r = s(v1) - s(v2) is exact.
BASALT_GUMBEL_HD_INLINE int gumbel_fgs_pick(const int* ids, const double* probs, int n, uint64_t seed,
                                               uint64_t seq_pos, float* dice_margin_out = nullptr,
                                               int* eval_count_out = nullptr, double norm = 1.0) {
    if (n <= 0) {
        if (dice_margin_out) *dice_margin_out = 0.0f;
        if (eval_count_out) *eval_count_out = 0;
        return 0;
    }
    double best_score = -1e300;
    double second_score = -1e300;
    int best_id = ids[0];
    int evals = 0;

    const auto consider = [&](int vid, double raw_p, bool force_eval) {
        const double p = norm == 1.0 ? raw_p : (raw_p / norm);
        if (!(p > 0.0)) return;
        const double log_p = ::log(p);
        const double om_u = gumbel_om_u(seed, seq_pos, (uint32_t) vid);
        const double screen_ref = dice_margin_out != nullptr ? second_score : best_score;
        if (!force_eval && !gumbel_fgs_screen(om_u, log_p, screen_ref)) return;
        const double s = log_p + gumbel_noise_from_om_u(om_u);
        ++evals;
        if (s > best_score || (s == best_score && vid < best_id)) {
            if (best_score > -1e299) second_score = best_score;
            best_score = s;
            best_id = vid;
        } else if (s > second_score) {
            second_score = s;
        }
    };

    // Seed running bound B from the first up to 16 candidates (highest probabilities in sorted lists).
    const int warm = n < 16 ? n : 16;
    for (int i = 0; i < warm; ++i) consider(ids[i], probs[i], true);
    for (int i = warm; i < n; ++i) consider(ids[i], probs[i], false);

    if (dice_margin_out != nullptr) {
        *dice_margin_out = second_score > -1e298 ? (float) (best_score - second_score) : 1e6f;
    }
    if (eval_count_out != nullptr) *eval_count_out = evals;
    return best_id;
}

/// P1-09: Check whether a draft tree contains duplicate sibling token IDs under the same parent.
/// Duplicate siblings under one parent violate D_TV = 0 in speculative tree verification.
BASALT_GUMBEL_HD_INLINE bool gumbel_tree_has_dup_sibling(const int32_t* parent, const int32_t* tokens, int n_nodes) {
    for (int i = 1; i < n_nodes; ++i) {
        for (int j = i + 1; j < n_nodes; ++j) {
            if (parent[i] == parent[j] && tokens[i] == tokens[j]) return true;
        }
    }
    return false;
}

/// P1-09: Filter out any duplicate sibling token ID (keeping the first occurrence) and return a valid bitmask
/// of kept nodes (node 0 is always kept; descendants of a rejected duplicate sibling are also dropped).
BASALT_GUMBEL_HD_INLINE uint32_t gumbel_tree_dedup_mask(const int32_t* parent, const int32_t* tokens, int n_nodes) {
    if (n_nodes <= 0) return 0u;
    const int cap = n_nodes < 32 ? n_nodes : 32;
    uint32_t keep = 1u;
    for (int i = 1; i < cap; ++i) {
        const int p = parent[i];
        if (p < 0 || p >= i || ((keep >> p) & 1u) == 0u) continue;
        bool dup = false;
        for (int j = 1; j < i; ++j) {
            if (((keep >> j) & 1u) != 0u && parent[j] == p && tokens[j] == tokens[i]) {
                dup = true;
                break;
            }
        }
        if (!dup) keep |= (1u << i);
    }
    return keep;
}

/// Full-vocab / filtered host or device Gumbel-Max pick over raw logits with temperature, top_k, top_p, min_p,
/// and optional allow_mask. Used for exact verification parity and standalone Gumbel-FGS sampling.
BASALT_GUMBEL_HD_INLINE int gumbel_fgs_from_sorted(const int* ids, const float* logits, int n, float temperature,
                                                      int top_k, float top_p, float min_p, int min_keep,
                                                      uint64_t seed, uint64_t seq_pos, double* scratch_probs,
                                                      float* dice_margin_out = nullptr) {
    if (n <= 0) return 0;
    int keep = (top_k > 0 && top_k < n) ? top_k : n;
    if (keep < 1) keep = 1;
    if (temperature <= 0.0f) {
        if (dice_margin_out) *dice_margin_out = 1e6f;
        return ids[0];
    }
    if (top_p < 1.0f && keep > 1) {
        const double mx = (double) logits[0];
        double sum = 0.0;
        for (int i = 0; i < keep; ++i) {
            scratch_probs[i] = ::exp((double) logits[i] - mx);
            sum += scratch_probs[i];
        }
        double cum = 0.0;
        int cut = keep;
        for (int i = 0; i < keep; ++i) {
            cum += scratch_probs[i] / sum;
            if (cum >= (double) top_p) {
                cut = i + 1;
                break;
            }
        }
        if (cut < min_keep) cut = min_keep < keep ? min_keep : keep;
        keep = cut;
    }
    if (min_p > 0.0f && keep > 1) {
        const float thresh = logits[0] + ::logf(min_p);
        for (int i = 0; i < keep; ++i) {
            if (logits[i] < thresh) {
                keep = i;
                break;
            }
        }
    }
    if (keep <= 0) keep = 1;
    const float inv_t = 1.0f / temperature;
    const double smx = (double) (logits[0] * inv_t);
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        scratch_probs[i] = ::exp((double) (logits[i] * inv_t) - smx);
        sum += scratch_probs[i];
    }
    for (int i = 0; i < keep; ++i) scratch_probs[i] /= sum;
    return gumbel_fgs_pick(ids, scratch_probs, keep, seed, seq_pos, dice_margin_out);
}

/// P0-07: Generate a non-zero 64-bit CSPRNG seed when the caller omits a seed (NEVER hardcode seed = 0).
inline uint64_t gumbel_csprng_seed() {
#if !defined(__CUDA_ARCH__)
    std::random_device rd;
    const uint64_t hi = (uint64_t) rd();
    const uint64_t lo = (uint64_t) rd();
    uint64_t s = gumbel_splitmix64((hi << 32) ^ lo ^ 0x243F6A8885A308D3ULL);
    if (s == 0ULL) s = 0x9E3779B97F4A7C15ULL;
    return s;
#else
    return 0x9E3779B97F4A7C15ULL;
#endif
}

}  // namespace basalt::kernels
