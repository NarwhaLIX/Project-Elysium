// src/core/expert_tier_alias.cpp - zero-remap compute-buffer aliasing and scratch loans over ExpertTier VRAM.
#include "basalt/core/expert_tier_alias.hpp"
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

const uint8_t* ExpertTier::lent_copy(int layer, int expert, uint64_t untouched) const {
    if (!untouched || untouched > lent_bytes_ || tier_failed_ || lent_ptr_ != nullptr || homes_.main > 0) return nullptr;
    const size_t idx = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
    if (idx >= lent_copies_.size()) return nullptr;
    const uint8_t* p = lent_copies_[idx];
    if (!p) return nullptr;
    // A segment boundary can cut a slot. Check both ends against the final loan after all retries.
    const uint8_t* base = cache_.device_slot(0) + (cache_.mapped_bytes() - lent_bytes_);
    return p >= base && p + blob_bytes_at(layer, expert) <= base + untouched ? p : nullptr;
}

bool ExpertTier::lend(uint64_t bytes, bool scratch, uint64_t preserve, int staged_layers) {
    const bool can_ext_alias = scratch && lent_bytes_ == 0 && !lent_ptr_ && ext_per_layer_ > 0 && ext_.valid();
    if (tier_failed_ || (!scratch && lent_bytes_) || lent_ptr_ != nullptr || (homes_.main > 0 && !scratch) ||
        (!partial_lend() && !can_ext_alias) || lent_per_layer_ > 0 || !cache_.valid())
        return false;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return false;
    free_b += lent_bytes_;
    if (free_b >= bytes + free_floor_) return true;
    return lend_bytes(bytes + free_floor_ - free_b, scratch, preserve, staged_layers);
}

bool ExpertTier::lend_bytes(uint64_t miss, bool scratch, uint64_t preserve, int staged_layers) {
    if (tier_failed_ || (!scratch && lent_bytes_) || lent_ptr_ != nullptr || (homes_.main > 0 && !scratch) ||
        lent_per_layer_ > 0 || !cache_.valid() || miss > (uint64_t) std::numeric_limits<int64_t>::max())
        return false;
    if (!miss) return true;

    // 1. Fast zero-remap ext_ alias path (works for both homes_.main > 0 and homes_.main == 0, even unsegmented).
    if (scratch && lent_bytes_ == 0 && ext_per_layer_ > 0 && ext_.valid() && (uint64_t) ext_.mapped_bytes() >= miss) {
        settle();
        const int64_t nb = base_slots();
        const int64_t had = slots();
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t xlo = nb + (int64_t) l * ext_per_layer_;
            recall(l, xlo, ext_per_layer_);
            for (int64_t s = xlo; s < xlo + ext_per_layer_; ++s) {
                const int32_t o = owner_[(size_t) s];
                if (o >= 0) res_[(size_t) l * (size_t) n_expert_ + (size_t) o] = -1;
                owner_[(size_t) s] = -1;
            }
        }
        if (!alias_) alias_ = std::make_unique<ExpertTierAliasState>();
        alias_->aliased_ext_per_layer = ext_per_layer_;
        ext_per_layer_ = 0;
        owner_.resize((size_t) nb);
        busy_.resize((size_t) nb);
        lent_ptr_ = ext_.device_slot(0);
        lent_bytes_ = (uint64_t) ext_.mapped_bytes();
        basalt::log::info(s_.area.c_str(),
                          "VRAM expert tier aliases %.2f GiB ext_ scratch (zero-remap): %lld of %lld slots stay",
                          (double) lent_bytes_ / 1073741824.0, (long long) slots(), (long long) had);
        return true;
    }

    if (!partial_lend()) return false;

    // 2. Segmented cache_ tail scratch path for permanent main-card homes (homes_.main > 0, zero VMM unmap/remap).
    if (homes_.main > 0) {
        const int64_t mapped = cache_.mapped_bytes() - (int64_t) lent_bytes_;
        const int64_t seg = cache_.segment_bytes();
        if ((int64_t) miss > mapped || seg <= 0) return false;
        const int64_t keep_b = (mapped - (int64_t) miss) / seg * seg;
        std::vector<int64_t> keep((size_t) n_layers_);
        const int64_t kept_slots = cache_.slots_within(keep_b);
        for (int l = 0; l < n_layers_; ++l) {
            int64_t k = 0;
            while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
            keep[(size_t) l] = k;
        }
        settle();
        if (!base_ready()) return false;
        if (!alias_) alias_ = std::make_unique<ExpertTierAliasState>();
        if (alias_->backed_index.size() != (size_t) n_layers_ * (size_t) n_expert_)
            alias_->backed_index.assign((size_t) n_layers_ * (size_t) n_expert_, -1);
        const int64_t had = slots();
        bool queued_d2h = false;
        for (int l = 0; l < n_layers_; ++l) {
            const int64_t lo = base_lo_[(size_t) l];
            const size_t base = (size_t) l * (size_t) n_expert_;
            for (int64_t s = lo + keep[(size_t) l]; s < lo + live_n(l); ++s) {
                const int32_t e = owner_[(size_t) s];
                if (e < 0) continue;
                if (!pinned(l, e) && (!file_.data() || homes_.file == 0)) {
                    const uint64_t sz = blob_bytes_at(l, e);
                    AliasBackedHome bh;
                    bh.layer = l;
                    bh.expert = e;
                    bh.slot = (int32_t) s;
                    bh.bytes.resize((size_t) sz);
                    if (const cudaError_t ce = cudaMemcpyAsync(bh.bytes.data(), slot_ptr((int32_t) s), (size_t) sz,
                                                               cudaMemcpyDeviceToHost, copy_stream_);
                        ce != cudaSuccess) {
                        basalt::log::error(s_.area.c_str(), "tier alias backup copy: %s", cudaGetErrorString(ce));
                        tier_failed_ = true;
                        return false;
                    }
                    alias_->backed_index[base + (size_t) e] = (int32_t) alias_->backed_homes.size();
                    alias_->backed_homes.push_back(std::move(bh));
                    queued_d2h = true;
                } else {
                    alias_->restored_homes.push_back({l, e, (int32_t) s});
                }
                res_[base + (size_t) e] = -1;
                owner_[(size_t) s] = -1;
            }
        }
        if (queued_d2h) {
            if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier alias backup sync: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                return false;
            }
        }
        shrink();
        live_ = std::move(keep);
        lent_bytes_ += (uint64_t) (mapped - keep_b);
        lent_ptr_ = nullptr;
        basalt::log::info(s_.area.c_str(),
                          "VRAM expert tier aliases %.2f GiB homes tail (zero-remap): %lld of %lld slots stay",
                          (double) lent_bytes_ / 1073741824.0, (long long) slots(), (long long) had);
        return true;
    }

    // 3. Existing copies-only (homes_.main == 0) segmented cache_ tail loan path.
    const uint64_t beside = ext_per_layer_ ? (uint64_t) ext_.bytes() : 0;
    const int64_t mapped = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    int64_t keep_b = mapped;
    if (miss > beside) {   // whole segments of the arena's tail
        const int64_t more = (int64_t) (miss - beside), seg = cache_.segment_bytes();
        if (more >= mapped || seg <= 0) return false;
        keep_b = (mapped - more) / seg * seg;
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    const int64_t kept_slots = cache_.slots_within(keep_b);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < live_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < kept_slots) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    const int64_t had = slots();
    const bool reuse = scratch && keep_b < mapped && cache_.mapped_bytes() >= cache_.full_bytes();
    const uint8_t* save_end =
        reuse ? cache_.device_slot(0) + keep_b + std::min<uint64_t>(preserve, (uint64_t) (mapped - keep_b)) : nullptr;
    keep_hottest(keep, save_end, staged_layers);
    if (tier_failed_) return false;
    shrink();
    if (reuse) {
        // The caller can write the very same pages. keep_hottest has removed the owners in the
        // tail and synchronized their copies. The shorter live prefixes exclude it from placement.
        live_ = std::move(keep);
        lent_bytes_ += (uint64_t) (mapped - keep_b);
    } else if (keep_b < mapped) {
        std::string e;
        const bool ok = cache_.shrink(keep_b, e);
        count_live();
        if (!ok) {
            basalt::log::warn(s_.area.c_str(), "VRAM expert tier could not lend its slots: %s", e.c_str());
            return false;
        }
    }
    const int64_t now = cache_.mapped_bytes() - (int64_t) lent_bytes_;
    basalt::log::info(s_.area.c_str(),
                      "VRAM expert tier lends %.2f GiB: %lld of its %lld slots stay (their most recent experts)",
                      (double) (beside + (uint64_t) (mapped - now)) / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

bool ExpertTier::reclaim_alias(std::string& err, bool restore_lent) {
    if (tier_failed_) {
        err = s_.name + ": the VRAM expert tier could not be restored safely";
        return false;
    }
    if (lent_ptr_ != nullptr) {
        const int64_t prev_ext = alias_ ? alias_->aliased_ext_per_layer : 0;
        if (alias_) alias_->aliased_ext_per_layer = 0;
        lent_ptr_ = nullptr;
        lent_bytes_ = 0;
        ext_per_layer_ = prev_ext;
        owner_.resize((size_t) slot_total(), -1);
        busy_.resize((size_t) slot_total(), 0);
        if (restore_lent && ext_per_layer_ > 0 && !restore(true)) {
            err = s_.name + ": failed to restore aliased ext_ expert slots";
            return false;
        }
        return true;
    }
    lent_bytes_ = 0;
    count_live();
    if (homes_.main > 0) {
        if (!alias_) return true;
        bool queued_h2d = false;
        for (const AliasBackedHome& bh : alias_->backed_homes) {
            const size_t idx = (size_t) bh.layer * (size_t) n_expert_ + (size_t) bh.expert;
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(bh.slot)), bh.bytes.data(),
                                                       bh.bytes.size(), cudaMemcpyHostToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier alias restore copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                err = s_.name + ": failed to restore aliased main-card home";
                return false;
            }
            res_[idx] = bh.slot;
            owner_[(size_t) bh.slot] = bh.expert;
            queued_h2d = true;
        }
        for (const AliasRestoredHome& rh : alias_->restored_homes) {
            const size_t idx = (size_t) rh.layer * (size_t) n_expert_ + (size_t) rh.expert;
            const uint64_t sz = blob_bytes_at(rh.layer, rh.expert);
            const uint8_t* src = blob_of(rh.layer, rh.expert);
            if (!src) {
                tier_failed_ = true;
                err = s_.name + ": missing host backing for aliased main-card home";
                return false;
            }
            if (const cudaError_t ce = cudaMemcpyAsync(const_cast<uint8_t*>(slot_ptr(rh.slot)), src, (size_t) sz,
                                                       cudaMemcpyHostToDevice, copy_stream_);
                ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier alias restore copy: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                err = s_.name + ": failed to restore aliased main-card home from host";
                return false;
            }
            res_[idx] = rh.slot;
            owner_[(size_t) rh.slot] = rh.expert;
            queued_h2d = true;
        }
        if (queued_h2d) {
            if (const cudaError_t ce = cudaStreamSynchronize(copy_stream_); ce != cudaSuccess) {
                basalt::log::error(s_.area.c_str(), "tier alias restore sync: %s", cudaGetErrorString(ce));
                tier_failed_ = true;
                err = s_.name + ": failed to sync aliased main-card home restore";
                return false;
            }
        }
        alias_->backed_homes.clear();
        alias_->backed_index.clear();
        alias_->restored_homes.clear();
        return true;
    }
    if (restore_lent && !restore(false)) {
        err = s_.name + ": failed to restore the VRAM expert tier";
        return false;
    }
    return true;
}

const uint8_t* ExpertTier::alias_backed_blob(int layer, int e) const {
    if (!alias_ || alias_->backed_index.empty() || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_)
        return nullptr;
    const int32_t bi = alias_->backed_index[(size_t) layer * (size_t) n_expert_ + (size_t) e];
    return bi >= 0 && (size_t) bi < alias_->backed_homes.size() ? alias_->backed_homes[(size_t) bi].bytes.data() : nullptr;
}

const uint8_t* ExpertTier::host_backing_blob(int layer, int e) const {
    if (layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) return nullptr;
    if (const uint8_t* bk = alias_backed_blob(layer, e)) return bk;
    if (pinned(layer, e)) return ram_ptr(layer, e);
    if (file_.data() != nullptr && (homes_.file > 0 || lazy_ram_preload_)) return file_.data() + blob_off_at(layer, e);
    return nullptr;
}

ComputeBufferAlias::~ComputeBufferAlias() {
    if (!tier_) return;
    std::string err;
    if (!release(err, true))
        basalt::log::warn("basalt alias", "ComputeBufferAlias auto-reclaim failed: %s", err.c_str());
}

ComputeBufferAlias::ComputeBufferAlias(ComputeBufferAlias&& o) noexcept
    : tier_(o.tier_), data_(o.data_), bytes_(o.bytes_) {
    o.tier_ = nullptr;
    o.data_ = nullptr;
    o.bytes_ = 0;
}

ComputeBufferAlias& ComputeBufferAlias::operator=(ComputeBufferAlias&& o) noexcept {
    if (this == &o) return *this;
    if (tier_) {
        std::string err;
        (void) release(err, true);
    }
    tier_ = o.tier_;
    data_ = o.data_;
    bytes_ = o.bytes_;
    o.tier_ = nullptr;
    o.data_ = nullptr;
    o.bytes_ = 0;
    return *this;
}

bool ComputeBufferAlias::acquire(ExpertTier& tier, uint64_t bytes) {
    if (tier_ != nullptr || bytes == 0) return false;
    if (!tier.lend_bytes(bytes, /*scratch=*/true)) return false;
    if (!tier.lent_data() || tier.lent_bytes() < bytes) {
        std::string err;
        (void) tier.reclaim(err, true);
        return false;
    }
    tier_ = &tier;
    data_ = tier.lent_data();
    bytes_ = tier.lent_bytes();
    return true;
}

bool ComputeBufferAlias::release(std::string& err, bool restore) {
    if (!tier_) return true;
    ExpertTier* t = tier_;
    tier_ = nullptr;
    data_ = nullptr;
    bytes_ = 0;
    return t->reclaim(err, restore);
}

}  // namespace basalt::core
