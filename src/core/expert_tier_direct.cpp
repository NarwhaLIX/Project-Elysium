// src/core/expert_tier_direct.cpp - unified-memory direct file->VRAM streaming path (shared host staging ring + SM copy).
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/region_copy.hpp"
#include "basalt/core/safetensors_expert_source.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core {

namespace {
cudaError_t copy_stage_spans(const uint8_t* stage_dev, const SpanCopy* spans, int n, cudaStream_t stream) {
    if (stage_dev != nullptr) return core::copy_spans_sm(spans, n, stream);
    for (int i = 0; i < n; ++i)
        if (const cudaError_t ce = cudaMemcpyAsync(spans[i].dst, spans[i].src, spans[i].bytes, cudaMemcpyHostToDevice, stream);
            ce != cudaSuccess) return ce;
    return cudaSuccess;
}
void ensure_zero_row(float*& zero_row, int n_embd) {
    if (zero_row != nullptr || n_embd <= 0) return;
    if (cudaMalloc((void**) &zero_row, (size_t) n_embd * sizeof(float)) == cudaSuccess &&
        cudaMemset(zero_row, 0, (size_t) n_embd * sizeof(float)) == cudaSuccess) return;
    (void) cudaGetLastError();
    if (zero_row != nullptr) { cudaFree(zero_row); zero_row = nullptr; }
}
}  // namespace

bool ExpertTier::open_direct_staging(uint64_t max_blob) {
    close_direct_staging();
    const uint64_t align = platform::DirectFile::alignment();
    stage_stride_ = (max_blob + align - 1) / align * align;
    stage_bytes_ = stage_stride_ * (uint64_t) kStageSlots;
    stage_buf_ = static_cast<uint8_t*>(platform::alloc_aligned((size_t) stage_bytes_, 65536));
    if (stage_buf_ == nullptr) { stage_stride_ = stage_bytes_ = 0; return false; }
    std::memset(stage_buf_, 0, (size_t) stage_bytes_);
    stage_aligned_alloc_ = true;
    stage_dev_ = nullptr;
    for (int i = 0; i < kStageSlots; ++i) {
        if (cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            close_direct_staging();
            return false;
        }
        stage_in_flight_[i] = false;
    }
    stage_head_ = 0;
    if (reads_.is_open() && !bind_direct_staging()) { close_direct_staging(); return false; }
    return true;
}

bool ExpertTier::bind_direct_staging() {
    if (stage_buf_ == nullptr || stage_bytes_ == 0) return false;
    if (!stage_direct_registered_ && reads_.is_open()) {
        std::string reg_err;
        if (!reads_.register_staging_buffer(stage_buf_, (size_t) stage_bytes_, reg_err))
            basalt::log::warn(s_.area.c_str(), "staging buffer direct registration failed: %s", reg_err.c_str());
        else
            stage_direct_registered_ = true;
    }
    if (!stage_cuda_registered_) {
        void* dp = nullptr;
        if (cudaHostRegister(stage_buf_, (size_t) stage_bytes_, cudaHostRegisterMapped | cudaHostRegisterPortable) == cudaSuccess) {
            stage_cuda_registered_ = true;
            if (cudaHostGetDevicePointer(&dp, stage_buf_, 0) == cudaSuccess && dp != nullptr) stage_dev_ = static_cast<const uint8_t*>(dp);
            else { (void) cudaGetLastError(); stage_dev_ = nullptr; }
        } else {
            (void) cudaGetLastError();
            if (cudaHostRegister(stage_buf_, (size_t) stage_bytes_, cudaHostRegisterPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            stage_cuda_registered_ = true;
            stage_dev_ = nullptr;
        }
    }
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) ensure_zero_row(zero_row_, s_.n_embd);
    return true;
}

bool ExpertTier::ensure_direct_overflow(int need_slots) {
    if (need_slots <= 0) return true;
    if (need_slots <= direct_overflow_slots_ && direct_overflow_buf_ != nullptr) return true;
    if (stage_stride_ == 0) return false;
    if (reads_.busy()) { std::string rerr; (void) reads_.wait(rerr); }
    const size_t bytes = (size_t) need_slots * (size_t) stage_stride_;
    uint8_t* buf = static_cast<uint8_t*>(platform::alloc_aligned(bytes, 65536));
    if (buf == nullptr) return false;
    std::memset(buf, 0, bytes);
    if (direct_overflow_buf_ != nullptr) platform::free_aligned(direct_overflow_buf_);
    direct_overflow_buf_ = buf;
    direct_overflow_slots_ = need_slots;
    return true;
}

void ExpertTier::close_direct_staging() {
    if (reads_.busy()) { std::string rerr; (void) reads_.wait(rerr); }
    for (int i = 0; i < kStageSlots; ++i) {
        if (stage_ev_[i]) {
            if (stage_in_flight_[i]) cudaEventSynchronize(stage_ev_[i]);
            cudaEventDestroy(stage_ev_[i]);
            stage_ev_[i] = nullptr;
        }
        stage_in_flight_[i] = false;
    }
    if (stage_buf_) {
        if (stage_cuda_registered_) { (void) cudaHostUnregister(stage_buf_); stage_cuda_registered_ = false; }
        if (stage_direct_registered_) { reads_.unregister_staging_buffer(); stage_direct_registered_ = false; }
        if (stage_aligned_alloc_) { platform::free_aligned(stage_buf_); stage_aligned_alloc_ = false; }
        stage_buf_ = nullptr; stage_dev_ = nullptr;
    }
    if (direct_overflow_buf_) {
        platform::free_aligned(direct_overflow_buf_);
        direct_overflow_buf_ = nullptr;
        direct_overflow_slots_ = 0;
    }
    stage_stride_ = stage_bytes_ = 0; stage_head_ = 0;
    direct_pending_.clear();
}

FileReads::Blob ExpertTier::make_read_blob(int layer, int e, uint8_t* dst, FileReads::ReadState* st, bool prefill) const {
    FileReads::Blob b{};
    b.dst = dst;
    b.state = st;
    b.prefill = prefill;
    if (s_.safetensors_source != nullptr) {
        const LayerExpertsMeta* meta = s_.safetensors_source->layer_meta(layer);
        const ExpertEntry* ent = s_.safetensors_source->expert(layer, e);
        if (meta && ent) {
            b.bytes = meta->blob_bytes;
            b.n_slices = ent->n_slices;
            const bool repacked = ent->kind == ExpertLayoutKind::Repacked;
            if (repacked) {
                b.repack = &repack_expert_blob_cb;
                b.repack_ctx = &ent->repack;
                b.raw_bytes = ent->raw_bytes;
            }
            for (uint8_t si = 0; si < ent->n_slices && si < 6; ++si) {
                const SliceSpec& sl = ent->slices[si];
                const bool is_dn = repacked ? false
                                            : ((si == 0) || (ent->kind == ExpertLayoutKind::Nvfp4Split6 && si == 3));
                b.slices[si] = {sl.shard_idx, sl.file_offset, sl.bytes,
                                repacked ? nullptr : (dst + sl.dst_offset), is_dn,
                                repacked ? sl.dst_offset : 0ull};
            }
            if (!repacked && ent->kind == ExpertLayoutKind::Nvfp4Split6) {
                std::memcpy(dst + meta->tail_offset, ent->ws2, 16);
                if (meta->blob_bytes > meta->tail_offset + 16)
                    std::memset(dst + meta->tail_offset + 16, 0, (size_t) (meta->blob_bytes - meta->tail_offset - 16));
            }
        }
        return b;
    }
    b.off = blob_off_at(layer, e);
    b.bytes = blob_bytes_at(layer, e);
    if (!prefill && !has_per_expert(layer) && (size_t) layer < fmt_.size()) {
        const kernels::cpu::NativeFmt& f = fmt_[(size_t) layer];
        if (f.tail == 0 && f.down_off > 0 && f.down_off < b.bytes) b.gu_bytes = f.down_off;
    }
    return b;
}

bool ExpertTier::read_prefill_blob(int layer, int e, uint8_t* dst, std::string& err) {
    if (!reads_.is_open() || dst == nullptr || layer < 0 || layer >= n_layers_ || e < 0 || e >= n_expert_) {
        err = "expert tier: prefill file read unavailable";
        return false;
    }
    drain_direct_pending();
    if (!reads_.wait(err)) return false;
    const FileReads::Blob b = make_read_blob(layer, e, dst, nullptr, /*prefill=*/true);
    if (b.bytes == 0) { err = "expert tier: empty prefill expert blob"; return false; }
    reads_.start({b});
    return reads_.wait(err);
}

void ExpertTier::wait_stage_all() {
    for (int i = 0; i < kStageSlots; ++i) {
        if (stage_ev_[i] && stage_in_flight_[i]) {
            cudaEventSynchronize(stage_ev_[i]);
            stage_in_flight_[i] = false;
        }
    }
}

void ExpertTier::drain_direct_pending() {
    // An interrupted CPU-only batch has no pending VRAM slots, but still owns the reader and ring.
    if (direct_pending_.empty() && !(direct_vram_ssd_ && reads_.busy())) return;
    std::string rerr;
    (void) reads_.wait(rerr);
    for (const DirectPending& p : direct_pending_) {
        if (p.vram_slot >= 0 && p.vram_slot < (int32_t) owner_.size()) {
            owner_[(size_t) p.vram_slot] = -1;
            busy_[(size_t) p.vram_slot] = 0;
        }
    }
    direct_pending_.clear();
}

void ExpertTier::seed_direct_ext() {
    if (!direct_vram_ssd_ || ext_per_layer_ <= 0 || !reads_.is_open() || stage_buf_ == nullptr) return;
    drain_direct_pending();
    std::string rerr;
    if (!reads_.wait(rerr)) {
        basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed skipped: %s", rerr.c_str());
        return;
    }
    wait_stage_all();
    const auto t0 = std::chrono::steady_clock::now();
    struct Item {
        int layer;
        int expert;
        int32_t slot;
        uint64_t bytes;
    };
    const int64_t nb = base_slots();
    std::vector<Item> items;
    items.reserve((size_t) n_layers_ * (size_t) ext_per_layer_);
    for (int l = 0; l < n_layers_; ++l) {
        const size_t base = (size_t) l * (size_t) n_expert_;
        const int64_t xlo = nb + (int64_t) l * ext_per_layer_;
        std::vector<uint8_t> claimed((size_t) ext_per_layer_, 0);
        int64_t free_slots = 0;
        for (int64_t s = 0; s < ext_per_layer_; ++s) {
            if (owner_[(size_t) (xlo + s)] >= 0) claimed[(size_t) s] = 1;
            else ++free_slots;
        }
        auto place_one = [&](int e) {
            if (free_slots <= 0) return;
            if (e < 0 || e >= n_expert_ || res_[base + (size_t) e] >= 0) return;
            // Avoid queuing duplicates within the same layer when recall_ overlaps ranked().
            for (size_t k = items.size(); k > 0 && items[k - 1].layer == l; --k)
                if (items[k - 1].expert == e) return;
            const uint64_t bytes = blob_bytes_at(l, e);
            // Tightest-fit empty ext_ slot matching capacity (respects multi-class ext_cap_ on v8 packs).
            int64_t best_s = -1;
            uint64_t best_cap = ~0ull;
            for (int64_t s = 0; s < ext_per_layer_; ++s) {
                if (claimed[(size_t) s]) continue;
                const uint64_t cap = slot_cap(l, (int32_t) (xlo + s));
                if (cap >= bytes && cap < best_cap) {
                    best_cap = cap;
                    best_s = s;
                }
            }
            if (best_s < 0) return;
            claimed[(size_t) best_s] = 1;
            --free_slots;
            items.push_back({l, e, (int32_t) (xlo + best_s), bytes});
        };
        if (l < (int) recall_.size()) {
            for (int32_t e : recall_[(size_t) l]) place_one(e);
            recall_[(size_t) l].clear();
        }
        for (int r = 0; r < n_expert_ && free_slots > 0; ++r) place_one(ranked(l, r));
    }
    if (items.empty()) return;
    size_t seeded = 0;
    uint64_t total_bytes = 0;
    std::vector<FileReads::Blob> batch;
    batch.reserve((size_t) kStageSlots);
    SpanCopy spans[kStageSlots];
    for (size_t i = 0; i < items.size(); i += (size_t) kStageSlots) {
        const size_t n = std::min<size_t>((size_t) kStageSlots, items.size() - i);
        batch.clear();
        const uint8_t* src_base = stage_dev_ ? stage_dev_ : stage_buf_;
        for (size_t j = 0; j < n; ++j) {
            const Item& it = items[i + j];
            uint8_t* stage = stage_buf_ + j * stage_stride_;
            batch.push_back(make_read_blob(it.layer, it.expert, stage, nullptr, /*prefill=*/true));
            spans[j] = {const_cast<uint8_t*>(slot_ptr(it.slot)), src_base + j * stage_stride_, it.bytes};
        }
        reads_.start(batch);
        if (!reads_.wait(rerr)) {
            basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed read failed: %s", rerr.c_str());
            break;
        }
        const cudaError_t ce = copy_stage_spans(stage_dev_, spans, (int) n, copy_stream_);
        if (ce != cudaSuccess || cudaStreamSynchronize(copy_stream_) != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn(s_.area.c_str(), "VRAM direct file tier seed copy failed");
            break;
        }
        ext_zero_pending_ = false;
        for (size_t j = 0; j < n; ++j) {
            const Item& it = items[i + j];
            const size_t idx = (size_t) it.layer * (size_t) n_expert_ + (size_t) it.expert;
            res_[idx] = it.slot;
            owner_[(size_t) it.slot] = it.expert;
            stamp_[idx] = ++tick_;
            total_bytes += it.bytes;
            ++seeded;
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    basalt::log::info(s_.area.c_str(), "VRAM direct file tier seeded %zu ext experts (%.2f GiB) in %.2f s",
                      seeded, (double) total_bytes / 1073741824.0, sec);
}

int ExpertTier::fetch_direct_ssd(int layer, Lookup& lk, const Use* use, const int* start) {
    if (!reads_.is_open() || stage_buf_ == nullptr) return 0;
    drain_direct_pending();
    int order[kMaxK];
    int n_ord = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i]) continue;
        order[n_ord++] = i;
    }
    if (n_ord == 0) return 0;
    if (n_ord > 1 && (use != nullptr || start != nullptr)) {
        std::stable_sort(order, order + n_ord, [&](int a, int b) {
            const int na = use ? use[a].nt : start[a + 1] - start[a];
            const int nb = use ? use[b].nt : start[b + 1] - start[b];
            return na > nb;
        });
    }
    const int max_overflow = std::max(0, n_ord - kStageSlots);
    if (max_overflow > 0) (void) ensure_direct_overflow(max_overflow);
    blobs_.clear();
    direct_pending_.clear();
    int started = 0, stage_used = 0, overflow_used = 0;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    for (int idx = 0; idx < n_ord; ++idx) {
        const int i = order[idx];
        const int e = lk.experts[i];
        // Duplicate expert in the same lookup: reuse the VRAM promotion or CPU read already queued in this batch.
        int32_t dup_slot = -1;
        for (const DirectPending& dp : direct_pending_) {
            if (dp.expert == e) { dup_slot = dp.vram_slot; break; }
        }
        if (dup_slot >= 0) {
            lk.dev[i] = slot_ptr(dup_slot);
            lk.host[i] = nullptr;
            lk.fetched[i] = true;
            --cpu_;
            ++fetched_;
            ++started;
            continue;
        }
        int dup_prev = -1;
        for (int p = 0; p < idx; ++p) {
            const int prev = order[p];
            if ((lk.reading[prev] || lk.dropped[prev]) && lk.experts[prev] == e) { dup_prev = prev; break; }
        }
        if (dup_prev >= 0) {
            if (lk.reading[dup_prev]) {
                lk.host[i] = lk.host[dup_prev];
                lk.reading[i] = true;
                read_index_[i] = read_index_[dup_prev];
            } else {
                lk.host[i] = nullptr;
                lk.dropped[i] = true;
                --cpu_;
                ++dropped_;
            }
            continue;
        }
        if (stage_used >= kStageSlots) {
            uint8_t* dst = (direct_overflow_buf_ != nullptr && overflow_used < direct_overflow_slots_)
                               ? (direct_overflow_buf_ + (size_t) overflow_used * (size_t) stage_stride_)
                               : nullptr;
            if (dst != nullptr && (int) blobs_.size() < kMaxK) {
                ++overflow_used;
                const int bi = (int) blobs_.size();
                blobs_.push_back(make_read_blob(layer, e, dst, &read_states_[bi]));
                lk.host[i] = dst;
                lk.reading[i] = true;
                read_index_[i] = bi;
            } else {
                ensure_zero_row(zero_row_, s_.n_embd);
                basalt::log::error(s_.area.c_str(), "direct SSD overflow staging unavailable for layer %d expert %d; dropping", layer, e);
                tier_failed_ = true;
                lk.host[i] = nullptr;
                lk.dropped[i] = true;
                --cpu_;
                ++dropped_;
            }
            continue;
        }
        const int ss = stage_head_;
        stage_head_ = (stage_head_ + 1) % kStageSlots;
        ++stage_used;
        if (stage_in_flight_[ss]) {
            cudaEventSynchronize(stage_ev_[ss]);
            stage_in_flight_[ss] = false;
        }
        const uint64_t bytes = blob_bytes_at(layer, e);
        uint64_t best = ~0ull;
        const int32_t vslot = oldest_slot(layer, /*homes_too=*/true, best, bytes);
        const bool can_evict = vslot >= 0 && best != tick_;
        const int32_t old_e = can_evict ? owner_[(size_t) vslot] : -1;
        uint8_t* stage = stage_buf_ + (size_t) ss * (size_t) stage_stride_;
        blobs_.push_back(make_read_blob(layer, e, stage));
        // Apply the same admission margin, Belady Shield, and RLS >= 1.10x hysteresis as promote(); when no VRAM
        // slot is evictable (!can_evict), still serve via CPU from the staged slot so lk.host is never null.
        const double admit_ratio = 1.0 + (double) std::max(0.0f, s_.admit_hysteresis);
        const bool rls_blocked = old_e >= 0 && rls_ &&
                                 (rls_->is_protected(layer, old_e) ||
                                  (rls_active() && !rls_->allows_admit(layer, e, old_e, admit_ratio, /*pre_touch=*/true)));
        if (!can_evict || (s_.admit_uses > 0 && !lk.again[i]) ||
            (old_e >= 0 && s_.admit_margin > 0 && !looks_.empty() &&
             looks_[base + (size_t) e] < looks_[base + (size_t) old_e] + s_.admit_margin) || rls_blocked) {
            lk.host[i] = stage;
            lk.reading[i] = true;
            // CPU dispatch waits on this blob, including when a GPU read precedes it.
            read_index_[i] = (int) blobs_.size() - 1;
            blobs_.back().state = &read_states_[read_index_[i]];
            continue;
        }
        if (old_e >= 0) res_[base + (size_t) old_e] = -1;
        owner_[(size_t) vslot] = e;
        busy_[(size_t) vslot] = 1;
        stamp_[base + (size_t) e] = tick_;
        direct_pending_.push_back({layer, e, vslot, ss, bytes});
        lk.dev[i] = slot_ptr(vslot);
        lk.host[i] = nullptr;
        lk.fetched[i] = true;
        --cpu_;
        ++fetched_;
        ++started;
    }
    if (!blobs_.empty()) {
        read_ += (int64_t) blobs_.size();
        reads_.start(blobs_);
    }
    return started;
}

bool ExpertTier::await_direct_ssd(cudaStream_t main, std::string& err) {
    if (direct_pending_.empty()) return true;
    // The caller has already selected the destination slots. Stop this dispatch before it can use stale bytes.
    if (!reads_.wait(err)) {
        drain_direct_pending();
        return false;
    }
    SpanCopy spans[kStageSlots];
    const int n = (int) direct_pending_.size();
    const uint8_t* src_base = stage_dev_ ? stage_dev_ : stage_buf_;
    for (int i = 0; i < n; ++i) {
        const DirectPending& p = direct_pending_[(size_t) i];
        spans[i] = {const_cast<uint8_t*>(slot_ptr(p.vram_slot)), src_base + (size_t) p.stage_slot * stage_stride_,
                    p.bytes};
    }
    if (const cudaError_t ce = copy_stage_spans(stage_dev_, spans, n, main); ce != cudaSuccess) {
        err = std::string("direct VRAM copy failed: ") + cudaGetErrorString(ce);
        drain_direct_pending();
        return false;
    }
    for (const DirectPending& p : direct_pending_) {
        if (const cudaError_t ce = cudaEventRecord(stage_ev_[p.stage_slot], main); ce != cudaSuccess) {
            // The copy can still be reading any of the ring slots that have no fence.
            if (cudaStreamSynchronize(main) != cudaSuccess) tier_failed_ = true;
            err = std::string("recording direct VRAM copy completion: ") + cudaGetErrorString(ce);
            drain_direct_pending();
            return false;
        }
        stage_in_flight_[p.stage_slot] = true;
    }
    for (const DirectPending& p : direct_pending_) {
        res_[(size_t) p.layer * (size_t) n_expert_ + (size_t) p.expert] = p.vram_slot;
        busy_[(size_t) p.vram_slot] = 0;
        ++promoted_;
    }
    direct_pending_.clear();
    return true;
}

}  // namespace basalt::core
