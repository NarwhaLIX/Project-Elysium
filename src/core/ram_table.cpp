// src/core/ram_table.cpp - see include/basalt/core/ram_table.hpp.
#include "basalt/core/ram_table.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <thread>
#include <vector>

namespace basalt::core {
namespace {

void back_pages(uint8_t* p, uint64_t bytes) {
    constexpr uint64_t kPage = 4096, kSlice = 64ull << 20;
    const uint64_t slices = (bytes + kSlice - 1) / kSlice;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned n = (unsigned) std::min<uint64_t>({8, slices, hw > 0 ? hw : 1});
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < n; ++t)
        pool.emplace_back([=] {
            for (uint64_t s = t; s < slices; s += n) {
                const uint64_t end = std::min(bytes, (s + 1) * kSlice);
                for (uint64_t off = s * kSlice; off < end; off += kPage) p[off] = 0;
            }
        });
    for (std::thread& t : pool) t.join();
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t table_fingerprint(const std::vector<RamTable::Segment>& segs, const std::vector<uint64_t>& fsizes) {
    uint64_t h = 14695981039346656037ull;
    const uint64_t count = segs.size();
    if (count > 1) h = fnv1a_bytes(h, &count, sizeof(count));
    for (size_t i = 0; i < segs.size(); ++i) {
        std::error_code ec;
        const auto canon = std::filesystem::weakly_canonical(segs[i].path, ec);
        const std::string p = ec ? segs[i].path : canon.string();
        if (count > 1) {
            const uint64_t plen = p.size();
            h = fnv1a_bytes(h, &plen, sizeof(plen));
        }
        h = fnv1a_bytes(h, p.data(), p.size());
        h = fnv1a_bytes(h, &fsizes[i], sizeof(fsizes[i]));
        h = fnv1a_bytes(h, &segs[i].offset, sizeof(segs[i].offset));
        h = fnv1a_bytes(h, &segs[i].bytes, sizeof(segs[i].bytes));
    }
    return h;
}

void queue_segment_reads(const std::vector<RamTable::Segment>& segments, uint8_t* dst, const char* part, LoadPlan& plan) {
    uint64_t at = 0;
    for (const RamTable::Segment& seg : segments) {
        if (seg.bytes == 0) continue;
        LoadItem it;
        it.file = plan.file(seg.path);
        it.off = seg.offset;
        it.bytes = seg.bytes;
        it.host = dst + at;
        it.part = part;
        plan.add(it);
        at += seg.bytes;
    }
}

}  // namespace

bool RamTable::open(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                    std::string& err, bool defer_attach) {
    return open_shared(path, offset, bytes, part, plan, SharedRamRegion::env_group(), err, defer_attach);
}

bool RamTable::open_shared(const std::string& path, uint64_t offset, uint64_t bytes, const char* part, LoadPlan& plan,
                           const std::string& share_group, std::string& err, bool defer_attach) {
    if (bytes == 0) {
        close();
        err.clear();
        return true;
    }
    return open_segments_shared({Segment{path, offset, bytes}}, part, plan, share_group, err, defer_attach);
}

bool RamTable::open_segments(const std::vector<Segment>& segments, const char* part, LoadPlan& plan, std::string& err,
                             bool defer_attach) {
    return open_segments_shared(segments, part, plan, SharedRamRegion::env_group(), err, defer_attach);
}

bool RamTable::open_segments_shared(const std::vector<Segment>& segments, const char* part, LoadPlan& plan,
                                    const std::string& share_group, std::string& err, bool defer_attach) {
    close();
    err.clear();
    if (segments.empty()) return true;

    std::vector<uint64_t> fsizes(segments.size(), 0);
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const Segment& seg = segments[i];
        uint64_t fsize = 0;
        if (!platform::file_size(seg.path, fsize) || seg.offset > fsize || seg.bytes > fsize - seg.offset) {
            err = std::string(part) + " range exceeds " + seg.path;
            return false;
        }
        if (seg.bytes > std::numeric_limits<uint64_t>::max() - total_bytes) {
            err = std::string(part) + " total size overflows 64 bits";
            return false;
        }
        fsizes[i] = fsize;
        total_bytes += seg.bytes;
    }
    if (total_bytes == 0) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const double gib = (double) total_bytes / 1073741824.0;

    if (!share_group.empty()) {
        const std::string key = SharedRamRegion::make_key(share_group, "rt", table_fingerprint(segments, fsizes));
        if (shared_.open(key, total_bytes, part, defer_attach)) {
            data_ = shared_.data();
            bytes_ = total_bytes;
            if (shared_.is_owner()) {
                back_pages(data_, total_bytes);
                if (platform::hugepage_hint_withheld()) {
                    const auto c0 = std::chrono::steady_clock::now();
                    const platform::Collapse c = platform::collapse_hugepages(data_, total_bytes);
                    basalt::log::info("basalt", "%s %s (%.1f s)", part,
                                      c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                                      : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                          : "stays on base pages (the kernel refused)",
                                      seconds_since(c0));
                }
                std::string held_how;
                held_ = hold_ram(data_, total_bytes, held_how);
                if (held_) hold_bytes_ = total_bytes;
                else
                    basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out",
                                      part, held_how.c_str());
                attached_ = false;
                queue_segment_reads(segments, data_, part, plan);
                plan.after_reads([this](std::string&) {
                    shared_.mark_ready();
                    return true;
                });
                basalt::log::info("basalt", "%s %.2f GiB: shared RAM created (key=%s) in %.1f s (%s), read in the start's pass",
                                  part, gib, key.c_str(), seconds_since(t0), held_ ? held_how.c_str() : "not held");
                return true;
            }
            std::string held_how;
            held_ = hold_ram(data_, total_bytes, held_how);
            if (held_) hold_bytes_ = total_bytes;
            if (defer_attach) {
                pending_attach_ = true;
                pending_segments_ = segments;
                pending_part_ = part;
                return true;
            }
            attached_ = true;
            basalt::log::info("basalt", "%s %.2f GiB: attached to shared RAM (key=%s) in %.1f s (%s), skipping duplicate read",
                              part, gib, key.c_str(), seconds_since(t0), held_ ? held_how.c_str() : "shared resident");
            return true;
        }
        basalt::log::warn("basalt", "%s shared RAM unavailable; falling back to private RAM", part);
    }

    platform::RegionBacking backing = platform::RegionBacking::NormalPages;
    std::string note;
    void* p = platform::alloc_region(total_bytes, backing, note, "", 0, mapping_base_, mapping_bytes_);
    if (p == nullptr) {
        err = std::string("the ") + part + " needs " + std::to_string((total_bytes + (1ull << 20) - 1) >> 20) +
              " MiB of RAM, which the system did not give (" + note + ")";
        return false;
    }
    data_ = static_cast<uint8_t*>(p);
    bytes_ = total_bytes;
    back_pages(data_, total_bytes);
    std::string held_how = "huge pages the OS never pages out";
    if (backing == platform::RegionBacking::LargePages) {
        held_ = true;
    } else {
        const uint64_t span = mapping_bytes_ ? mapping_bytes_ : total_bytes;
        if (platform::hugepage_hint_withheld()) {
            const auto c0 = std::chrono::steady_clock::now();
            const platform::Collapse c = platform::collapse_hugepages(data_, span);
            basalt::log::info("basalt", "%s %s (%.1f s)", part,
                              c == platform::Collapse::Done       ? "collapsed into transparent huge pages"
                              : c == platform::Collapse::Deferred ? "left to khugepaged for huge pages"
                                                                  : "stays on base pages (the kernel refused)",
                              seconds_since(c0));
        }
        held_ = hold_ram(data_, span, held_how);
        if (held_) hold_bytes_ = span;
        else
            basalt::log::warn("basalt", "%s not held in RAM (%s); its pages stay resident but can be paged out", part,
                              held_how.c_str());
    }
    queue_segment_reads(segments, data_, part, plan);
    basalt::log::info("basalt", "%s %.2f GiB: its RAM taken in %.1f s (%s; %s), read in the start's pass", part, gib,
                      seconds_since(t0), note.c_str(), held_ ? held_how.c_str() : "not held");
    return true;
}

bool RamTable::await_ready(std::string& err) {
    err.clear();
    if (!pending_attach_) return true;
    pending_attach_ = false;
    if (shared_.await_ready(pending_part_.c_str())) {
        attached_ = true;
        basalt::log::info("basalt", "%s %.2f GiB: attached to shared RAM, duplicate read skipped",
                          pending_part_.c_str(), (double) bytes_ / 1073741824.0);
        pending_segments_.clear();
        pending_part_.clear();
        return true;
    }
    basalt::log::warn("basalt", "%s shared RAM attach failed; falling back to private RAM", pending_part_.c_str());
    const std::vector<Segment> segs = std::move(pending_segments_);
    const std::string part = std::move(pending_part_);
    LoadPlan retry;
    if (!open_segments_shared(segs, part.c_str(), retry, {}, err)) return false;
    Loader loader;
    if (loader.run(retry, err)) return true;
    close();
    return false;
}

void RamTable::close() {
    if (hold_bytes_ > 0) release_ram(data_, hold_bytes_);
    shared_.close();
    pending_attach_ = false;
    pending_segments_.clear();
    pending_part_.clear();
    if (mapping_base_ != nullptr) platform::free_region(mapping_base_, mapping_bytes_);
    data_ = nullptr;
    bytes_ = 0;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
    hold_bytes_ = 0;
    held_ = false;
    attached_ = false;
}

const uint8_t* RamTable::device() const { return hold_bytes_ > 0 ? held_ram_device(data_) : nullptr; }

}  // namespace basalt::core
