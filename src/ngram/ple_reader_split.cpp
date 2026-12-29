// src/ngram/ple_reader_split.cpp - multi-shard split-plane Direct & pure-host RAM table reading for PleReader.
#include "ple_reader_internal.hpp"

#include <limits>

namespace basalt::ngram {

using platform::now_us;

namespace {

const SplitSegment* find_segment(const std::vector<SplitSegment>& segs, uint32_t row) {
    auto it = std::upper_bound(segs.begin(), segs.end(), (uint64_t) row,
                               [](uint64_t r, const SplitSegment& s) { return r < s.row_start; });
    if (it == segs.begin()) return nullptr;
    --it;
    return ((uint64_t) row - it->row_start < it->row_count) ? &*it : nullptr;
}

}  // namespace

bool PleReader::open_split(const SplitTableSpec& spec, uint32_t max_inflight, uint64_t cache_rows, std::string& err) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (spec.code_row_bytes == 0 || spec.code_row_bytes > PAGE) { err = "PleReader: code_row_bytes must be 1..4096"; return false; }
    if (spec.scale_row_bytes > PAGE) { err = "PleReader: scale_row_bytes must be 0..4096"; return false; }
    if (spec.out_row_bytes == 0 || spec.out_row_bytes > PAGE) { err = "PleReader: out_row_bytes must be 1..4096"; return false; }
    if (spec.assemble == nullptr) { err = "PleReader: split table requires an assemble callback"; return false; }
    if (cache_rows > UINT32_MAX) { err = "PleReader: too many cache slots"; return false; }
    if (spec.segments.empty()) { err = "PleReader: split table has no segments"; return false; }

    std::vector<int> remap(spec.shard_paths.size(), -1);
    std::vector<std::string> compact_paths;
    std::vector<uint64_t> shard_sizes;
    auto bind_shard = [&](int idx, std::string& e) -> int {
        if (idx < 0 || (size_t) idx >= spec.shard_paths.size()) { e = "PleReader: split shard index out of range"; return -1; }
        if (remap[(size_t) idx] >= 0) return remap[(size_t) idx];
        uint64_t fsz = 0;
        if (!platform::file_size(spec.shard_paths[(size_t) idx], fsz)) {
            e = "PleReader: cannot size shard " + spec.shard_paths[(size_t) idx]; return -1;
        }
        const int ni = (int) compact_paths.size();
        remap[(size_t) idx] = ni;
        compact_paths.push_back(spec.shard_paths[(size_t) idx]);
        shard_sizes.push_back(fsz);
        return ni;
    };

    uint64_t total_rows = 0;
    std::vector<SplitSegment> norm_segs;
    norm_segs.reserve(spec.segments.size());
    for (const SplitSegment& seg : spec.segments) {
        if (seg.row_start != total_rows || seg.row_count == 0 || seg.row_count > UINT64_MAX - total_rows) {
            err = "PleReader: split segments must be contiguous and non-empty from row 0"; return false;
        }
        const int cs = bind_shard(seg.codes_shard, err);
        if (cs < 0) return false;
        const uint64_t c_sz = shard_sizes[(size_t) cs];
        if (seg.codes_off > c_sz || seg.row_count > (c_sz - seg.codes_off) / (uint64_t) spec.code_row_bytes) {
            err = "PleReader: split codes segment extends past end of " + compact_paths[(size_t) cs]; return false;
        }
        int ss = 0;
        if (spec.scale_row_bytes > 0) {
            ss = bind_shard(seg.scales_shard, err);
            if (ss < 0) return false;
            const uint64_t s_sz = shard_sizes[(size_t) ss];
            if (seg.scales_off > s_sz || seg.row_count > (s_sz - seg.scales_off) / (uint64_t) spec.scale_row_bytes) {
                err = "PleReader: split scales segment extends past end of " + compact_paths[(size_t) ss]; return false;
            }
        }
        norm_segs.push_back({seg.row_start, seg.row_count, cs, seg.codes_off, ss, seg.scales_off});
        total_rows += seg.row_count;
    }

    if (!impl_->file.open_shards(compact_paths, err, 0, /*mapped_elsewhere=*/true)) return false;
    impl_->split_mode = true;
    impl_->row_bytes = spec.out_row_bytes;
    impl_->code_row_bytes = spec.code_row_bytes;
    impl_->scale_row_bytes = spec.scale_row_bytes;
    impl_->assemble = spec.assemble;
    impl_->assemble_ctx = spec.assemble_ctx;
    impl_->segments = std::move(norm_segs);
    impl_->n_rows = total_rows;
    impl_->table_offset = 0;
    // Keepalive reads shard 0 only; bound strictly to shard 0's validated byte size.
    impl_->keepalive_first_page = 0;
    impl_->keepalive_end_page = shard_sizes[0] / PAGE;
    return impl_->start_direct_worker(*this, max_inflight, cache_rows, err);
}

bool PleReader::open_ram_split(const uint8_t* codes, uint32_t code_row_bytes, const uint8_t* scales,
                               uint32_t scale_row_bytes, uint64_t n_rows, uint32_t out_row_bytes,
                               RowAssembleFn assemble, std::string& err, const void* assemble_ctx) {
    close();
    if (code_row_bytes == 0 || code_row_bytes > PAGE) { err = "PleReader: code_row_bytes must be 1..4096"; return false; }
    if (scale_row_bytes > PAGE) { err = "PleReader: scale_row_bytes must be 0..4096"; return false; }
    if (out_row_bytes == 0 || out_row_bytes > PAGE) { err = "PleReader: out_row_bytes must be 1..4096"; return false; }
    if (assemble == nullptr) { err = "PleReader: split RAM mode requires an assemble callback"; return false; }
    const uint64_t per_row = (uint64_t) code_row_bytes + (uint64_t) scale_row_bytes;
    if (n_rows > UINT64_MAX / per_row || n_rows > UINT64_MAX / (uint64_t) out_row_bytes) {
        err = "PleReader: split RAM table size overflows 64 bits"; return false;
    }
    if (n_rows > 0 && (codes == nullptr || (scale_row_bytes > 0 && scales == nullptr))) {
        err = "PleReader: split RAM table buffer is null"; return false;
    }
    Impl& m = *impl_;
    m.mapped_data = codes; m.mapped_scales = scale_row_bytes > 0 ? scales : nullptr;
    m.code_row_bytes = code_row_bytes; m.scale_row_bytes = scale_row_bytes; m.row_bytes = out_row_bytes;
    m.assemble = assemble; m.assemble_ctx = assemble_ctx; m.n_rows = n_rows;
    m.ram_mode = true; m.split_mode = true; m.error.clear();
    reset_stats();
    return true;
}

bool PleReader::Impl::finish_split_uses(const Job& j, const uint8_t* buf, TicketState* ts) {
    if (!ts || !error.empty()) return error.empty();
    for (size_t ui = 0; ui < j.uses.size(); ++ui) {
        const Use& u = j.uses[ui];
        if (u.split_row < 0 || (size_t) u.split_row >= ts->split_rows.size() ||
            u.stage_off > ts->split_stage.size() || u.bytes > ts->split_stage.size() - u.stage_off) {
            if (error.empty()) error = "PleReader: invalid split staging target";
            return false;
        }
        std::memcpy(ts->split_stage.data() + u.stage_off, buf + u.in_page, u.bytes);
        SplitRow& sr = ts->split_rows[(size_t) u.split_row];
        if (sr.pending_parts > 0 && --sr.pending_parts == 0) {
            const uint8_t* cptr = ts->split_stage.data() + sr.stage_off;
            const uint8_t* sptr = scale_row_bytes > 0 ? (cptr + code_row_bytes) : nullptr;
            std::string aerr;
            if (!assemble(assemble_ctx, cptr, sptr, sr.dst, aerr)) {
                if (error.empty()) error = aerr.empty() ? "PleReader: split row assemble failed" : aerr;
                return false;
            }
            cache.insert(sr.row, sr.dst);
        }
    }
    return true;
}

PleReader::Ticket PleReader::Impl::issue_split(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    if (ram_mode) {
        const uint32_t orb = row_bytes, crb = code_row_bytes, srb = scale_row_bytes;
        std::string aerr;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * orb;
            if (rows[i] >= n_rows) { std::memset(dst, 0, orb); continue; }
            if (!aerr.empty()) continue;
            const uint8_t* cptr = mapped_data + (uint64_t) rows[i] * crb;
            const uint8_t* sptr = srb > 0 ? (mapped_scales + (uint64_t) rows[i] * srb) : nullptr;
            if (!assemble(assemble_ctx, cptr, sptr, dst, aerr) && aerr.empty())
                aerr = "PleReader: split RAM row assemble failed";
        }
        std::lock_guard<std::mutex> lk(mu);
        const uint32_t id = next_ticket++;
        if (next_ticket == 0) next_ticket = 1;
        stats.requests += n;
        TicketState& ts = tickets[id];
        ts.pending = 0; ts.error = std::move(aerr);
        return Ticket{id};
    }

    struct Miss { uint32_t row; uint8_t* dst; };
    SmallPod<Miss, 256> miss;
    std::unique_lock<std::mutex> lk(mu);
    const uint32_t id = next_ticket++;
    if (next_ticket == 0) next_ticket = 1;
    const double now = now_us();
    const bool rearm = keep_us > 0 && (last_issue_us <= 0 || now - last_issue_us > keep_window_us);
    last_issue_us = now;
    const uint32_t orb = row_bytes, crb = code_row_bytes, srb = scale_row_bytes;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * orb;
        ++stats.requests;
        if (rows[i] >= n_rows) { std::memset(dst, 0, orb); continue; }
        if (const uint8_t* hit = cache.find(rows[i])) {
            std::memcpy(dst, hit, orb); ++stats.cache_hits; continue;
        }
        miss.push_back(Miss{rows[i], dst});
    }
    if (miss.empty()) {
        tickets[id].pending = 0; lk.unlock();
        if (rearm) cv_work.notify_one();
        return Ticket{id};
    }
    tickets[id].pending = 1;
    lk.unlock();

    const uint64_t stage_stride = (uint64_t) crb + (uint64_t) srb;
    std::vector<SplitRow> split_rows(miss.size());
    std::vector<uint8_t> split_stage(miss.size() * (size_t) stage_stride, 0);
    struct Part { int file_idx; uint64_t page; Use use; };
    SmallPod<Part, 512> parts;
    parts.reserve(miss.size() * (srb > 0 ? 3u : 2u));

    auto push_plane = [&](int shard, uint64_t at, uint32_t len, uint32_t row, int32_t sr_idx, uint64_t sbase) -> uint32_t {
        const uint64_t first = at / PAGE * PAGE;
        const uint32_t in_page = (uint32_t) (at - first), head = std::min(len, PAGE - in_page);
        parts.push_back(Part{shard, first, Use{row, in_page, nullptr, head, sr_idx, sbase}});
        if (head < len) {
            parts.push_back(Part{shard, first + PAGE, Use{row, 0, nullptr, len - head, sr_idx, sbase + head}});
            return 2u;
        }
        return 1u;
    };
    for (size_t mi = 0; mi < miss.size(); ++mi) {
        const Miss& x = miss[mi];
        const SplitSegment* seg = find_segment(segments, x.row);
        const uint64_t local = (uint64_t) x.row - seg->row_start, so = (uint64_t) mi * stage_stride;
        uint32_t cnt = push_plane(seg->codes_shard, seg->codes_off + local * crb, crb, x.row, (int32_t) mi, so);
        if (srb > 0) cnt += push_plane(seg->scales_shard, seg->scales_off + local * srb, srb, x.row, (int32_t) mi, so + crb);
        split_rows[mi] = SplitRow{x.row, x.dst, cnt, so};
    }

    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) {
        return a.file_idx != b.file_idx ? a.file_idx < b.file_idx : a.page < b.page;
    });
    SmallPod<uint32_t, 513> start;
    start.reserve(parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i)
        if (i == 0 || parts[i].file_idx != parts[i - 1].file_idx || parts[i].page != parts[i - 1].page)
            start.push_back((uint32_t) i);
    const size_t pages = start.size();
    start.push_back((uint32_t) parts.size());

    SmallPod<uint32_t, 512> order;
    order.resize(pages);
    for (size_t i = 0; i < pages; ++i) order[i] = (uint32_t) i;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = pages; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        std::swap(order[i - 1], order[(size_t) ((z ^ (z >> 31)) % i)]);
    }

    constexpr size_t kBatch = 1024;
    bool first_batch = true;
    const uint64_t dedup = parts.size() - pages;
    auto enqueue_range = [&](size_t p0, size_t p1, bool last) {
        const size_t n_batch = p1 - p0;
        lk.lock();
        TicketState& ts = tickets[id];
        if (first_batch) {
            ts.pending = (uint32_t) pages; ts.split_rows = std::move(split_rows);
            ts.split_stage = std::move(split_stage); stats.dedup_rows += dedup;
        }
        first_batch = false;
        const bool failed = !error.empty();
        if (failed) ts.pending -= std::min<uint32_t>(ts.pending, (uint32_t) n_batch);
        else {
            for (size_t p = p0; p < p1; ++p) {
                const uint32_t a = start[order[p]], b = start[order[p] + 1];
                Job& j = queue.emplace_back();
                j.ticket = id; j.file_idx = parts[a].file_idx; j.offset = parts[a].page;
                j.uses.reserve(b - a);
                for (uint32_t i = a; i < b; ++i) j.uses.push_back(parts[i].use);
            }
        }
        const bool any = !failed && n_batch > 0;
        if (failed) signal_done();
        lk.unlock();
        if (any) { cv_work.notify_one(); file.wake(); }
        else if (last && pages == 0) signal_done();
    };
    if (pages == 0) enqueue_range(0, 0, true);
    else for (size_t p0 = 0; p0 < pages; p0 += kBatch) enqueue_range(p0, std::min(pages, p0 + kBatch), p0 + kBatch >= pages);
    return Ticket{id};
}

}  // namespace basalt::ngram
