// src/ngram/ple_reader.cpp - see include/basalt/ngram/ple_reader.hpp.
#include "ple_reader_internal.hpp"

#include "basalt/core/spin_wait.hpp"
#include "basalt/platform/memory.hpp"

#include <chrono>
#include <exception>

namespace basalt::ngram {

using platform::Completion;
using platform::DirectFile;
using platform::now_us;

double ReaderStats::percentile(double q) const {
    if (read_us.empty()) return 0.0;
    std::vector<float> v(read_us);
    const size_t k = std::min(v.size() - 1, (size_t) (q * (double) (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t) k, v.end());
    return v[k];
}

void PleReader::Impl::cancel_queued() {
    for (const Job& job : queue) {
        auto it = tickets.find(job.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
    }
    queue.clear();
}

void PleReader::Impl::record_latency(double us) {
    stats.read_us_sum += us;
    if (stats.read_us.size() < LATENCY_RING) stats.read_us.push_back((float) us);
    else stats.read_us[ring_pos++ % LATENCY_RING] = (float) us;
}

void PleReader::Impl::submit_queued(std::unique_lock<std::mutex>& lk) {
    sending.clear();
    while (!queue.empty() && !free_slots.empty()) {
        const uint32_t s = free_slots.back();
        free_slots.pop_back();
        inflight[s] = std::move(queue.front());
        queue.pop_front();
        sending.push_back(Sent{s, false, 0.0});
    }
    if (sending.empty()) return;
    lk.unlock();
    std::string serr;
    bool row_failed = false;
    batch_reqs.clear();
    batch_idx.clear();
    for (size_t i = 0; i < sending.size(); ++i) {
        const Job& j = inflight[sending[i].slot];
        if (!j.keepalive) {
            batch_reqs.push_back(platform::ReadRequest{j.offset, slot_buf(sending[i].slot), PAGE, sending[i].slot, j.file_idx});
            batch_idx.push_back(i);
        }
    }
    if (!batch_reqs.empty()) {
        const double t0 = now_us();
        const size_t ok_n = file.submit_batch(batch_reqs.data(), batch_reqs.size(), serr);
        const double dt = now_us() - t0;
        for (size_t i = 0; i < ok_n; ++i) {
            Sent& x = sending[batch_idx[i]];
            inflight[x.slot].issued_us = t0;
            x.ok = true;
            x.submit_us = (i == 0) ? dt : 0.0;
        }
        if (ok_n < batch_reqs.size()) row_failed = true;
    }
    if (!row_failed) {
        for (Sent& x : sending) {
            Job& j = inflight[x.slot];
            if (!j.keepalive) continue;
            j.issued_us = now_us();
            std::string kerr;
            x.ok = file.submit(j.offset, slot_buf(x.slot), PAGE, x.slot, kerr);
            x.submit_us = now_us() - j.issued_us;
        }
    }
    lk.lock();
    for (const Sent& x : sending) {
        Job& j = inflight[x.slot];
        if (x.ok) {
            last_read_us = std::max(last_read_us, j.issued_us);
            if (!j.keepalive) {
                stats.submit_us += x.submit_us;
                ++stats.reads;
            }
            continue;
        }
        if (j.keepalive) {
            keep_us = 0;
            j.keepalive = false;
        } else {
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        }
        free_slots.push_back(x.slot);
    }
    sending.clear();
    if (row_failed) {
        if (error.empty()) error = serr.empty() ? "PleReader: submit failed" : serr;
        cancel_queued();
        signal_done();
    }
}

double PleReader::Impl::keepalive_due(double now) const {
    if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;
    return last_read_us + keep_us;
}

void PleReader::Impl::queue_keepalive() {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    const uint64_t first = keepalive_first_page, end = keepalive_end_page;
    Job j;
    j.offset = (first + (end > first ? rng % (end - first) : 0)) * PAGE;
    j.file_idx = 0;
    j.keepalive = true;
    queue.push_back(std::move(j));
}

bool PleReader::Impl::finish(const Completion& c) {
    const uint32_t s = (uint32_t) c.tag;
    if (s >= inflight.size()) {
        error = "PleReader: invalid table-read completion";
        cancel_queued();
        return false;
    }
    Job& j = inflight[s];
    if (j.keepalive) {
        if (c.ok) {
            ++stats.keepalive_reads;
            stats.keepalive_us_max = std::max(stats.keepalive_us_max, now_us() - j.issued_us);
        } else {
            keep_us = 0;
        }
        j.keepalive = false;
        free_slots.push_back(s);
        return true;
    }
    if (!c.ok) {
        error = "PleReader: a table read failed at offset " + std::to_string(j.offset) + " (" +
                platform::os_error_text(c.os_error) + ")";
        cancel_queued();
        j.uses.clear();
        auto it = tickets.find(j.ticket);
        if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
        free_slots.push_back(s);
        return false;
    }
    record_latency(now_us() - j.issued_us);
    stats.bytes += c.bytes;
    const uint8_t* buf = slot_buf(s);
    for (size_t ui = 0; ui < j.uses.size(); ++ui) {
        const Use& u = j.uses[ui];
        if (u.in_page + u.bytes > c.bytes) {
            error = "PleReader: short read inside the table";
            cancel_queued();
            j.uses.clear();
            auto it = tickets.find(j.ticket);
            if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
            free_slots.push_back(s);
            return false;
        }
    }
    auto it = tickets.find(j.ticket);
    bool ok = true;
    if (split_mode) {
        ok = finish_split_uses(j, buf, it != tickets.end() ? &it->second : nullptr);
        if (!ok) cancel_queued();
    } else {
        for (size_t ui = 0; ui < j.uses.size(); ++ui) {
            const Use& u = j.uses[ui];
            std::memcpy(u.dst, buf + u.in_page, u.bytes);
            if (u.bytes == row_bytes) cache.insert(u.row, buf + u.in_page);
        }
    }
    if (it != tickets.end() && it->second.pending > 0) --it->second.pending;
    j.uses.clear();
    free_slots.push_back(s);
    return ok;
}

bool PleReader::Impl::process(const Completion* got, int n) {
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        if (got[i].tag == DirectFile::WAKE_TAG) continue;
        if (got[i].tag >= inflight.size()) {
            error = "PleReader: invalid table-read completion";
            cancel_queued();
            ok = false;
            continue;
        }
        if (delay_us > 0 && now_us() - inflight[(uint32_t) got[i].tag].issued_us < delay_us) {
            delayed.push_back(got[i]);
            ++stats.late_injected;
            continue;
        }
        if (!finish(got[i])) ok = false;
    }
    return ok;
}

bool PleReader::Impl::release_delayed() {
    const double now = now_us();
    for (size_t i = 0; i < delayed.size();) {
        if (now - inflight[(uint32_t) delayed[i].tag].issued_us >= delay_us) {
            const Completion c = delayed[i];
            delayed.erase(delayed.begin() + (ptrdiff_t) i);
            if (!finish(c)) return false;
        } else {
            ++i;
        }
    }
    return true;
}

void PleReader::Impl::worker_loop() {
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
        while (!(stop || !queue.empty() || busy())) {
            const double now = now_us();
            const double due = keepalive_due(now);
            if (due < 0) cv_work.wait(lk);
            else if (now >= due) queue_keepalive();
            else cv_work.wait_for(lk, std::chrono::microseconds(std::max<int64_t>(1000, (int64_t) (due - now))));
        }
        if (stop && !busy()) break;
        if (error.empty()) submit_queued(lk);
        if (!delayed.empty()) {
            if (!release_delayed() && error.empty()) error = "PleReader: read failed";
            signal_done();
        }
        if (!error.empty()) {
            signal_done();
            if (!busy()) { cv_work.wait(lk, [&] { return stop; }); break; }
        }
        if (!busy()) { signal_done(); continue; }
        int timeout = -1;
        double nap_us = 0.0;
        if (!delayed.empty()) {
            const double now = now_us();
            double earliest = delay_us;
            for (const Completion& c : delayed) {
                const double rem = delay_us - (now - inflight[(uint32_t) c.tag].issued_us);
                if (rem < earliest) earliest = rem;
            }
            if (earliest <= 0.0) timeout = 0;
            else if (earliest >= 1000.0) timeout = (int) std::min<double>(earliest / 1000.0, 1000.0);
            else { timeout = 0; nap_us = earliest; }
        }
        lk.unlock();
        Completion got[256];
        const int n = file.wait(got, 256, timeout);
        if (n == 0 && nap_us > 0.0)
            std::this_thread::sleep_for(std::chrono::microseconds(std::max<int64_t>(50, (int64_t) nap_us)));
        lk.lock();
        if (n < 0 || (timeout < 0 && n == 0)) {
            if (error.empty()) error = "PleReader: I/O wait ended with reads in flight";
            cancel_queued();
            for (uint32_t s = 0; s < max_inflight; ++s) {
                Job& j = inflight[s];
                if (!j.uses.empty()) {
                    auto it = tickets.find(j.ticket);
                    if (it != tickets.end()) it->second.pending = 0;
                    j.uses.clear();
                }
                j.keepalive = false;
            }
            delayed.clear();
            free_slots.clear();
            for (uint32_t s = max_inflight; s-- > 0;) free_slots.push_back(s);
            signal_done();
            continue;
        }
        if (!process(got, n) && error.empty()) error = "PleReader: read failed";
        signal_done();
    }
}

bool PleReader::Impl::start_direct_worker(PleReader& self, uint32_t inflight_cap, uint64_t cache_rows, std::string& err) {
    Impl& m = *this;
    m.max_inflight = inflight_cap;
    m.slab = (uint8_t*) DirectFile::alloc_aligned((size_t) inflight_cap * PAGE);
    if (m.slab == nullptr) { err = "PleReader: cannot allocate read buffers"; self.close(); return false; }
    m.inflight.assign(inflight_cap, Job{});
    m.free_slots.clear();
    for (uint32_t s = inflight_cap; s-- > 0;) m.free_slots.push_back(s);
    try {
        m.cache.init(cache_rows, m.row_bytes);
    } catch (const std::bad_alloc&) {
        err = "PleReader: cannot allocate row cache index";
        self.close();
        return false;
    }
    m.error.clear();
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
    m.rng = 0x9E3779B97F4A7C15ull ^ (uint64_t) now_us();
    if (m.rng == 0) m.rng = 1;
    self.reset_stats();
    m.stop = false;
    try {
        m.worker = std::thread([&m] { m.worker_loop(); });
    } catch (const std::exception& e) {
        err = std::string("PleReader: cannot create I/O worker: ") + e.what();
        self.close();
        return false;
    } catch (...) {
        err = "PleReader: cannot create I/O worker";
        self.close();
        return false;
    }
    return true;
}

PleReader::PleReader() : impl_(new Impl) {}
PleReader::~PleReader() {
    close();
    delete impl_;
}

bool PleReader::open(const std::string& path, uint64_t table_offset, uint64_t n_rows, uint32_t max_inflight,
                     uint64_t cache_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (max_inflight == 0 || max_inflight > 1024) { err = "PleReader: max_inflight must be 1..1024"; return false; }
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (cache_rows > UINT32_MAX) { err = "PleReader: too many cache slots"; return false; }
    if (!impl_->file.open(path, err, 0, /*mapped_elsewhere=*/true)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }
    impl_->table_offset = table_offset;
    impl_->n_rows = n_rows;
    impl_->keepalive_first_page = table_offset / PAGE;
    impl_->keepalive_end_page = (table_offset + n_rows * (uint64_t) row_bytes) / PAGE;
    return impl_->start_direct_worker(*this, max_inflight, cache_rows, err);
}

bool PleReader::open_ram(const uint8_t* rows, uint64_t n_rows, std::string& err, uint32_t row_bytes) {
    close();
    if (row_bytes == 0 || row_bytes > PAGE) { err = "PleReader: row_bytes must be 1..4096"; return false; }
    if (n_rows > UINT64_MAX / (uint64_t) row_bytes) { err = "PleReader: the table's size does not fit 64 bits"; return false; }
    if (rows == nullptr && n_rows > 0) { err = "PleReader: no table in memory"; return false; }
    Impl& m = *impl_;
    m.mapped_data = rows;
    m.n_rows = n_rows;
    m.row_bytes = row_bytes;
    m.ram_mode = true;
    m.error.clear();
    reset_stats();
    return true;
}

void PleReader::close() {
    Impl& m = *impl_;
    if (m.worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(m.mu);
            m.stop = true;
            m.queue.clear();
        }
        m.cv_work.notify_all();
        m.file.wake();
        m.worker.join();
    }
    if (m.file.is_open()) {
        while (m.free_slots.size() < m.max_inflight) {
            Completion c[64];
            const int n = m.file.wait(c, 64, -1);
            if (n == 0) break;
            for (int i = 0; i < n; ++i)
                if (c[i].tag != DirectFile::WAKE_TAG) m.free_slots.push_back((uint32_t) c[i].tag);
        }
    }
    m.file.close();
    m.mapped_data = nullptr;
    m.mapped_scales = nullptr;
    m.ram_mode = false;
    m.split_mode = false;
    m.code_row_bytes = 0;
    m.scale_row_bytes = 0;
    m.assemble = nullptr;
    m.assemble_ctx = nullptr;
    m.segments.clear();
    m.table_offset = m.keepalive_first_page = m.keepalive_end_page = 0;
    m.n_rows = 0;
    DirectFile::free_aligned(m.slab);
    m.slab = nullptr;
    m.queue.clear();
    m.tickets.clear();
    m.delayed.clear();
    m.inflight.clear();
    m.free_slots.clear();
    m.max_inflight = 0;
    m.cache.init(0);
    m.stop = false;
    m.keep_us = 0;
    m.last_issue_us = m.last_read_us = 0;
}

bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }
uint32_t PleReader::row_bytes() const { return impl_->row_bytes; }
uint64_t PleReader::ram_bytes() const {
    if (!impl_->ram_mode) return 0;
    const uint64_t per = impl_->split_mode
                             ? ((uint64_t) impl_->code_row_bytes + (uint64_t) impl_->scale_row_bytes)
                             : (uint64_t) impl_->row_bytes;
    return impl_->n_rows * per;
}

uint64_t PleReader::cache_index_bytes(uint32_t cache_rows) {
    const uint64_t capacity = uint64_t(cache_rows) / WAYS * WAYS;
    return capacity * sizeof(RowCache::Entry) +
           ((capacity + RowCache::block_rows - 1) / RowCache::block_rows) * sizeof(std::unique_ptr<uint8_t[]>);
}

void prefetch_mapped_rows(const uint8_t* base, uint64_t n_rows, uint32_t row_bytes, const uint32_t* rows, size_t count) {
    if (base == nullptr || rows == nullptr || row_bytes == 0 || count == 0) return;
    constexpr size_t kBatch = 256;
    const void* addrs[kBatch];
    uint64_t sizes[kBatch];
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= n_rows) continue;
        addrs[m] = base + (uint64_t) rows[i] * row_bytes;
        sizes[m] = row_bytes;
        if (++m == kBatch) {
            platform::advise_willneed(addrs, sizes, m);
            m = 0;
        }
    }
    if (m > 0) platform::advise_willneed(addrs, sizes, m);
}

PleReader::Ticket PleReader::issue(const uint32_t* rows, size_t n, uint8_t* out_raw) {
    Impl& m = *impl_;
    if (m.split_mode) return m.issue_split(rows, n, out_raw);
    if (m.ram_mode) {
        const uint32_t rb = m.row_bytes;
        for (size_t i = 0; i < n; ++i) {
            uint8_t* dst = out_raw + i * rb;
            if (rows[i] >= m.n_rows) std::memset(dst, 0, rb);
            else std::memcpy(dst, m.mapped_data + (uint64_t) rows[i] * rb, rb);
        }
        std::lock_guard<std::mutex> lk(m.mu);
        const uint32_t id = m.next_ticket++;
        if (m.next_ticket == 0) m.next_ticket = 1;
        m.stats.requests += n;
        m.tickets[id].pending = 0;
        return Ticket{id};
    }
    struct Miss { uint64_t first; uint32_t in_page, row; uint8_t* dst; };
    SmallPod<Miss, 256> miss;
    std::unique_lock<std::mutex> lk(m.mu);
    const uint32_t id = m.next_ticket++;
    if (m.next_ticket == 0) m.next_ticket = 1;
    const double now = now_us();
    const bool rearm = m.keep_us > 0 && (m.last_issue_us <= 0 || now - m.last_issue_us > m.keep_window_us);
    m.last_issue_us = now;
    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* dst = out_raw + i * rb;
        ++m.stats.requests;
        if (rows[i] >= m.n_rows) { std::memset(dst, 0, rb); continue; }
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        const uint64_t first = at / PAGE * PAGE;
        miss.push_back(Miss{first, (uint32_t) (at - first), rows[i], dst});
    }
    if (miss.empty()) {
        m.tickets[id].pending = 0;
        lk.unlock();
        if (rearm) m.cv_work.notify_one();
        return Ticket{id};
    }
    m.tickets[id].pending = 1;
    lk.unlock();
    struct Part { uint64_t page; Use use; };
    SmallPod<Part, 320> parts;
    parts.reserve(miss.size() + miss.size() / 16 + 1);
    std::vector<std::pair<uint32_t, uint8_t*>> split;
    for (const Miss& x : miss) {
        const uint32_t head_bytes = std::min(rb, PAGE - x.in_page);
        parts.push_back(Part{x.first, Use{x.row, x.in_page, x.dst, head_bytes}});
        if (head_bytes < rb) {
            parts.push_back(Part{x.first + PAGE, Use{x.row, 0, x.dst + head_bytes, rb - head_bytes}});
            split.emplace_back(x.row, x.dst);
        }
    }
    std::stable_sort(parts.begin(), parts.end(), [](const Part& a, const Part& b) { return a.page < b.page; });
    SmallPod<uint32_t, 321> start;
    start.reserve(parts.size() + 1);
    for (size_t i = 0; i < parts.size(); ++i)
        if (i == 0 || parts[i].page != parts[i - 1].page) start.push_back((uint32_t) i);
    const size_t pages = start.size();
    start.push_back((uint32_t) parts.size());
    SmallPod<uint32_t, 320> order;
    order.resize(pages);
    for (size_t i = 0; i < pages; ++i) order[i] = (uint32_t) i;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (size_t i = pages; i > 1; --i) {
        seed += 0x9E3779B97F4A7C15ull;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        std::swap(order[i - 1], order[(size_t) (z % i)]);
    }
    constexpr size_t kBatch = 1024;
    bool first_batch = true;
    const uint64_t dedup = parts.size() - pages;
    auto enqueue_range = [&](size_t p0, size_t p1, bool last) {
        const size_t n_batch = p1 - p0;
        lk.lock();
        TicketState& ts = m.tickets[id];
        if (first_batch) {
            ts.pending = (uint32_t) pages;
            ts.split = std::move(split);
            m.stats.dedup_rows += dedup;
        }
        first_batch = false;
        const bool failed = !m.error.empty();
        if (failed) {
            ts.pending -= std::min<uint32_t>(ts.pending, (uint32_t) n_batch);
        } else {
            for (size_t p = p0; p < p1; ++p) {
                const uint32_t a = start[order[p]], b = start[order[p] + 1];
                Job& j = m.queue.emplace_back();
                j.ticket = id;
                j.offset = parts[a].page;
                j.uses.reserve(b - a);
                for (uint32_t i = a; i < b; ++i) j.uses.push_back(parts[i].use);
            }
        }
        const bool any = !failed && n_batch > 0;
        if (failed) m.signal_done();
        lk.unlock();
        if (any) { m.cv_work.notify_one(); m.file.wake(); }
        else if (last && pages == 0) m.signal_done();
    };
    if (pages == 0) enqueue_range(0, 0, true);
    else for (size_t p0 = 0; p0 < pages; p0 += kBatch) enqueue_range(p0, std::min(pages, p0 + kBatch), p0 + kBatch >= pages);
    return Ticket{id};
}

bool PleReader::ready(Ticket t) const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    const auto it = m.tickets.find(t.id);
    return it == m.tickets.end() || it->second.pending == 0 || !m.error.empty();
}

bool PleReader::collect(Ticket t, std::string& err, bool spin) {
    Impl& m = *impl_;
    const double start = now_us();
    std::unique_lock<std::mutex> lk(m.mu);
    auto it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    const auto done = [&] {
        const auto current = m.tickets.find(t.id);
        return current == m.tickets.end() || current->second.pending == 0;
    };
    if (!done()) {
        if (spin) {
            core::SpinWait sw;
            while (!done() && now_us() - start < COLLECT_SPIN_US) {
                const uint64_t gen = m.done_gen.load(std::memory_order_acquire);
                lk.unlock();
                while (m.done_gen.load(std::memory_order_acquire) == gen && now_us() - start < COLLECT_SPIN_US) sw();
                lk.lock();
            }
        }
        m.cv_done.wait(lk, done);
    }
    it = m.tickets.find(t.id);
    if (it == m.tickets.end()) { err = "PleReader: unknown ticket"; return false; }
    if (!it->second.error.empty()) {
        err = it->second.error;
        m.tickets.erase(it);
        return false;
    }
    if (!m.error.empty()) {
        err = m.error;
        m.tickets.erase(it);
        return false;
    }
    for (const auto& [row, dst] : it->second.split) m.cache.insert(row, dst);
    m.stats.wait_us += now_us() - start;
    m.tickets.erase(it);
    return true;
}

void PleReader::set_keepalive(double period_ms, double window_s) {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.keep_us = period_ms > 0 ? period_ms * 1000.0 : 0.0;
        m.keep_window_us = window_s > 0 ? window_s * 1e6 : 0.0;
        if (m.keep_us > 0 && m.last_issue_us <= 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::rearm_keepalive() {
    Impl& m = *impl_;
    if (m.ram_mode) return;
    {
        std::lock_guard<std::mutex> lk(m.mu);
        if (m.keep_us > 0) m.last_issue_us = now_us();
    }
    m.cv_work.notify_all();
}

void PleReader::set_injected_delay_us(double delay_us) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->delay_us = delay_us < 0 ? 0 : delay_us;
}
const ReaderStats& PleReader::stats() const { return impl_->stats; }
ReaderStats PleReader::snapshot() const {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    return m.stats;
}
void PleReader::reset_stats() {
    Impl& m = *impl_;
    std::lock_guard<std::mutex> lk(m.mu);
    m.stats = ReaderStats{};
    m.ring_pos = 0;
}
uint64_t PleReader::cache_capacity() const { return impl_->cache.sets * WAYS; }
uint64_t PleReader::cache_size() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cache.used;
}

}  // namespace basalt::ngram
