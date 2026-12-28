// src/core/file_reads.cpp - expert blobs read from the pack into RAM places, off the caller's thread.
#include "basalt/core/file_reads.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::core {
namespace {

constexpr int kDepth = 32;               // pieces in flight: dst-aligned pieces hold no staging buffer to wait behind
constexpr int kReaders = 8;              // threads issuing the reads
constexpr uint64_t kAlign = platform::DirectFile::alignment();
constexpr uint32_t kPrefillMaxPiece = 2u << 20;

template<class Fn>
void for_each_span(const FileReads::Blob& b, Fn&& fn) {
    if (b.n_slices > 0) {
        for (uint8_t s = 0; s < b.n_slices && s < 6; ++s)
            if (b.slices[s].bytes > 0) fn(b.slices[s].file_idx, b.slices[s].off, b.slices[s].bytes, b.slices[s].dst, b.slices[s].is_dn);
        return;
    }
    if (b.bytes == 0) return;
    if (b.gu_bytes > 0 && b.gu_bytes < b.bytes) {
        fn(b.file_idx, b.off, b.gu_bytes, b.dst, false);
        fn(b.file_idx, b.off + b.gu_bytes, b.bytes - b.gu_bytes, b.dst + b.gu_bytes, true);
    } else {
        fn(b.file_idx, b.off, b.bytes, b.dst, false);
    }
}

static void close_fd_list(std::vector<int>& fds) {
    for (int f : fds) if (f >= 0) platform::close_fd(f);
    fds.clear();
}

}  // namespace

uint32_t FileReads::balanced_prefill_chunk(uint64_t aligned_len, uint32_t max_piece) {
    const uint64_t a = kAlign;
    const uint64_t mp = std::max<uint64_t>(a, ((uint64_t) max_piece / a) * a);
    if (aligned_len == 0) return (uint32_t) a;
    if (aligned_len <= mp) return (uint32_t) (((aligned_len + a - 1) / a) * a);
    const uint64_t n = aligned_len / mp + (aligned_len % mp != 0 ? 1ull : 0ull);
    const uint64_t raw = aligned_len / n + (aligned_len % n != 0 ? 1ull : 0ull);
    return (uint32_t) (((raw + a - 1) / a) * a);
}

FileReads::~FileReads() {
    if (thread_.joinable()) {
        std::string e;
        wait(e);
        { std::lock_guard<std::mutex> g(mu_); quit_ = true; }
        cv_.notify_all();
        thread_.join();
    }
    direct_.close();
    platform::free_aligned(stage_);
    close_fd_list(shard_fds_);
}

bool FileReads::finish_open(std::string& err) {
    if (direct_.is_open()) {
        const uint32_t max_r = direct_.max_read_bytes();
        piece_bytes_ = std::max<uint32_t>((uint32_t) kAlign, (max_r / (uint32_t) kAlign) * (uint32_t) kAlign);
        stage_stride_ = (size_t) std::max<uint32_t>(piece_bytes_, kPrefillMaxPiece) + kAlign;
        stage_ = (uint8_t*) platform::alloc_aligned(stage_stride_ * kDepth, kAlign);
        if (stage_ == nullptr) { direct_.close(); err = "cannot allocate the file read buffers"; return false; }
    }
    try {
        thread_ = std::thread([this] { run(); });
    } catch (const std::exception& e) {
        direct_.close(); platform::free_aligned(stage_); stage_ = nullptr;
        err = std::string("cannot start the file read thread: ") + e.what();
        return false;
    }
    return true;
}

bool FileReads::open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere) {
    fd_ = fd;
    std::string why;
    if (!direct_.open(path, why, kReaders, mapped_elsewhere))
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    return finish_open(err);
}

bool FileReads::open_shards(const std::vector<std::string>& paths, std::string& err, bool mapped_elsewhere) {
    if (paths.empty()) { err = "no shard paths"; return false; }
    close_fd_list(shard_fds_);
    shard_fds_.reserve(paths.size());
    for (const std::string& p : paths) {
        const int f = platform::open_fd_utf8(p);
        if (f < 0) { close_fd_list(shard_fds_); err = "cannot open shard " + p; return false; }
        shard_fds_.push_back(f);
    }
    fd_ = shard_fds_[0];
    std::string why;
    if (!direct_.open_shards(paths, why, kReaders, mapped_elsewhere))
        basalt::log::warn("basalt", "file experts read through the file cache: %s", why.c_str());
    if (!finish_open(err)) { close_fd_list(shard_fds_); fd_ = -1; return false; }
    return true;
}

bool FileReads::register_staging_buffer(void* ptr, size_t bytes, std::string& err) {
    return !direct_.is_open() || direct_.register_staging_buffer(ptr, bytes, err);
}
void FileReads::unregister_staging_buffer() { if (direct_.is_open()) direct_.unregister_staging_buffer(); }

int FileReads::fd_for(int file_idx) const {
    if (!shard_fds_.empty())
        return (file_idx >= 0 && (size_t) file_idx < shard_fds_.size()) ? shard_fds_[(size_t) file_idx] : -1;
    return file_idx == 0 ? fd_ : -1;
}

void FileReads::start(const std::vector<Blob>& blobs) {
    {
        std::lock_guard<std::mutex> g(mu_);
        batch_ = blobs;
        for (const Blob& blob : batch_)
            if (blob.state) blob.state->store(State::Pending, std::memory_order_relaxed);
        ready_ = true;
        done_ = false;
    }
    cv_.notify_all();
    started_ = true;
}

bool FileReads::wait(std::string& err) {
    if (!started_) return true;
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return done_; });
    started_ = false;
    if (ok_) return true;
    ok_ = true;
    err = "cannot read an expert from the pack";
    return false;
}

FileReads::State FileReads::wait_phase(const ReadState& state, State min_state, std::string& err) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
        const State s = state.load(std::memory_order_acquire);
        return done_ || s >= min_state || s == State::Failed;
    });
    const State s = state.load(std::memory_order_acquire);
    if (s == State::Failed || (done_ && s < min_state)) {
        err = "cannot read an expert from the pack";
        return State::Failed;
    }
    return s;
}

bool FileReads::wait_one(const ReadState& state, std::string& err) {
    return wait_phase(state, State::Ready, err) == State::Ready;
}
void FileReads::publish(const Blob& blob, State st) {
    if (!blob.state) return;
    { std::lock_guard<std::mutex> lock(mu_); blob.state->store(st, std::memory_order_release); }
    cv_.notify_all();
}

void FileReads::run() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_.wait(lk, [&] { return quit_ || ready_; });
        if (quit_) return;
        ready_ = false;
        lk.unlock();
        const bool ok = direct_.is_open() ? read_direct(batch_) : read_buffered(batch_);
        lk.lock();
        ok_ = ok;
        done_ = true;
        cv_.notify_all();
    }
}

bool FileReads::read_buffered(const std::vector<Blob>& blobs) {
    std::vector<uint8_t> has_gu(blobs.size(), 0), has_dn(blobs.size(), 0), blob_ok(blobs.size(), 1);
    size_t n_causal = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        for_each_span(blobs[i], [&](int, uint64_t, uint64_t, uint8_t*, bool is_dn) { (is_dn ? has_dn : has_gu)[i] = 1; });
        if (has_gu[i] && has_dn[i]) ++n_causal;
    }
    bool ok = true;
    auto read_phase = [&](size_t i, bool want_dn) {
        for_each_span(blobs[i], [&](int fidx, uint64_t off, uint64_t bytes, uint8_t* dst, bool is_dn) {
            if (is_dn != want_dn) return;
            const int fd = fd_for(fidx);
            const bool landed = fd >= 0 && platform::pread_all(fd, dst, bytes, off);
            blob_ok[i] = blob_ok[i] && landed;
            ok = ok && landed;
        });
    };
    for (size_t i = 0; i < blobs.size(); ++i) {
        read_phase(i, false);
        if (n_causal >= 2) {
            if (!has_dn[i]) publish(blobs[i], blob_ok[i] ? State::Ready : State::Failed);
            else if (has_gu[i] && blob_ok[i]) publish(blobs[i], State::GuReady);
        } else {
            if (has_gu[i] && has_dn[i] && blob_ok[i]) publish(blobs[i], State::GuReady);
            read_phase(i, true);
            publish(blobs[i], blob_ok[i] ? State::Ready : State::Failed);
        }
    }
    if (n_causal >= 2)
        for (size_t i = 0; i < blobs.size(); ++i)
            if (has_dn[i]) { read_phase(i, true); publish(blobs[i], blob_ok[i] ? State::Ready : State::Failed); }
    return ok;
}

// Each blob in aligned pieces; pre-sum per-blob GU/DN piece counts before any SQE submit so mid-submit CQ drains
// never publish GuReady/Ready early. Preserves caller blob order 0..k-1: interleaved [GU_0.., DN_0..] for k_causal==1,
// GU-first across all blobs then DN across all blobs for k_causal>=2.
bool FileReads::read_direct(const std::vector<Blob>& blobs) {
    struct Progress {
        size_t gu_pending = 0, dn_pending = 0;
        bool ok = true, gu_notified = false;
    };
    std::vector<Progress> progress(blobs.size());
    std::vector<Piece> gu_pieces, dn_pieces;
    size_t n_causal = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        for_each_span(blobs[i], [&](int fidx, uint64_t off, uint64_t bytes, uint8_t* base_dst, bool is_dn) {
            const uint64_t end = off + bytes;
            const uint64_t start_at = off / kAlign * kAlign;
            const uint64_t end_at = (end + kAlign - 1) / kAlign * kAlign;
            const uint32_t step =
                blobs[i].prefill ? balanced_prefill_chunk(end_at - start_at, kPrefillMaxPiece) : piece_bytes_;
            for (uint64_t at = start_at; at < end; at += step) {
                const uint64_t lo = std::max(at, off), hi = std::min(at + step, end);
                const uint64_t stop = (hi + kAlign - 1) / kAlign * kAlign;
                uint8_t* dst = base_dst + (lo - off);
                // the O_DIRECT contract holds: land the piece in its slot, no staging copy
                const bool direct = at == lo && stop == hi && (reinterpret_cast<uintptr_t>(dst) % kAlign) == 0;
                Piece pc{at, (uint32_t) (stop - at), (uint32_t) (lo - at), (uint32_t) (hi - lo), dst, direct, i, fidx, is_dn};
                if (is_dn) { dn_pieces.push_back(pc); ++progress[i].dn_pending; }
                else { gu_pieces.push_back(pc); ++progress[i].gu_pending; }
            }
        });
        if (progress[i].gu_pending == 0 && progress[i].dn_pending == 0) publish(blobs[i], State::Ready);
        else if (progress[i].gu_pending > 0 && progress[i].dn_pending > 0) ++n_causal;
    }
    pieces_.clear();
    pieces_.reserve(gu_pieces.size() + dn_pieces.size());
    if (n_causal >= 2) {
        pieces_.insert(pieces_.end(), gu_pieces.begin(), gu_pieces.end());
        pieces_.insert(pieces_.end(), dn_pieces.begin(), dn_pieces.end());
    } else {
        size_t gi = 0, di = 0;
        for (size_t i = 0; i < blobs.size(); ++i) {
            while (gi < gu_pieces.size() && gu_pieces[gi].blob == i) pieces_.push_back(gu_pieces[gi++]);
            while (di < dn_pieces.size() && dn_pieces[di].blob == i) pieces_.push_back(dn_pieces[di++]);
        }
    }
    bool ok = true;
    const auto landed = [&](const Piece& p, bool success) {
        Progress& b = progress[p.blob];
        b.ok = b.ok && success;
        ok = ok && success;
        if (p.is_dn) --b.dn_pending; else --b.gu_pending;
        if (b.gu_pending == 0 && b.dn_pending == 0) {
            publish(blobs[p.blob], b.ok ? State::Ready : State::Failed);
        } else if (b.gu_pending == 0 && b.dn_pending > 0 && b.ok && !b.gu_notified) {
            b.gu_notified = true;
            publish(blobs[p.blob], State::GuReady);
        }
    };
    const auto by_cache = [&](const Piece& p) {
        const int fd = fd_for(p.file_idx);
        landed(p, fd >= 0 && platform::pread_all(fd, p.dst, p.copy, p.at + p.skip));
    };
    size_t next = 0;
    int in_flight = 0, piece_of[kDepth] = {}, free_buf[kDepth] = {}, n_free = kDepth;
    bool active[kDepth] = {};
    for (int i = 0; i < kDepth; ++i) free_buf[i] = kDepth - 1 - i;
    std::string err;
    const auto flush_submits = [&] {
        while (n_free > 0 && next < pieces_.size()) {
            platform::ReadRequest reqs[kDepth];
            int bufs[kDepth];
            size_t pids[kDepth], batch_n = 0;
            while (n_free > 0 && next < pieces_.size()) {
                const int buf = free_buf[--n_free];
                const size_t pid = next++;
                const Piece& pc = pieces_[pid];
                uint8_t* into = pc.direct ? pc.dst : stage_ + (size_t) buf * stage_stride_;
                reqs[batch_n] = {pc.at, into, pc.length, (uint64_t) buf, pc.file_idx};
                bufs[batch_n] = buf; pids[batch_n] = pid; ++batch_n;
            }
            const size_t got = direct_.submit_batch(reqs, batch_n, err);
            for (size_t j = 0; j < got; ++j) { piece_of[bufs[j]] = (int) pids[j]; active[bufs[j]] = true; ++in_flight; }
            if (got < batch_n) {
                for (size_t j = batch_n; j-- > got;) free_buf[n_free++] = bufs[j];
                by_cache(pieces_[pids[got]]);
                next = pids[got] + 1;
            }
        }
    };
    flush_submits();
    platform::Completion done[kDepth];
    while (in_flight > 0) {
        const int n = direct_.wait(done, kDepth, -1);
        if (n <= 0) {
            direct_.close();
            for (int buf = 0; buf < kDepth; ++buf)
                if (active[buf]) { by_cache(pieces_[(size_t) piece_of[buf]]); active[buf] = false; }
            while (next < pieces_.size()) by_cache(pieces_[next++]);
            break;
        }
        for (int c = 0; c < n; ++c) {
            if (done[c].tag == platform::DirectFile::WAKE_TAG || done[c].tag >= (uint64_t) kDepth) continue;
            const int buf = (int) done[c].tag;
            if (!active[buf]) continue;
            const Piece& p = pieces_[(size_t) piece_of[buf]];
            active[buf] = false; --in_flight; free_buf[n_free++] = buf;
            if (done[c].ok && p.direct && done[c].bytes == p.length) landed(p, true);
            else if (done[c].ok && !p.direct && done[c].bytes >= p.skip + p.copy) {
                std::memcpy(p.dst, stage_ + (size_t) buf * stage_stride_ + p.skip, p.copy);
                landed(p, true);
            } else by_cache(p);
        }
        flush_submits();
    }
    return ok;
}

}  // namespace basalt::core
