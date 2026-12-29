// include/basalt/core/file_reads.hpp - expert blobs read from the pack into RAM places, off the caller's thread.
//
// A lookup that routes to experts only the file holds reads each one whole into a place of the RAM tier. The reads go
// through platform::DirectFile: an aligned piece lands straight in its slot, a misaligned one through a staging buffer,
// so the CPU never faults the file in a page at a time. Read around the OS file cache, the cache does not compete with
// the RAM tier for memory; on Windows, where the pack is also mapped, that is the tier's choice (see open). A file
// system that refuses unbuffered reads is read through the file cache instead.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class FileReads {
public:
    enum class State : uint8_t { Pending, GuReady, Ready, Failed };
    using ReadState = std::atomic<State>;

    /// One contiguous slice of a multi-shard or causal blob.
    struct Slice {
        int file_idx = 0;
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        bool is_dn = false;
        uint64_t raw_off = 0;
    };

    using RepackFn = bool (*)(const void* ctx, const uint8_t* raw, size_t raw_bytes, uint8_t* dst, std::string& err);

    /// `bytes` of the file at `off` go to `dst` (or `slices[0..n_slices)` for multi-shard/causal reads).
    /// An optional state is published at `GuReady` (when split into GU + DN) and `Ready`/`Failed`.
    /// When `repack != nullptr`, raw slices land in a disjoint per-batch scratch buffer at `Slice::raw_off`,
    /// `is_dn` is forced false, and `repack()` runs once all slices land before publishing `Ready`/`Failed`.
    struct Blob {
        uint64_t off = 0, bytes = 0;
        uint8_t* dst = nullptr;
        ReadState* state = nullptr;
        uint64_t gu_bytes = 0;
        int file_idx = 0;
        uint8_t n_slices = 0;
        Slice slices[6]{};
        bool prefill = false;
        RepackFn repack = nullptr;
        const void* repack_ctx = nullptr;
        uint64_t raw_bytes = 0;
    };

    /// Balanced equal-sector chunk size (<= `max_piece`, aligned to `DirectFile::alignment()`) for prefill reads.
    static uint32_t balanced_prefill_chunk(uint64_t aligned_len, uint32_t max_piece = 2u << 20);

    FileReads() = default;
    ~FileReads();
    FileReads(const FileReads&) = delete;
    FileReads& operator=(const FileReads&) = delete;

    /// `path` is the file, `fd` a descriptor of it that reads through the file cache. `mapped_elsewhere` (the default):
    /// the process also maps the pack, so Windows reads it through the file cache, concurrently
    /// (platform::DirectFile::open); false reads it around the cache there too, which NTFS runs one read at a time, for a
    /// tier whose RAM is sized to what the machine has left.
    bool open(const std::string& path, int fd, std::string& err, bool mapped_elsewhere = true);
    /// Opens multiple read-only shard files (indexed by `Blob::file_idx` / `Slice::file_idx`), owning fallback FDs.
    bool open_shards(const std::vector<std::string>& paths, std::string& err, bool mapped_elsewhere = true);
    bool register_staging_buffer(void* ptr, size_t bytes, std::string& err);
    void unregister_staging_buffer();
    bool is_open() const { return thread_.joinable(); }
    /// Whether the reads go around the file cache: on Windows only when opened with `mapped_elsewhere` false (the reads
    /// are asynchronous either way); a file that refused the direct open reads through `fd`.
    bool unbuffered() const { return direct_.bypasses_cache(); }

    /// Starts reading `blobs` (the previous batch was waited for). The destinations and states stay alive until `wait`.
    /// A caller may consume a destination earlier once its state is Ready (acquire).
    void start(const std::vector<Blob>& blobs);
    bool busy() const { return started_; }
    /// The batch has landed; false (with `err`) when a blob could not be read.
    bool wait(std::string& err);
    /// Wait until this blob has landed; false if any of its pieces could not be read. Still call `wait` to drain the batch.
    bool wait_one(const ReadState& state, std::string& err);
    /// Wait until `state >= min_state` or `Failed`, returning the observed state (sets `err` on `Failed`).
    State wait_phase(const ReadState& state, State min_state, std::string& err);

private:
    struct Piece {
        uint64_t at = 0;          ///< aligned file offset of the read
        uint32_t length = 0;      ///< aligned length of the read
        uint32_t skip = 0;        ///< bytes of the read before the wanted ones
        uint32_t copy = 0;        ///< wanted bytes
        uint8_t* dst = nullptr;
        bool direct = false;      ///< lands in dst without a staging copy (offset, length and dst are 4096-aligned)
        size_t blob = 0;
        int file_idx = 0;
        bool is_dn = false;
    };
    bool finish_open(std::string& err);
    int fd_for(int file_idx) const;
    void run();
    bool read_direct(const std::vector<Blob>& blobs);
    bool read_buffered(const std::vector<Blob>& blobs);
    void publish(const Blob& blob, State st);
    void record_error(const std::string& msg);
    bool finish_blob(const Blob& blob, bool read_ok, bool valid, uint64_t raw_off);

    platform::DirectFile direct_;
    int fd_ = -1;
    std::vector<int> shard_fds_;  ///< owned fallback FDs opened by `open_shards`
    uint32_t piece_bytes_ = 1u << 20;
    size_t stage_stride_ = (2u << 20) + platform::DirectFile::alignment();
    uint8_t* stage_ = nullptr;    ///< kDepth aligned buffers of `stage_stride_` bytes each
    std::vector<uint8_t> repack_buf_;  ///< worker-owned disjoint per-batch scratch for repacked blobs
    std::vector<Piece> pieces_;
    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<Blob> batch_;
    std::string err_msg_;
    bool ready_ = false, done_ = false, ok_ = true, quit_ = false;
    bool started_ = false;        ///< caller side: a batch is out
};

}  // namespace basalt::core
