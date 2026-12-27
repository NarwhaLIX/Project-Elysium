// include/basalt/core/expert_tier_alias.hpp - zero-remap compute-buffer aliasing over ExpertTier VRAM.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

class ExpertTier;

/// A permanent main-card home without a RAM/file copy, backed up D2H across a segmented cache_ scratch loan.
struct AliasBackedHome {
    int layer = 0;
    int expert = 0;
    int32_t slot = -1;
    std::vector<uint8_t> bytes;
};

/// A permanent main-card home with an existing host copy (RAM or mapped file) to H2D-restore into its exact slot.
struct AliasRestoredHome {
    int layer = 0;
    int expert = 0;
    int32_t slot = -1;
};

/// Private aliasing state held by ExpertTier (allocated lazily on first alias).
struct ExpertTierAliasState {
    int64_t aliased_ext_per_layer = 0;
    std::vector<AliasBackedHome> backed_homes;
    std::vector<int32_t> backed_index;   ///< [layer * n_expert + e] -> index in backed_homes, or -1
    std::vector<AliasRestoredHome> restored_homes;
};

/// RAII handle for borrowing temporary compute/prefill scratch from an ExpertTier without VMM unmap/remap.
class ComputeBufferAlias {
public:
    ComputeBufferAlias() = default;
    ~ComputeBufferAlias();
    ComputeBufferAlias(const ComputeBufferAlias&) = delete;
    ComputeBufferAlias& operator=(const ComputeBufferAlias&) = delete;
    ComputeBufferAlias(ComputeBufferAlias&& o) noexcept;
    ComputeBufferAlias& operator=(ComputeBufferAlias&& o) noexcept;

    /// Borrows at least `bytes` contiguous device scratch bytes from `tier` via lend_bytes(..., scratch=true).
    bool acquire(ExpertTier& tier, uint64_t bytes);
    uint8_t* data() const noexcept { return data_; }
    uint64_t bytes() const noexcept { return bytes_; }
    bool active() const noexcept { return tier_ != nullptr && data_ != nullptr && bytes_ > 0; }
    /// Releases the aliased scratch back to `tier`, restoring evicted homes/copies when `restore` is true.
    bool release(std::string& err, bool restore = true);

private:
    ExpertTier* tier_ = nullptr;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
};

}  // namespace basalt::core
