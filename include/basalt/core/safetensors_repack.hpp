// include/basalt/core/safetensors_repack.hpp - pure-host portable C++20 expert blob repack engine (Type-39/40/46).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

enum class RepackMode : uint8_t {
    RawType47 = 0,               ///< zero-copy split-plane NVFP4_SPLIT (type 47)
    Mxfp4Type39 = 1,             ///< 2D MXFP4: nibbles + E8M0 -> type 39 (17 B / 32 vals)
    Nvfp4Type40 = 2,             ///< 2D or 3D half-split [0..ff)/[ff..2ff) E2M1 + UE4M3 -> type 40 (36 B/64) + 16B tail
    Nvfp4Type40FusedEvenOdd = 3, ///< 3D fused even=gate / odd=up + down -> type 40 (36 B/64) + 16B tail
    Mxfp8Type46 = 4,             ///< 2D or 3D half-split E4M3 + U8/E8M0 -> type 46 (132 B/128), down cols pad128(ff)
    Mxfp8Type46FusedEvenOdd = 5, ///< 3D fused even=gate / odd=up + down -> type 46 (132 B/128)
    Nvfp4Type40Csf = 6,          ///< 2D NVFP4 with CSF compressed block scales (fixed + uint32 exceptions) -> type 40
};

inline constexpr uint8_t kMaxRepackSlices = 9;

struct RepackSpec {
    RepackMode mode = RepackMode::RawType47;
    int hidden = 0;
    int ff = 0;
    bool fused_gu = false;              ///< true for 4-slice 3D half-split [gu_c|gu_s|dn_c|dn_s]
    float ws2[4] = {1.0f, 1.0f, 1.0f, 0.0f};  ///< Type-40 FP32 tail {s_gate, s_up, s_down, 0}
    float per_expert_scale = 1.0f;      ///< Mxfp8Type46 down-projection multiplier (1.0 = identity)
    uint8_t csf_mask = 0;               ///< bit r=1 -> role r (0=gate,1=up,2=down) uses CSF scales (0 defaults to 0x7)
    uint32_t csf_exc_counts[3] = {0, 0, 0}; ///< per-role CSF uint32 exception counts
};

/// One contiguous raw slice inside a shard file mapped to `raw_offset` in the repack input buffer.
struct RawSlice {
    int shard_idx = -1;
    uint64_t file_offset = 0;
    uint64_t raw_offset = 0;
    uint64_t bytes = 0;
};

/// Pure-host description of one repacked expert blob across 4..9 raw shard slices.
struct RepackExpertSpec {
    RepackSpec repack{};
    uint64_t blob_bytes = 0;
    uint64_t raw_bytes = 0;
    uint8_t n_slices = 0;
    RawSlice slices[kMaxRepackSlices]{};
};

/// Decodes CSF compressed block scale stream (fixed + LE uint32 exceptions) into UE4M3 scales [rows, cols / 16].
bool csf_decode_scales(const uint8_t* fixed, size_t fixed_bytes, const uint8_t* exc, size_t exc_bytes,
                       int rows, int cols, uint8_t* out, std::string& err);

/// Exact IEEE-754 RNE rounding of finite double to E4M3FN byte (saturates at +-448, no -0).
uint8_t f64_to_f8_e4m3_rn(double x);

/// Expected concatenated raw input byte count for one expert under `spec` (0 if invalid).
uint64_t repack_raw_bytes(const RepackSpec& spec);

/// Expected output blob byte count for one expert under `spec` (0 if invalid).
uint64_t repack_blob_bytes(const RepackSpec& spec);

/// Repacks raw slices `[raw, raw + raw_bytes)` into `dst` (`repack_blob_bytes(spec)` bytes).
/// Pure portable C++20, thread-safe, zero CUDA.
bool repack_expert_blob(const RepackSpec& spec, const uint8_t* raw, size_t raw_bytes,
                        uint8_t* dst, std::string& err);

/// FileReads::Blob::RepackFn trampoline (`ctx` points to a `RepackSpec`).
bool repack_expert_blob_cb(const void* ctx, const uint8_t* raw, size_t raw_bytes,
                           uint8_t* dst, std::string& err);

}  // namespace basalt::core
