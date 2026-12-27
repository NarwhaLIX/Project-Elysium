// src/kernels/cuda/gdn_specla_commit.cu - TreeWY + SpecLA single-pass rank-a deferred commit TU (target: kernels).
// Dedicated translation unit so nvcc compile time stays well below 120s.
#include "gdn_specla_commit.cuh"
#include "gumbel_fgs.cuh"

#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

using namespace specla_dev;

void specla_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// Single-pass rank-a SpecLA + path-indexed conv commit across all GDN layers (100% CUDA-graph capturable).
template <int MAX_A>
__global__ void __launch_bounds__(32 * kRowGroups) k_gdn_specla_commit_layers(GdnSpeclaCommitArgs args,
                                                                              int conv_blocks) {
    if (args.d_n_acc == nullptr) return;
    const int raw_a = *args.d_n_acc;
    const int a = raw_a > MAX_A ? MAX_A : raw_a;
    if (a <= 0) return;
    specla_commit_layers_body<MAX_A>(args, a, conv_blocks);
}

}  // namespace

void gdn_specla_commit_layers(const GdnSpeclaCommitArgs& args, void* stream, int blocks, int max_a) {
    if (args.n_layers <= 0 || args.state == nullptr || args.d_n_acc == nullptr) return;
    if (args.conv_only == 0 && (args.h == nullptr || args.v_tilde == nullptr || (args.gate == nullptr && args.cum_g == nullptr))) return;
    const int conv_blocks = (args.C + 32 * kRowGroups - 1) / (32 * kRowGroups);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1));
    const dim3 block(32, kRowGroups);
    if (max_a <= 8) {
        k_gdn_specla_commit_layers<8><<<grid, block, 0, (cudaStream_t) stream>>>(args, conv_blocks);
    } else if (max_a <= kSegMaxT) {
        k_gdn_specla_commit_layers<kSegMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(args, conv_blocks);
    } else {
        k_gdn_specla_commit_layers<kMaxAcc><<<grid, block, 0, (cudaStream_t) stream>>>(args, conv_blocks);
    }
    specla_check("gdn_specla_commit_layers");
}

uint64_t gumbel_csprng_seed_host() { return gumbel_csprng_seed(); }

}  // namespace basalt::kernels
