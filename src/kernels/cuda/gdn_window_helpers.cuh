// src/kernels/cuda/gdn_window_helpers.cuh - width-generic, __expf-free device helpers shared by gdn_window.cu.
// Included inside namespace basalt::kernels { namespace { ... } } in gdn_window.cu (and mid_chain.cu / dec_moe_prelude.cuh).
#pragma once

constexpr int S = 128;   // state size
constexpr int RG = 4;    // row groups
constexpr int RPG = S / RG;

struct Q81 {
    half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ float div_approx_ftz(float a, float b) {
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// q8_1_quant with native_mmvq.cu's division
__device__ __forceinline__ int8_t q8_1_quant_fm(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(div_approx_ftz(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

// per-phase %globaltimer of each block's thread 0 (a bench hook; null in the engine)
__device__ __forceinline__ void stamp(const DecRecArgs& a, int i) {
    if (a.stamps == nullptr || threadIdx.x != 0) return;
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    a.stamps[blockIdx.x * 10 + i] = t;
}

// the rows a kernel of MAXT rows keeps in shared memory: 8 up to 8 rows (one layout for every narrow window), else MAXT
__host__ __device__ constexpr int rec_rows(int maxt) { return maxt <= 8 ? 8 : maxt; }

template<int M>
struct RecSmemCore {
    float qn[M][S], kn[M][S];
    float v[M][32];
    float red_kv[RG][32], red_o[RG][32];
    float part[2][M][RG];   // the q/k L2 partials
    float g[M], b[M];
};

// The paired cluster uses this part twice, without staging the two heads' gate weights.
template<int M>
struct RecResultSmem : RecSmemCore<M> {
    float oc[M][32];
    float wsum[M][4];       // every rank's sum of squares per token, pushed by the ranks
};

// NJ: uint4 of bf16 per lane in an alpha/beta row (its width / 256). M: rows (rec_rows).
template<int NJ, int M = 8, bool SPLIT = false>
struct RecSmem : RecResultSmem<M> {
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

template<int NJ, int M>
struct RecSmem<NJ, M, true> : RecSmemCore<M> {
    uint4 wab[2][32 * NJ];         // the head's alpha and beta rows
};

// The launch's value head `head` under the head map (gdn_window.hpp): gh the layer's value head, qh its key head, lq
// the card's key head, nkl / nvl the card's key and value heads, cl the card's qkv channels.
struct HeadMap {
    int gh, qh, lq, nkl, nvl, cl;
};
__device__ __forceinline__ HeadMap head_map(const DecRecArgs& a, int head) {
    HeadMap m;
    if (a.nk > 0) {
        m.nkl = a.nk; m.nvl = a.nk * (a.h_v / a.h_k); m.lq = head % a.nk;
        m.gh = (head / a.nk) * a.h_k + a.k0 + m.lq; m.qh = a.k0 + m.lq;
        m.cl = (2 * m.nkl + m.nvl) * S;
    } else {
        m.nkl = a.h_k; m.nvl = a.h_v; m.lq = head % a.h_k; m.gh = head; m.qh = m.lq; m.cl = a.C;
    }
    return m;
}

// sum of squares over the warp's 32 values, the recurrence's butterfly
__device__ __forceinline__ float sq32(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

// The block's barrier.  SUB: only threads [0, S) of a larger block run the head (named barrier 1).
template<bool SUB>
__device__ __forceinline__ void rec_sync() {
    if (SUB) asm volatile("bar.sync 1, %0;" ::"n"(S) : "memory");
    else __syncthreads();
}

// Below sm_90 (a peer-tier build for an older card) the cluster machinery does not exist: only the SPLIT
// instantiation is compiled there, where `cluster` is always null, so its type degenerates to void*.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define DM_REC_NO_CLUSTERS 1
using DmRecClusterPtr = void*;
#else
#define DM_REC_NO_CLUSTERS 0
using DmRecClusterPtr = cg::cluster_group*;
#endif

// A segment's arguments: its state, its window rows and, with `dst`, its own sequence's rows
__device__ __forceinline__ DecRecArgs seg_args(const DecRecArgs& a0, const SegRow& r, size_t state_off, const SegDst* dst,
                                               size_t off_c, size_t off_hv) {
    DecRecArgs a = a0;
    const size_t vd = (size_t) S * a.h_v, r0 = (size_t) r.row0;
    a.state = r.gdn + state_off;
    a.tree_parent = r.tree_parent;
    a.qkv += r0 * a.C; a.x += r0 * a.n_embd; a.z += r0 * vd;
    if (!dst) {
        a.h += r0 * a.C;
        a.gate += r0 * a.h_v; a.beta += r0 * a.h_v;
    } else {   // the segment's own rows in its sequence
        const SegDst d = dst[blockIdx.y];
        a.h = d.h + off_c;
        a.gate = d.gate + off_hv;
        a.beta = d.beta + off_hv;
        a.qkv_out = d.qkv + off_c;
    }
    if (a.y) a.y += r0 * vd;
    if (a.y16) a.y16 += r0 * vd;
    if (a.o) a.o += r0 * vd;
    if (a.v_tilde) a.v_tilde += r0 * vd;
    if (a.cum_g) a.cum_g += r0 * a.h_v;
    a.yq = static_cast<char*>(a.yq) + r0 * (vd / 32) * sizeof(Q81);
    return a;
}

#if !DM_REC_NO_CLUSTERS
// a 4-byte cp.async into shared memory (the segment kernels gather their rows with these, all in flight together)
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
}

template<int MAXT>
struct SegConvSmem {
    float x[2][MAXT][S];
    float part[2][MAXT][RG];
};

template<int MAXT>
struct SegRecSmem {
    float qn[MAXT][S], kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[2][RG][32], red_o[2][RG][32];
    float g[MAXT], b[MAXT], gt[MAXT];
};
#endif  // !DM_REC_NO_CLUSTERS
