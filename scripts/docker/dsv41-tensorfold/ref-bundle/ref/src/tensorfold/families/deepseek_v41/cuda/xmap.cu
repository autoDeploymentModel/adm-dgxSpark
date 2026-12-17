// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
//
// G15 "expert map" (TF_DSV41_XMAP, xmap.py): prefetch the routed experts a layer is about to read into L2, from a
// map of expert ids that lives on the device, and record the picks for the routing-trace collector.
//
// What x3ld reads first. ld_kernel's grid is (distinct expert u, n block, (mat * SK + split) * MT + mtile) with u
// fastest and z slowest, so the gate/up launch sweeps z = (gate, split 0), (gate, split 1), ... (up, SK - 1), each
// z over every distinct expert. Split s of an expert's gate is the trellis rows [s * KT / SK, (s + 1) * KT / SK):
// one CONTIGUOUS slab of KT / SK * NT * 16 * k2 bytes (540 KiB at 3 bits on a rank: K 5,120, N 1,152, SK 4). So
// "the first slab of the gate of every expert in the window" is exactly what the launch consumes in its first
// eighth, and a prefix of each gate trellis is the right thing to have in L2 when it starts. Bytes past that
// prefix would sit in L2 under ~25+ MB of other traffic before their turn (the 24 MiB L2 would lose them).
//
// prefetch_kernel   one CTA: reads a map of ids ([R, S] int32: the router's picks of THIS window, or the same
//                   layer's picks of the PREVIOUS window from the record ring), drops ids >= E (the shared entry,
//                   pruned slots), dedups, orders by votes (rows that picked it; ties: first appearance), and issues
//                   cp.async.bulk.prefetch.L2 of the first min(slab, cap) bytes of each expert's gate trellis, in
//                   that order, up to ``budget`` bytes; optionally paced (one piece every ns_per_piece).
// record_kernel     copies [R, S] int32 ids into ring slot (*ctr % W) at row stride smax (the trace / the previous-
//                   window map).
// advance_kernel    closes a window: hdr[*ctr % W] = R, then ++*ctr.
//
// Exactness: prefetch_kernel only READS (ids, pointer table, widths) and prefetches weight memory into L2: it writes
// nothing. record_kernel / advance_kernel write only xmap's own ring (never read by a model kernel). The model's
// kernels run with the same arguments in the same stream order, so every value is unchanged (timing only).

#include <cuda_runtime.h>
#include <stdint.h>

namespace dsv41_xmap {

constexpr int MAXP = 128;                              // ids a map at most (16 rows x 7 slots = 112)
constexpr int THREADS = 128;

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void bulk_prefetch(const void *p, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#else
    for (uint32_t o = 0; o < bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char *)p + o));
#endif
}

__device__ __forceinline__ void wait_until(uint64_t due) {
    while (true) {
        const uint64_t t = now_ns();
        if (t >= due) return;
        const uint64_t left = due - t;
        __nanosleep(static_cast<unsigned>(left > 2000u ? 1000u : (left > 64u ? left / 2u : 32u)));
    }
}

struct Map {
    const int *ids;            // this window's ids [R, S] (use_prev 0) or the ring base (use_prev 1)
    const long long *ctr;      // the ring's window counter (use_prev 1)
    const int *hdr;            // rows a ring slot (use_prev 1)
    int R, S;                  // rows, ids a row (use_prev 0: R; 1: the slot's header)
    int smax;                  // row stride in ints of the source
    int W;                     // ring slots
    long long slot_stride;     // ints a ring slot
    long long layer_off;       // ints from a slot's start to this layer's rows
    int use_prev;
};

struct Weights {
    const long long *gate_ptr; // int64 [E + shared]: each entry's gate trellis
    const int *gate_k2;        // int32 [E + shared]: half-bits a value
    int E;                     // routed experts: ids >= E are skipped (the shared entry, pruned slots)
    int K, N, SK;              // gate/up launch's K (dims), N (the rank's width), K splits
};

// The selection (xmap.py ``select_host`` mirrors it): (expert id, prefix bytes) in issue order, the count returned.
__device__ int select_ids(const Map &m, const Weights &w, uint32_t cap, uint64_t budget, int *out_e, uint32_t *out_b,
                          int *ids_sh, int *votes_sh, int *rank_sh) {
    const int t = threadIdx.x;
    __shared__ int src_R;
    __shared__ const int *src_p;
    if (t == 0) {
        src_R = 0;
        src_p = nullptr;
        if (!m.use_prev) {
            src_R = m.R;
            src_p = m.ids;
        } else {
            const long long c = *m.ctr;
            if (c > 0) {
                const long long slot = (c - 1) % m.W;
                src_R = m.hdr[slot];
                src_p = m.ids + slot * m.slot_stride + m.layer_off;
            }
        }
    }
    __syncthreads();
    const int R = src_R;
    const int P = R * m.S;
    if (P <= 0 || P > MAXP) return 0;
    if (t < P) {
        const int v = __ldcg(src_p + (t / m.S) * m.smax + (t % m.S));
        ids_sh[t] = (v >= 0 && v < w.E) ? v : -1;
    }
    __syncthreads();
    int first = 0, votes = 0;
    const int me = t < P ? ids_sh[t] : -1;
    if (me >= 0) {
        first = 1;
        for (int u = 0; u < P; u++) {
            const int o = ids_sh[u];
            if (o == me) {
                votes++;
                if (u < t) first = 0;
            }
        }
    }
    if (t < MAXP) votes_sh[t] = first ? votes : 0;      // 0 = not a distinct entry
    __syncthreads();
    if (first) {                                         // rank among the distinct: votes desc, then position asc
        int r = 0;
        for (int u = 0; u < P; u++) {
            const int vu = votes_sh[u];
            if (vu > votes || (vu == votes && vu > 0 && u < t)) r++;
        }
        rank_sh[r] = t;
    }
    __syncthreads();
    __shared__ int n_sel;
    if (t == 0) {
        int n = 0, distinct = 0;
        uint64_t used = 0;
        const uint64_t KT = (uint64_t)w.K >> 4, NT = (uint64_t)w.N >> 4;
        for (int q = 0; q < P; q++) distinct += votes_sh[q] > 0;     // rank slots >= distinct were never written
        for (int r = 0; r < distinct && used < budget; r++) {
            const int e = ids_sh[rank_sh[r]];
            const uint64_t slab = KT / (uint64_t)w.SK * NT * 16u * (uint64_t)w.gate_k2[e];
            uint64_t take = slab;
            if (cap > 0 && take > cap) take = cap;
            if (take > budget - used) take = budget - used;
            take &= ~uint64_t(15);
            if (take == 0) break;
            out_e[n] = e;
            out_b[n] = static_cast<uint32_t>(take);
            used += take;
            n++;
        }
        n_sel = n;
    }
    __syncthreads();
    return n_sel;
}

__global__ void __launch_bounds__(THREADS) prefetch_kernel(Map m, Weights w, uint32_t cap, uint64_t budget,
                                                            uint32_t chunk, uint64_t ns_per_piece) {
    __shared__ int ids_sh[MAXP], votes_sh[MAXP], rank_sh[MAXP], sel_e[MAXP];
    __shared__ uint32_t sel_b[MAXP];
    const int n = select_ids(m, w, cap, budget, sel_e, sel_b, ids_sh, votes_sh, rank_sh);
    if (n == 0) return;
    const uint64_t t0 = now_ns();
    // pieces in issue order: expert 0's pieces, then expert 1's...; thread t takes pieces t, t + THREADS, ...
    uint32_t k = 0;
    for (int i = 0; i < n; i++) {
        const uint8_t *base = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(w.gate_ptr[sel_e[i]]));
        const uint32_t bytes = sel_b[i];
        for (uint32_t off = 0; off < bytes; off += chunk, k++) {
            if (k % THREADS != (uint32_t)threadIdx.x) continue;
            if (ns_per_piece) wait_until(t0 + (uint64_t)k * ns_per_piece);
            const uint32_t left = bytes - off;
            bulk_prefetch(base + off, left < chunk ? left : chunk);
        }
    }
}

__global__ void __launch_bounds__(THREADS) record_kernel(const int *__restrict__ src, int R, int S, int src_stride,
                                                          int *__restrict__ ring, const long long *__restrict__ ctr,
                                                          int W, long long slot_stride, long long layer_off,
                                                          int smax) {
    const long long slot = *ctr % W;
    int *dst = ring + slot * slot_stride + layer_off;
    for (int t = threadIdx.x; t < R * S; t += blockDim.x) {
        const int r = t / S, s = t % S;
        dst[r * smax + s] = src[r * src_stride + s];
    }
}

__global__ void advance_kernel(long long *ctr, int *hdr, int W, int R) {
    if (threadIdx.x == 0) {
        const long long c = *ctr;
        hdr[c % W] = R;
        *ctr = c + 1;
    }
}

cudaError_t launch_prefetch(const Map &m, const Weights &w, uint32_t cap, uint64_t budget, uint32_t chunk,
                            uint64_t ns_per_piece, cudaStream_t stream) {
    prefetch_kernel<<<1, THREADS, 0, stream>>>(m, w, cap, budget, chunk, ns_per_piece);
    return cudaGetLastError();
}

cudaError_t launch_record(const int *src, int R, int S, int src_stride, int *ring, const long long *ctr, int W,
                          long long slot_stride, long long layer_off, int smax, cudaStream_t stream) {
    record_kernel<<<1, THREADS, 0, stream>>>(src, R, S, src_stride, ring, ctr, W, slot_stride, layer_off, smax);
    return cudaGetLastError();
}

cudaError_t launch_advance(long long *ctr, int *hdr, int W, int R, cudaStream_t stream) {
    advance_kernel<<<1, 32, 0, stream>>>(ctr, hdr, W, R);
    return cudaGetLastError();
}

}  // namespace dsv41_xmap
