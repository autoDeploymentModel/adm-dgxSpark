// One-shot RoCE all-gather kernel for GLM-5.3-Flash's two-Spark tensor parallelism (patches/0230).
//
// Adapted from b12x's RoCEnante all-gather (b12x/comm/roce/_allgather_cute.py and _cute_intrinsics.py,
// https://github.com/local-inference-lab/b12x, Copyright 2026 Luke Alonso and the b12x contributors, Apache
// License 2.0; see LICENSES/Apache-2.0.txt and THIRD_PARTY_NOTICES.md). Changes: rewritten from CuTe DSL into
// CUDA C++; only the dim-0 concatenation (NCCL's all-gather layout); any input/output alignment and any byte
// count (the send slot is padded to 16 bytes, only nbytes are copied out); a wall-clock timeout (%globaltimer)
// instead of a poll count; b12x PR #438's host-visible completion word and wrap-safe failure flag; the poison word
// read once per block (no divergent early exit around a barrier).
//
// Protocol (one op, sequence seq = epoch + 1, slot = seq & 1; see roce.cpp for the pinned region's layout):
//   1. every block stages its share of the input into the pinned send slot;
//   2. the last block to finish staging publishes the padded byte count and rings the doorbell (ctrl[0] = seq)
//      that the host proxy thread polls; the proxy RDMA-writes the slot to the peer, then a 4-byte seq flag on
//      the same reliable-connected queue pair (so the flag lands after the payload), striped over the HCAs;
//   3. one thread per (peer, HCA) spins on the peer's flag in this rank's pinned region with system-scope
//      acquire loads, until it reads seq or the timeout expires (then: error words + poison, fail-stop);
//   4. every block copies its share of every rank's shard into the output, rank order (the local shard from the
//      input, the peer's from the NIC-written receive slot with system-scope loads);
//   5. the last block to finish advances the device-resident epoch (so a replayed CUDA graph carries on with
//      the next sequence) and mirrors it into the host-visible completion word.
// Data are only moved, never combined: the gathered bytes equal NCCL's.
//
// patches/0350: a timed-out wait claims the failure record with a compare-and-swap on the device poison word (up
// to blocks x HCAs threads may time out; one writes, so the record is never torn), stores what it last read of the
// flag (CTRL_ERR_SEEN) and only then the failure word; the epoch is published only if no wait of this launch failed
// (the device poison, not the host word). The host's view of the same flag at that moment is taken by the proxy
// thread (roce_watch.h), which tells "arrived late" from "delivered but not seen".

// G14 (GLM53_TF_ROCE_FAST, off by default): gather_fast_kernel at the end of this file, the same protocol with a
// shorter critical path; launch_gather picks it. gather_kernel is unchanged but for the host trace ring's stamp.

#include <cuda_runtime.h>
#include <stdint.h>

#include "roce_common.h"

namespace tfroce {

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const void *p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u8(const uint8_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_relaxed_gpu(uint32_t *p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

// patches/0460 (``lean``): the release / acquire forms of the same orderings
__device__ __forceinline__ void st_release_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_sys(uint32_t *p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void trace_at(const GatherArgs &a, uint32_t seq, int k, uint64_t t) {
    if (a.trace != nullptr) {
        a.trace[static_cast<uint64_t>(seq & a.trace_mask) * 4u + static_cast<uint32_t>(k)] = t;
    }
}

__device__ __forceinline__ void fence_sc_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }

__device__ __forceinline__ uint64_t globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t atom_cas_gpu(uint32_t *p, uint32_t cmp, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(v) : "memory");
    return old;
}

// Spin until *flag == want (system scope, acquire). false after timeout_ns of wall-clock time without a match;
// ``seen``: the last value read (patches/0350: the failure record keeps it).
__device__ __noinline__ bool wait_flag(const uint32_t *flag, uint32_t want, uint64_t timeout_ns, uint32_t *seen) {
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0;
    while (true) {
        const uint32_t v = ld_acquire_sys(flag);
        if (v == want) {
            *seen = v;
            return true;
        }
        if ((++polls & 1023u) == 0u && globaltimer() - t0 > timeout_ns) {
            *seen = ld_acquire_sys(flag);          // one last look
            return *seen == want;
        }
    }
}

// dst[i] <- src[i] for i in [0, n), a grid-stride loop; vector width chosen from the alignment of both pointers and n.
// ``sys_src``: the source is NIC-written pinned memory, read with system-scope loads.
template <bool SysSrc>
__device__ __forceinline__ void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                           uint64_t stride) {
    const uint64_t a = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | n;
    if ((a & 15u) == 0u) {
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            uint4 v;
            if (SysSrc) {
                v = ld_relaxed_sys_v4(src + (i << 4));
            } else {
                v = reinterpret_cast<const uint4 *>(src)[i];
            }
            reinterpret_cast<uint4 *>(dst)[i] = v;
        }
    } else if ((a & 3u) == 0u) {
        const uint64_t words = n >> 2;
        for (uint64_t i = index; i < words; i += stride) {
            uint32_t v;
            if (SysSrc) {
                v = ld_relaxed_sys(reinterpret_cast<const uint32_t *>(src) + i);
            } else {
                v = reinterpret_cast<const uint32_t *>(src)[i];
            }
            reinterpret_cast<uint32_t *>(dst)[i] = v;
        }
    } else {
        for (uint64_t i = index; i < n; i += stride) {
            uint32_t v;
            if (SysSrc) {
                v = ld_relaxed_sys_u8(src + i);
            } else {
                v = src[i];
            }
            dst[i] = static_cast<uint8_t>(v);
        }
    }
}

__global__ void __launch_bounds__(1024) gather_kernel(GatherArgs a) {
    __shared__ uint32_t s_flag;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;
    uint32_t *ctrl = reinterpret_cast<uint32_t *>(a.ctrl_base);

    // A recorded timeout poisons the runtime: later launches do nothing (the host raises on its next check).
    // One read per block, so no thread of the block leaves before a barrier the others wait at.
    if (tid == 0) {
        s_flag = ld_relaxed_gpu(a.poison);
    }
    __syncthreads();
    if (s_flag != 0u) {
        return;
    }
    const uint32_t seq = ld_relaxed_gpu(a.epoch) + 1u;
    const uint64_t slot = seq & 1u;
    uint8_t *send = reinterpret_cast<uint8_t *>(a.send_base + slot * a.slot_bytes);
    const uint32_t padded = static_cast<uint32_t>((a.nbytes + 15u) & ~static_cast<uint64_t>(15u));
    if (blockIdx.x == 0 && tid == 0) {
        trace_at(a, seq, 0, globaltimer());               // patches/0460 (no-op without a trace ring)
    }

    // 1. stage this rank's shard into the pinned send slot
    copy_bytes<false>(send, a.in, a.nbytes, index, stride);
    __syncthreads();

    // 2. the last block to finish staging rings the proxy's doorbell (one system fence per block after the
    //    barrier orders the block's staging stores before its arrival)
    if (tid == 0) {
        if (a.lean) {
            // patches/0460: the same message-passing order with release / acquire instead of two sequentially
            // consistent system fences: a block's arrival is a release RMW (the barrier made the block's staging
            // stores precede it); the last arrival also acquires every earlier block's; the doorbell is a release
            // store, so the byte counts and every staged byte are visible to the proxy's acquire load of it. One
            // block (a 16 KiB shard): no arrival at all, one release store.
            const bool last = gdim == 1u || ((atom_add_acq_rel_sys(a.stage_ctr, 1u) + 1u) & (gdim - 1u)) == 0u;
            if (last) {
                st_relaxed_sys(ctrl + CTRL_NBYTES, padded);
                st_relaxed_sys(ctrl + CTRL_SLOT_NBYTES + slot, padded);
                st_release_sys(ctrl + CTRL_SEQ, seq);
                trace_at(a, seq, 1, globaltimer());
            }
        } else {
            fence_sc_sys();
            const uint32_t prior = atom_add_relaxed_gpu(a.stage_ctr, 1u);
            if (((prior + 1u) & (gdim - 1u)) == 0u) {
                st_relaxed_sys(ctrl + CTRL_NBYTES, padded);
                st_relaxed_sys(ctrl + CTRL_SLOT_NBYTES + slot, padded);
                fence_sc_sys();
                st_relaxed_sys(ctrl + CTRL_SEQ, seq);
                trace_at(a, seq, 1, globaltimer());
            }
        }
    }

    // 3. wait for every peer's per-HCA flag of this sequence (patches/0460: only the one HCA a small op used)
    const bool one = one_hca(padded, a.stripe_min, a.n_hca);
    const int used = one ? single_hca(seq, a.n_hca) : -1;
    if (tid < static_cast<uint32_t>(a.world * a.n_hca)) {
        const int peer = static_cast<int>(tid) / a.n_hca;
        const int hca = static_cast<int>(tid) - peer * a.n_hca;
        if (peer != a.rank && (used < 0 || hca == used)) {
            const uint32_t *flag = reinterpret_cast<const uint32_t *>(
                a.flag_base + ((static_cast<uint64_t>(peer) * a.slots + slot) * a.n_hca + hca) * a.flag_stride);
            uint32_t seen = 0u;
            if (!wait_flag(flag, seq, a.timeout_ns, &seen) && atom_cas_gpu(a.poison, 0u, 1u) == 0u) {
                // the first timed-out wait of the runtime writes the record; the failure word goes last, after a
                // system fence, so a host that sees it reads a whole record (roce_watch.h, Runtime.check)
                st_relaxed_sys(ctrl + CTRL_ERR_PEER, static_cast<uint32_t>(peer));
                st_relaxed_sys(ctrl + CTRL_ERR_HCA, static_cast<uint32_t>(hca));
                st_relaxed_sys(ctrl + CTRL_ERR_SEQ, seq);
                st_relaxed_sys(ctrl + CTRL_ERR_SEEN, seen);
                fence_sc_sys();
                st_relaxed_sys(ctrl + CTRL_FAILED, 1u);
                fence_sc_sys();
            }
            if (a.trace != nullptr && blockIdx.x == 0 && a.trace_host == 0u) {
                atomicMax(reinterpret_cast<unsigned long long *>(a.trace + static_cast<uint64_t>(seq & a.trace_mask) * 4u + 2u),
                          static_cast<unsigned long long>(globaltimer()));
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        s_flag = ld_relaxed_gpu(a.poison);
        if (a.trace != nullptr && a.trace_host != 0u && blockIdx.x == 0) {
            trace_at(a, seq, 2, globaltimer());     // G14: a host ring takes no atomics
        }
    }
    __syncthreads();

    // 4. every rank's shard, in rank order (a timed-out wait leaves the peer slot unreliable: nothing is copied)
    if (s_flag == 0u) {
        for (int src = 0; src < a.world; src++) {
            uint8_t *dst = a.out + static_cast<uint64_t>(src) * a.nbytes;
            if (src == a.rank) {
                copy_bytes<false>(dst, a.in, a.nbytes, index, stride);
            } else {
                const uint8_t *peer_slot = reinterpret_cast<const uint8_t *>(
                    a.recv_base + (static_cast<uint64_t>(src) * a.slots + slot) * a.slot_bytes);
                copy_bytes<true>(dst, peer_slot, a.nbytes, index, stride);
            }
        }
    }

    // 5. the last block to finish publishes the next epoch (not after a failure: later launches stay no-ops)
    if (a.lean) {
        // patches/0460: the next launch reads the epoch after this kernel ended (stream order), so the copy-out needs
        // no fence before it; the arrival is an acq_rel RMW so the last block sees every block's poison CAS
        __syncthreads();
        if (tid == 0) {
            const bool last = gdim == 1u || ((atom_add_acq_rel_gpu(a.tail_ctr, 1u) + 1u) & (gdim - 1u)) == 0u;
            if (last && ld_relaxed_gpu(a.poison) == 0u && ld_relaxed_sys(ctrl + CTRL_FAILED) == 0u) {
                st_release_gpu(a.epoch, seq);
                st_relaxed_sys(ctrl + CTRL_COMPLETED, seq);
            }
            if (last) {
                trace_at(a, seq, 3, globaltimer());
            }
        }
        return;
    }
    fence_sc_gpu();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prior = atom_add_relaxed_gpu(a.tail_ctr, 1u);
        if (((prior + 1u) & (gdim - 1u)) == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_gpu(a.poison) == 0u && ld_relaxed_sys(ctrl + CTRL_FAILED) == 0u) {
                st_release_gpu(a.epoch, seq);
                st_relaxed_sys(ctrl + CTRL_COMPLETED, seq);
            }
            trace_at(a, seq, 3, globaltimer());
        }
    }
}

// ---- G14: the fast path (GLM53_TF_ROCE_FAST=1) -------------------------------------------------------------------
// The same protocol as gather_kernel (stage -> byte counts -> release doorbell -> wait for the peers' flags -> copy
// out in rank order -> epoch), the same bytes in the same places; only what lies on one exchange's critical path is
// shorter (measured by the development tree's (unpublished) G14 comm window):
//   a. the prologue reads the poison word and the epoch in ONE round trip (tid 0, both loads in flight) instead of a
//      poison read, a barrier, then the epoch;
//   b. patches/0460's lean order (release / acquire forms, no fence.sc.sys), always;
//   c. the LOCAL shard is copied into ``out`` right after the doorbell, while the peer's payload is on the wire,
//      instead of after the wait (``out`` is written only by this kernel; the bytes are the input's either way);
//   d. a block copies the peer's shard if ITS OWN waits saw the sequence (a shared word), instead of re-reading the
//      global poison word after the wait: data a block's acquire load observed are the op's data. A timed-out wait
//      still records the failure (CAS on the poison, the record, the failure word) and its block copies nothing; the
//      epoch is published only if no block failed (as before), so the runtime is poisoned all the same;
//   e. ``pollers`` threads (each in its own warp, start-staggered by ``stagger_ns``) poll each flag: the flag is seen
//      a fraction of a host round trip sooner (one poller: a full round trip on average); the first to see it stops
//      the others through a shared word;
//   f. the tail publishes the epoch without a system-scope load of the host's failure word (only kernels write it,
//      and they set the device poison first); one block (shards up to 16 KiB at 512 threads): no tail atomic either;
//   g. every copy issues a thread's two loads before its stores (copy_bytes2): the peer slot costs one host round
//      trip, not two in a row.
// Exactness: the kernel moves bytes and never combines them, so ``out`` holds exactly gather_kernel's bytes.

// copy_bytes with the loads of two grid strides issued before their stores (16-byte aligned case; else copy_bytes).
// b12x's grid gives a thread ~2 packs, so a thread's whole share costs ONE load round trip instead of two in a row:
// G14a's trace (1-row windows, 10 KiB, one block of 512 threads, 640 packs) put the classic copy-out at 4-6.6 us, i.e.
// about two host round trips for the peer slot plus the tail's. The bytes and their places are copy_bytes'.
template <bool SysSrc>
__device__ __forceinline__ void copy_bytes2(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                            uint64_t stride) {
    const uint64_t a = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | n;
    if ((a & 15u) != 0u) {
        copy_bytes<SysSrc>(dst, src, n, index, stride);
        return;
    }
    const uint64_t packs = n >> 4;
    for (uint64_t i = index; i < packs; i += 2u * stride) {
        const uint64_t j = i + stride;
        uint4 v0, v1 = make_uint4(0u, 0u, 0u, 0u);
        if (SysSrc) {
            v0 = ld_relaxed_sys_v4(src + (i << 4));
            if (j < packs) {
                v1 = ld_relaxed_sys_v4(src + (j << 4));
            }
        } else {
            v0 = reinterpret_cast<const uint4 *>(src)[i];
            if (j < packs) {
                v1 = reinterpret_cast<const uint4 *>(src)[j];
            }
        }
        reinterpret_cast<uint4 *>(dst)[i] = v0;
        if (j < packs) {
            reinterpret_cast<uint4 *>(dst)[j] = v1;
        }
    }
}

// Spin until *flag == want or another poller of this block saw it (``done``). false after timeout_ns.
__device__ __noinline__ bool wait_flag_shared(const uint32_t *flag, uint32_t want, uint64_t timeout_ns, uint32_t *seen,
                                              volatile uint32_t *done) {
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0;
    while (true) {
        const uint32_t v = ld_acquire_sys(flag);
        if (v == want) {
            *done = 1u;
            *seen = v;
            return true;
        }
        if (*done != 0u) {                      // another poller's acquire saw it; the barrier after the wait orders
            *seen = want;                       // this block's reads of the payload after that acquire
            return true;
        }
        if ((++polls & 1023u) == 0u && globaltimer() - t0 > timeout_ns) {
            *seen = ld_acquire_sys(flag);       // one last look
            if (*seen == want) {
                *done = 1u;
                return true;
            }
            return *done != 0u;
        }
    }
}

__global__ void __launch_bounds__(1024) gather_fast_kernel(GatherArgs a) {
    __shared__ uint32_t s_head[2];              // poison, epoch
    __shared__ uint32_t s_bad;                  // a wait of this block timed out
    __shared__ uint32_t s_done[MAX_WAITERS];    // per (peer, HCA): some poller saw the flag
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;
    uint32_t *ctrl = reinterpret_cast<uint32_t *>(a.ctrl_base);

    // a. both words in one round trip
    if (tid == 0) {
        const uint32_t p = ld_relaxed_gpu(a.poison);
        const uint32_t e = ld_relaxed_gpu(a.epoch);
        s_head[0] = p;
        s_head[1] = e;
        s_bad = 0u;
    }
    if (tid < static_cast<uint32_t>(MAX_WAITERS)) {
        s_done[tid] = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) {
        return;
    }
    const uint32_t seq = s_head[1] + 1u;
    const uint64_t slot = seq & 1u;
    uint8_t *send = reinterpret_cast<uint8_t *>(a.send_base + slot * a.slot_bytes);
    const uint32_t padded = static_cast<uint32_t>((a.nbytes + 15u) & ~static_cast<uint64_t>(15u));
    if (blockIdx.x == 0 && tid == 0) {
        trace_at(a, seq, 0, globaltimer());
    }

    // 1. stage this rank's shard into the pinned send slot
    copy_bytes2<false>(send, a.in, a.nbytes, index, stride);
    __syncthreads();

    // 2. b. the lean doorbell (gather_kernel's ``lean`` branch, verbatim)
    if (tid == 0) {
        const bool last = gdim == 1u || ((atom_add_acq_rel_sys(a.stage_ctr, 1u) + 1u) & (gdim - 1u)) == 0u;
        if (last) {
            st_relaxed_sys(ctrl + CTRL_NBYTES, padded);
            st_relaxed_sys(ctrl + CTRL_SLOT_NBYTES + slot, padded);
            st_release_sys(ctrl + CTRL_SEQ, seq);
            trace_at(a, seq, 1, globaltimer());
        }
    }

    // c. the local shard while the peer's payload travels
    copy_bytes2<false>(a.out + static_cast<uint64_t>(a.rank) * a.nbytes, a.in, a.nbytes, index, stride);

    // 3. e. wait: poller k of (peer, HCA) w is thread 32 k + w (its own warp, so the staggered loads really interleave)
    const bool one = one_hca(padded, a.stripe_min, a.n_hca);
    const int used = one ? single_hca(seq, a.n_hca) : -1;
    const uint32_t lane = tid & 31u;
    const uint32_t k = tid >> 5;
    if (lane < static_cast<uint32_t>(a.world * a.n_hca) && k < a.pollers) {
        const int peer = static_cast<int>(lane) / a.n_hca;
        const int hca = static_cast<int>(lane) - peer * a.n_hca;
        if (peer != a.rank && (used < 0 || hca == used)) {
            const uint32_t *flag = reinterpret_cast<const uint32_t *>(
                a.flag_base + ((static_cast<uint64_t>(peer) * a.slots + slot) * a.n_hca + hca) * a.flag_stride);
            if (k > 0u && a.stagger_ns != 0u) {
                __nanosleep(k * a.stagger_ns);
            }
            uint32_t seen = 0u;
            if (!wait_flag_shared(flag, seq, a.timeout_ns, &seen, &s_done[lane])) {
                s_bad = 1u;
                if (atom_cas_gpu(a.poison, 0u, 1u) == 0u) {     // gather_kernel's failure record, unchanged
                    st_relaxed_sys(ctrl + CTRL_ERR_PEER, static_cast<uint32_t>(peer));
                    st_relaxed_sys(ctrl + CTRL_ERR_HCA, static_cast<uint32_t>(hca));
                    st_relaxed_sys(ctrl + CTRL_ERR_SEQ, seq);
                    st_relaxed_sys(ctrl + CTRL_ERR_SEEN, seen);
                    fence_sc_sys();
                    st_relaxed_sys(ctrl + CTRL_FAILED, 1u);
                    fence_sc_sys();
                }
            }
        }
    }
    __syncthreads();
    if (a.trace != nullptr && blockIdx.x == 0 && tid == 0) {
        trace_at(a, seq, 2, globaltimer());     // block 0's waits all returned
    }

    // 4. d. every peer's shard, gated by this block's own waits
    if (s_bad == 0u) {
        for (int src = 0; src < a.world; src++) {
            if (src == a.rank) {
                continue;
            }
            const uint8_t *peer_slot = reinterpret_cast<const uint8_t *>(
                a.recv_base + (static_cast<uint64_t>(src) * a.slots + slot) * a.slot_bytes);
            copy_bytes2<true>(a.out + static_cast<uint64_t>(src) * a.nbytes, peer_slot, a.nbytes, index, stride);
        }
    }

    // 5. f. the epoch (lean; no host word read). One block: its own waits decide (no other block can fail).
    __syncthreads();
    if (tid == 0) {
        bool ok;
        bool last;
        if (gdim == 1u) {
            last = true;
            ok = s_bad == 0u;
        } else {
            last = ((atom_add_acq_rel_gpu(a.tail_ctr, 1u) + 1u) & (gdim - 1u)) == 0u;
            ok = last && ld_relaxed_gpu(a.poison) == 0u;
        }
        if (last && ok) {
            st_release_gpu(a.epoch, seq);
            st_relaxed_sys(ctrl + CTRL_COMPLETED, seq);
        }
        if (last) {
            trace_at(a, seq, 3, globaltimer());
        }
    }
}

cudaError_t launch_gather(const GatherArgs &args, int grid, int threads, cudaStream_t stream) {
    if (args.fast != 0u) {
        gather_fast_kernel<<<grid, threads, 0, stream>>>(args);
    } else {
        gather_kernel<<<grid, threads, 0, stream>>>(args);
    }
    return cudaGetLastError();
}

}  // namespace tfroce
