// patches/0440 (GLM53_TF_DEC_EXPERTS=1): GLM-5.3-Flash's EXL3 routed experts for decode / verify / MTP windows as two
// persistent streaming kernels with exl3.cu's bits.
//
//   rot_in    exl3.cu's rot_in_kernel (launched from exl3.cu, unchanged)
//   gateup    every (member tile, expert, gate|up, K split, column block) work item of exl3.cu's grouped_kernel, run by
//             a persistent grid (one CTA an SM slot, items striped over the CTAs), then per (expert, 128-column
//             Hadamard block) the last of its items runs exl3.cu's gateup_epilogue (-> Xd)
//   down      the same for the down trellis and down_epilogue (-> Y)
//
// What is kept, per output element (so the bits are exl3.cu's for every row count):
//   - the work item: 16 member rows of one expert times W_q over one K split for NT column tiles; warp w of the CTA
//     runs k tiles [split * KT/SK + w * PW, + PW) (PW = KT / (SK * W)), in order, one mma.m16n8k16 per (k tile, n8
//     half) into accumulators that start at +0.0 -- member_tiles<NT, W, 1>'s chain, decode_tile / mma16816 verbatim;
//   - the warps' partial sums added in warp order 0, 1, 2, 3 (s = acc_0; s += acc_1; ...) and stored to
//     Z[mat][split][row][n] for live member rows only;
//   - the epilogues' code (exl3_dec.cu's copies of exl3.cu's gateup / down epilogue bodies: the splits summed in
//     order from 0.f, the same Hadamard transforms and roundings), run once per (member row, Hadamard block).
//   NT, the stage count and the CTA count place work; W and SK (exl3_mm.GATEUP_CFG / DOWN_CFG) define the sums.
//
// What changes (data movement and scheduling only):
//   - persistent CTAs: grid = SMs x resident CTAs an SM, item i runs on CTA i mod grid, so there is one launch ramp
//     and one tail a matrix instead of one a program, and no program is launched empty (dead items are skipped by
//     index, never loaded);
//   - every warp owns a ring of STAGES shared-memory slots and keeps STAGES - 1 k steps of its trellis words (NT x
//     128 B, 16-byte cp.async) and member-row fragments (32 B a live row) in flight, across item boundaries: the next
//     item's first k tiles are already landing while this item's partial sums are reduced;
//   - the member rows' A fragments come from the ring (only live rows are copied: a dead row's mma row is never
//     stored, and mma rows are independent), read with a swizzle that makes the four 32-bit reads conflict-free;
//   - the epilogue of an (expert, Hadamard block) runs in the CTA whose item completes it (a ticket after a fence,
//     as exl3_dec.cu), so the separate epilogue launches go away. Which CTA runs it is scheduling; what it adds is
//     fixed. The counters are left at zero.
//   - optional programmatic dependent launch (pdl): each CTA prefetches its first item's trellis words into L2, then
//     waits (griddepcontrol.wait). Before the wait it issues L2 prefetches only (their addresses come from a
//     speculative read of the grouping; nothing read before the wait is kept), so no ordering among the kernels it
//     follows is assumed. The grouping (uids / ucount / members) is read with ld.global.cg (L2, never a stale L1
//     line), X / Xd with cp.async.cg.
//
// The shared device code (codebook, tile decode, mma, Hadamard transform, epilogue arithmetic) is exl3.cu's, copied
// character for character inside the same build flags (-O3), so the compiler sees the same expressions.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr int W = 4;                                 // warps a CTA == exl3_mm's warps an item (the K ranges)

// ---- exl3.cu, verbatim -------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mcg2(uint32_t s0, uint32_t s1) {
    uint32_t x0 = s0 * 0xCBAC1FEDu;
    uint32_t x1 = s1 * 0xCBAC1FEDu;
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t lo = __byte_perm(x0, x1, 0x5410);
    uint32_t hi = __byte_perm(x0, x1, 0x7632);
    half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void decode_tile(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t p = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
    uint32_t s = __funnelshift_r(w, p, 20);
    b0[0] = mcg2((s >> 8) & 0xffffu, (s >> 4) & 0xffffu);
    b0[1] = mcg2(s & 0xffffu, w >> 16);
    b1[0] = mcg2((w >> 12) & 0xffffu, (w >> 8) & 0xffffu);
    b1[1] = mcg2((w >> 4) & 0xffffu, w & 0xffffu);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// ---- exl3_dec.cu, verbatim (exl3.cu's epilogue bodies for one member row and Hadamard block; Z through L2) --------
__device__ __forceinline__ void gateup_epilogue(const float* __restrict__ Z, int e, const half* __restrict__ svh_g,
                                                const half* __restrict__ svh_u, const half* __restrict__ suh_d,
                                                half* __restrict__ xd, int p, int blk, int lane, int P, int N, int SK,
                                                float limit) {
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < SK; ++s) {
            sg += __ldcg(&Z[((size_t)(0 * SK + s) * P + p) * N + n + j]);
            su += __ldcg(&Z[((size_t)(1 * SK + s) * P + p) * N + n + j]);
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
        float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])), -limit), limit);
        float act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
    }
    fwht128(v, lane);
    half* o = xd + (size_t)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

__device__ __forceinline__ void down_epilogue(const float* __restrict__ Z, int e, const half* __restrict__ svh_d,
                                              float* __restrict__ y, int p, int blk, int lane, int P, int D, int SK) {
    const int n = blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int k = 0; k < SK; ++k) s += __ldcg(&Z[((size_t)k * P + p) * D + n + j]);
        v[j] = s;
    }
    fwht128(v, lane);
    float* o = y + (size_t)p * D + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
}

// ---- data movement -----------------------------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void l2_prefetch(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// The A slot of a stage: 16 member rows x 16 fp16 (k) = 512 B; row r's two 16-byte halves are stored swapped when
// bit 2 of r is set, so the four fragment reads of a warp (rows g and g + 8, halves 0 and 1) hit 32 distinct banks.
__device__ __forceinline__ int a_word(int row, int half_, int t) { return row * 8 + ((half_ ^ ((row >> 2) & 1)) << 2) + t; }

struct Launch {
    const half* X0;
    const half* X1;
    const uint32_t* T0;
    const uint32_t* T1;
    const int* uids;
    const int* ucount;
    const int* members;
    float* Z;
    int K, N, P, SK, maxm, slots, E, mats;
    const half* sv0;
    const half* sv1;
    const half* su_next;
    half* xd;
    float* y;
    int* cnt;
    float limit;
};

// One work item (the same for every lane of every warp of the CTA): member tile mt of distinct expert u, matrix mat,
// K split `split`, column block nb (NT column tiles from nb * NT).
struct Item {
    int u, e, mt, mat, split, nb;
    int row;       // lanes 0-15: Z / X row (row * slots + slot) of member mt * 16 + lane, -1 past the members
    int live;      // member rows in the tile (they come first)
};

// The launch's items, the same walk in every warp of every CTA. Pairs (member tile, expert): first (0, u) for every
// routed expert u < nexp (a listed expert has at least one member), then the live (mt >= 1, u) pairs of experts with
// more than 16 members (``extra``, built once a CTA from the members table; windows of <= 16 rows have none). Items
// are numbered pair first, then (mat, split), then column block, so CTAs that run at the same time read neighbouring
// 512-byte runs of the same trellis rows and the same member rows. Item i runs on CTA i mod grid.
struct Walk {
    int nexp;      // routed experts in the window (the shared expert, id E, excluded)
    int ipe;       // items a pair: mats * SK * column blocks
    int NB;        // column blocks
    int n_items;
    const unsigned short* extra;   // (mt << 10) | u of the live pairs past member tile 0
};

constexpr int MAX_EXTRA = 1024;    // live (mt >= 1, expert) pairs a launch can list (host: (MT - 1) * maxu)

__device__ __forceinline__ void item_at(const Launch& L, const Walk& wk, int it, int lane, Item& I) {
    const int pi = it / wk.ipe;
    int r = it - pi * wk.ipe;
    if (pi < wk.nexp) {
        I.mt = 0;
        I.u = pi;
    } else {
        const int x = wk.extra[pi - wk.nexp];
        I.mt = x >> 10;
        I.u = x & 1023;
    }
    const int ms = r / wk.NB;
    I.nb = r - ms * wk.NB;
    I.mat = ms / L.SK;
    I.split = ms - I.mat * L.SK;
    I.e = __ldcg(L.uids + I.u);
    const int m = I.mt * 16 + lane;
    const int code = (lane < 16 && m < L.maxm) ? __ldcg(L.members + (size_t)I.u * L.maxm + m) : -1;
    I.row = code >= 0 ? (code >> 5) * L.slots + (code & 31) : -1;
    I.live = __popc(__ballot_sync(0xffffffffu, I.row >= 0) & 0xffffu);
}

// The loader's cursor: which (item, k step) the next stage it fills belongs to.
struct Cursor {
    int it;        // item index (>= n_items: past the end, stages are committed empty)
    int step;      // k step within the item, 0 .. PW - 1
    Item I;
    const uint32_t* tile;   // this warp's first trellis word of the item's k range and column block
    const half* x;          // this lane's member row (lane >> 1) of X, at the warp's first k of the item, or null
};

template <int NT>
__device__ __forceinline__ void cursor_set(const Launch& L, Cursor& c, int warp, int lane, int PW) {
    const int KT = L.K >> 4, NTILES = L.N >> 4;
    const int kt0 = c.I.split * (KT / L.SK) + warp * PW;
    const uint32_t* T = c.I.mat ? L.T1 : L.T0;
    c.tile = T + (((size_t)c.I.e * KT + kt0) * NTILES + (size_t)c.I.nb * NT) * 32;
    const half* X = c.I.mat ? L.X1 : L.X0;
    const int r = __shfl_sync(0xffffffffu, c.I.row, lane >> 1);
    c.x = r >= 0 ? X + (size_t)r * L.K + kt0 * 16 + (lane & 1) * 8 : nullptr;
}

// Fill ring slot `slot` with the cursor's k step: NT trellis tiles (NT x 8 16-byte chunks) and the live member rows'
// 16 k values (two 16-byte chunks a row), then advance the cursor. One commit group per call, empty past the end.
template <int NT>
__device__ __forceinline__ void load_stage(const Launch& L, const Walk& wk, Cursor& c, uint32_t* words,
                                           uint32_t* aslot, int warp, int lane, int PW, int stride) {
    if (c.it < wk.n_items) {
        const size_t kstep = (size_t)(L.N >> 4) * 32 * c.step;          // words from the item's first k tile
#pragma unroll
        for (int q = lane; q < NT * 8; q += 32) cp_async16(words + q * 4, c.tile + kstep + q * 4);
        if (c.x != nullptr) {
            const int row = lane >> 1, h = lane & 1;
            cp_async16(aslot + a_word(row, h, 0), c.x + c.step * 16);
        }
        if (++c.step == PW) {
            c.step = 0;
            c.it += stride;
            if (c.it < wk.n_items) {
                item_at(L, wk, c.it, lane, c.I);
                cursor_set<NT>(L, c, warp, lane, PW);
            }
        }
    }
    cp_commit();
}

// exl3.cu's Z store for one item, reduced over the warps in order: warp w > 0 parks its partial sums in red[w - 1],
// warp 0 adds them to its own (s = acc_0; s += acc_1; s += acc_2; s += acc_3) and stores the live rows.
template <int NT>
__device__ __forceinline__ void reduce_store(const Launch& L, const Item& I, float (&acc)[NT][2][4],
                                             float (*red)[16][NT * 16], int warp, int lane) {
    const int g = lane >> 2, t = lane & 3;
    const bool lo = g < I.live, hi = g + 8 < I.live;
    if (warp > 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                if (lo) *reinterpret_cast<float2*>(&red[warp - 1][g][col]) = make_float2(acc[i][h][0], acc[i][h][1]);
                if (hi) *reinterpret_cast<float2*>(&red[warp - 1][g + 8][col]) = make_float2(acc[i][h][2], acc[i][h][3]);
            }
    }
    __syncthreads();
    if (warp == 0) {
        const int r0 = __shfl_sync(0xffffffffu, I.row, g), r1 = __shfl_sync(0xffffffffu, I.row, g + 8);
        float* Zb = L.Z + ((size_t)I.mat * L.SK + I.split) * L.P * L.N + (size_t)I.nb * NT * 16;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                if (lo) {
                    float s0 = acc[i][h][0], s1 = acc[i][h][1];
#pragma unroll
                    for (int w = 0; w < W - 1; ++w) {
                        s0 += red[w][g][col];
                        s1 += red[w][g][col + 1];
                    }
                    *reinterpret_cast<float2*>(Zb + (size_t)r0 * L.N + col) = make_float2(s0, s1);
                }
                if (hi) {
                    float s2 = acc[i][h][2], s3 = acc[i][h][3];
#pragma unroll
                    for (int w = 0; w < W - 1; ++w) {
                        s2 += red[w][g + 8][col];
                        s3 += red[w][g + 8][col + 1];
                    }
                    *reinterpret_cast<float2*>(Zb + (size_t)r1 * L.N + col) = make_float2(s2, s3);
                }
            }
    }
}

// After an item's Z rows are stored: a ticket on (member tile, expert, Hadamard block); the last of the block's
// mats * SK * (128 / (16 NT)) items runs the block's epilogue for the tile's live rows, one warp a row.
template <int NT, int MODE>
__device__ __forceinline__ void finish(const Launch& L, const Item& I, int nexp, int* flag, int warp, int lane) {
    constexpr int PER_HB = 128 / (NT * 16);
    const int hb = I.nb / PER_HB;
    const int expected = L.mats * L.SK * PER_HB;
    const int ci = (I.mt * nexp + I.u) * (L.N / 128) + hb;
    __threadfence();                                      // warp 0's Z rows, visible device-wide (and to the CTA's
    __syncthreads();                                      // L2 reads below)
    if (expected > 1) {
        if (threadIdx.x == 0) {
            const int prev = atomicAdd(L.cnt + ci, 1);
            *flag = prev == expected - 1;
            if (*flag) L.cnt[ci] = 0;                     // every item of the block has arrived
        }
        __syncthreads();
        if (!*flag) return;
        __threadfence();
    }
    for (int m = warp; m < I.live; m += W) {
        const int p = __shfl_sync(0xffffffffu, I.row, m);
        if (MODE == 0) gateup_epilogue(L.Z, I.e, L.sv0, L.sv1, L.su_next, L.xd, p, hb, lane, L.P, L.N, L.SK, L.limit);
        else down_epilogue(L.Z, I.e, L.sv0, L.y, p, hb, lane, L.P, L.N, L.SK);
    }
}

// Persistent grid. MODE 0: gate and up (mats = 2) -> Xd; MODE 1: down (mats = 1) -> Y. PROBE (timing only, wrong
// results): 1 = no trellis decode (the raw words go to the mma), 2 = no mma (decode only, a dependent xor keeps it).
template <int NT, int STAGES, int MODE, int PROBE>
__global__ void __launch_bounds__(W * 32, 3) stream_kernel(Launch L, int pdl) {
    extern __shared__ __align__(16) uint32_t smem[];
    constexpr int SLOT = NT * 32 + 128;                   // words a ring slot: NT tiles + the 512-byte A block
    uint32_t* ring = smem + (threadIdx.x >> 5) * STAGES * SLOT;
    float (*red)[16][NT * 16] = reinterpret_cast<float (*)[16][NT * 16]>(smem + W * STAGES * SLOT);
    __shared__ int flag;
    __shared__ int n_extra;
    __shared__ unsigned short extra[MAX_EXTRA];

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = L.K >> 4;
    const int PW = KT / (L.SK * W);
    const int stride = gridDim.x;

    Walk wk;
    wk.NB = L.N / (16 * NT);
    wk.ipe = L.mats * L.SK * wk.NB;
    wk.extra = extra;
    Cursor c;
    c.step = 0;
    c.it = blockIdx.x;
    if (pdl) {
        // Speculative, before the wait: this CTA's first item's trellis words into L2, located from the grouping as
        // it reads now. Nothing else is read before griddepcontrol.wait, and nothing computed here is kept (a
        // stale read only wastes a prefetch), so no ordering between the kernels this one follows is assumed.
        wk.nexp = __ldcg(L.ucount);
        if (wk.nexp > 0 && wk.nexp <= L.E + 1 && __ldcg(L.uids + wk.nexp - 1) >= L.E) --wk.nexp;
        if (wk.nexp > 0 && wk.nexp <= L.E && c.it < wk.nexp * wk.ipe) {
            item_at(L, wk, c.it, lane, c.I);
            if (c.I.e >= 0 && c.I.e < L.E) {
                cursor_set<NT>(L, c, warp, lane, PW);
                const size_t kstep = (size_t)(L.N >> 4) * 32;
                for (int q = lane; q < PW * NT; q += 32) l2_prefetch(c.tile + (size_t)(q / NT) * kstep + (q % NT) * 32);
            }
        }
        pdl_wait();                                       // every earlier kernel's writes are visible from here
        pdl_launch_dependents();
    }

    // The walk, from the grouping kernel's uids / ucount / members.
    wk.nexp = __ldcg(L.ucount);
    if (wk.nexp > 0 && __ldcg(L.uids + wk.nexp - 1) >= L.E) --wk.nexp;   // the shared expert: last, not EXL3
    const int MT = (L.maxm + 15) / 16;
    if (MT > 1) {                                         // live member tiles past the first (windows of > 16 rows)
        const int cand = (MT - 1) * wk.nexp;
        unsigned char* live = reinterpret_cast<unsigned char*>(red);     // red is free until the first item ends
        for (int j = threadIdx.x; j < cand; j += W * 32) {
            const int mt = 1 + j / wk.nexp, u = j - (mt - 1) * wk.nexp;
            live[j] = __ldcg(L.members + (size_t)u * L.maxm + mt * 16) >= 0;
        }
        __syncthreads();
        if (warp == 0) {
            int n = 0;
            for (int j0 = 0; j0 < cand; j0 += 32) {
                const int j = j0 + lane;
                const bool on = j < cand && live[j];
                const unsigned b = __ballot_sync(0xffffffffu, on);
                const int pos = n + __popc(b & ((1u << lane) - 1u));
                if (on && pos < MAX_EXTRA) {
                    const int mt = 1 + j / wk.nexp, u = j - (mt - 1) * wk.nexp;
                    extra[pos] = (unsigned short)((mt << 10) | u);
                }
                n += __popc(b);
            }
            if (lane == 0) n_extra = n < MAX_EXTRA ? n : MAX_EXTRA;
        }
        __syncthreads();
        wk.n_items = (wk.nexp + n_extra) * wk.ipe;
    } else {
        wk.n_items = wk.nexp * wk.ipe;
    }
    if (c.it >= wk.n_items) return;                       // the whole CTA agrees (the same walk)
    item_at(L, wk, c.it, lane, c.I);
    cursor_set<NT>(L, c, warp, lane, PW);

    Item I = c.I;                                         // the compute side's item
    int it = c.it;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
        load_stage<NT>(L, wk, c, ring + s * SLOT, ring + s * SLOT + NT * 32, warp, lane, PW, stride);

    float acc[NT][2][4];
    int slot = 0;
    while (true) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[i][h][k] = 0.f;

        for (int step = 0; step < PW; ++step) {
            cp_wait<STAGES - 2>();                        // this warp's copies of the slot have landed
            __syncwarp();                                 // ... for every lane; and the slot refilled next is consumed
            {
                const int fill = slot == 0 ? STAGES - 1 : slot - 1;
                load_stage<NT>(L, wk, c, ring + fill * SLOT, ring + fill * SLOT + NT * 32, warp, lane, PW, stride);
            }
            const uint32_t* words = ring + slot * SLOT;
            const uint32_t* as = words + NT * 32;
            uint32_t a[4];
            a[0] = as[a_word(g, 0, t)];
            a[1] = as[a_word(g + 8, 0, t)];
            a[2] = as[a_word(g, 1, t)];
            a[3] = as[a_word(g + 8, 1, t)];
            uint32_t wv[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) wv[i] = words[i * 32 + lane];
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t b0[2], b1[2];
                if (PROBE == 1) {
                    b0[0] = wv[i]; b0[1] = wv[i] ^ 1u; b1[0] = wv[i] ^ 2u; b1[1] = wv[i] ^ 3u;
                } else {
                    decode_tile(wv[i], lane, b0, b1);
                }
                if (PROBE == 2) {
                    acc[i][0][0] = __uint_as_float(__float_as_uint(acc[i][0][0]) ^ b0[0] ^ b0[1] ^ a[0]);
                    acc[i][1][0] = __uint_as_float(__float_as_uint(acc[i][1][0]) ^ b1[0] ^ b1[1] ^ a[1]);
                } else {
                    mma16816(acc[i][0], a, b0);
                    mma16816(acc[i][1], a, b1);
                }
            }
            slot = slot == STAGES - 1 ? 0 : slot + 1;
        }

        const int next = it + stride;                     // the next item's rows, fetched under the reduction
        Item nI;
        if (next < wk.n_items) item_at(L, wk, next, lane, nI);
        reduce_store<NT>(L, I, acc, red, warp, lane);
        finish<NT, MODE>(L, I, wk.nexp, &flag, warp, lane);
        __syncthreads();                                  // red and flag are reused by the next item
        if (next >= wk.n_items) break;
        it = next;
        I = nI;
    }
    cp_wait<0>();
}

template <int NT, int STAGES>
constexpr int smem_bytes() {
    return (W * STAGES * (NT * 32 + 128) + (W - 1) * 16 * NT * 16) * 4;
}

int sm_count() {
    static int n = 0;
    if (n == 0) {
        int dev = 0;
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    }
    return n;
}

template <int NT, int STAGES, int MODE, int PROBE>
void run(const Launch& L, int max_items, int ctas, bool pdl) {
    auto kernel = stream_kernel<NT, STAGES, MODE, PROBE>;
    constexpr int SMEM = smem_bytes<NT, STAGES>();
    static int per_sm = -1;                               // resident CTAs an SM (once per instantiation)
    if (per_sm < 0) {
        if (SMEM > 48 * 1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, W * 32, SMEM));
        TORCH_CHECK(per_sm > 0, "exl3_stream: the kernel does not fit an SM");
    }
    int grid = sm_count() * per_sm;
    if (ctas > 0 && ctas < grid) grid = ctas;
    if (grid > max_items) grid = max_items;
    if (grid < 1) grid = 1;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(W * 32);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, L, (int)pdl));
}

template <int MODE>
void dispatch(const Launch& L, int max_items, int nt, int stages, int ctas, bool pdl, int probe) {
#define RUN(NT_, S_, P_) run<NT_, S_, MODE, P_>(L, max_items, ctas, pdl)
    if (probe == 0) {
        if (nt == 4 && stages == 4) RUN(4, 4, 0);
        else if (nt == 4 && stages == 6) RUN(4, 6, 0);
        else if (nt == 2 && stages == 4) RUN(2, 4, 0);
        else if (nt == 2 && stages == 6) RUN(2, 6, 0);
        else if (nt == 2 && stages == 8) RUN(2, 8, 0);
        else if (nt == 8 && stages == 3) RUN(8, 3, 0);
        else if (nt == 8 && stages == 4) RUN(8, 4, 0);
        else TORCH_CHECK(false, "exl3_stream: unsupported (column tiles, stages) = (", nt, ", ", stages, ")");
    } else {
        TORCH_CHECK(nt == 4 && stages == 4, "exl3_stream: probes run at (4, 4) only");
        if (probe == 1) RUN(4, 4, 1);
        else if (probe == 2) RUN(4, 4, 2);
        else TORCH_CHECK(false, "exl3_stream: probe 0-2");
    }
#undef RUN
}

}  // namespace

// The largest item count the launch can see (every distinct-expert slot live, every member tile present): the grid
// never exceeds it.
static int max_items(int64_t maxu, int64_t maxm, int64_t mats, int64_t SK, int64_t N, int64_t nt) {
    const int64_t n = ((maxm + 15) / 16) * maxu * mats * SK * (N / (16 * nt));
    return (int)std::min<int64_t>(n, 1 << 30);
}

void exl3_stream_gateup_cuda(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                             const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members,
                             at::Tensor& Z, const at::Tensor& svh_g, const at::Tensor& svh_u,
                             const at::Tensor& suh_d, at::Tensor& xd, at::Tensor& cnt, int64_t K, int64_t N,
                             int64_t P, int64_t SK, int64_t slots, int64_t nt, int64_t stages, int64_t ctas,
                             double limit, bool pdl, int64_t probe) {
    TORCH_CHECK(K % (16 * SK * W) == 0 && N % 128 == 0 && N % (16 * nt) == 0, "K and N must split evenly");
    Launch L{reinterpret_cast<const half*>(XG.data_ptr()), reinterpret_cast<const half*>(XU.data_ptr()),
             reinterpret_cast<const uint32_t*>(TG.data_ptr()), reinterpret_cast<const uint32_t*>(TU.data_ptr()),
             uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(), Z.data_ptr<float>(),
             (int)K, (int)N, (int)P, (int)SK, (int)members.size(1), (int)slots, (int)TG.size(0), 2,
             reinterpret_cast<const half*>(svh_g.data_ptr()), reinterpret_cast<const half*>(svh_u.data_ptr()),
             reinterpret_cast<const half*>(suh_d.data_ptr()), reinterpret_cast<half*>(xd.data_ptr()), nullptr,
             cnt.data_ptr<int>(), (float)limit};
    dispatch<0>(L, max_items(uids.size(0), members.size(1), 2, SK, N, nt), (int)nt, (int)stages, (int)ctas, pdl,
                (int)probe);
}

void exl3_stream_down_cuda(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
                           const at::Tensor& members, at::Tensor& Z, const at::Tensor& svh_d, at::Tensor& y,
                           at::Tensor& cnt, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt,
                           int64_t stages, int64_t ctas, bool pdl, int64_t probe) {
    TORCH_CHECK(K % (16 * SK * W) == 0 && N % 128 == 0 && N % (16 * nt) == 0, "K and N must split evenly");
    Launch L{reinterpret_cast<const half*>(XD.data_ptr()), reinterpret_cast<const half*>(XD.data_ptr()),
             reinterpret_cast<const uint32_t*>(TD.data_ptr()), reinterpret_cast<const uint32_t*>(TD.data_ptr()),
             uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(), Z.data_ptr<float>(),
             (int)K, (int)N, (int)P, (int)SK, (int)members.size(1), (int)slots, (int)TD.size(0), 1,
             reinterpret_cast<const half*>(svh_d.data_ptr()), nullptr, nullptr, nullptr, y.data_ptr<float>(),
             cnt.data_ptr<int>(), 0.f};
    dispatch<1>(L, max_items(uids.size(0), members.size(1), 1, SK, N, nt), (int)nt, (int)stages, (int)ctas, pdl,
                (int)probe);
}
