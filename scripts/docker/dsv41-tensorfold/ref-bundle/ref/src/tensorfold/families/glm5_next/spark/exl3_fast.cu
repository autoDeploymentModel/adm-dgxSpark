// patches/0080 (GLM53_TF_FAST_PREFILL=1): GLM-5.3-Flash's EXL3 routed experts for fast prefill chunks, as two fused
// grouped GEMMs over the window's distinct experts.
//
//   gateup  Xd[p] = fp16(H(act * suh_d)),  act = limited SwiGLU(H(Xg[p] @ Wg_q) * svh_g, H(Xu[p] @ Wu_q) * svh_u)
//   down    Y[p]  = H(Xd[p] @ Wd_q) * svh_d                                          (fp32, this rank's share)
//
// for every routed pair p = row * slots + slot (Xg, Xu from exl3.cu's rot_in; H = the 128-block Hadamard / sqrt(128)).
// Program (128-column block, distinct expert u): the 4 warps decode each 16x16 trellis tile of a K slab ONCE into
// shared memory (as the lanes' mma B fragments), then every warp multiplies its own member tiles (16 pairs each) by
// the whole slab, so a weight tile is fetched and decoded once per 64 (gate/up) or 128 (down) members instead of once
// per 16-32; the next slab's words are in flight while the current one multiplies.  The down kernel also loads each k tile's A
// fragments (the members' rows) one k tile ahead of their mma (-10% on GB10 at 1024 rows; same values, same bits; for
// gate/up the extra registers cost more than the latency they hide). One warp accumulates the FULL K
// of its rows in one ascending chain of mma (no split-K partials, no Z buffer), and the column block is exactly one
// Hadamard block, so the output rotation, scales and SwiGLU run in registers on the mma accumulators and the result
// is stored once. Upstream's path (``exl3.cu``: K split 4 ways and 4 warps, Z partials, one-warp epilogue programs)
// is kept for decode and verify windows.
//
// Exactness: this is NOT upstream's arithmetic (one K chain instead of 16 partial sums), so it is only used for
// fast-prefill chunks, whose bits no decode window has to reproduce (``fastpf.py``: the boundary rule). It is
// deterministic (fixed chains, fixed butterfly order, no atomics, each output written by one thread) and even row
// independent: a pair's outputs depend only on its own inputs (mma keeps rows apart, the K order is fixed by K).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <string>

namespace {

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr int WARPS = 4;                             // warps a block
constexpr int NB = 8;                                // n tiles a block: 128 columns, one Hadamard block

// -- the EXL3 format (the same definitions as exl3.cu) ----------------------------------------------------------------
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

// This lane's eight values of a 4-bit tile (word = tile[lane]) as the B fragments of its two n8 halves: b0 = rows
// (k) 2t, 2t+1 | 2t+8, 2t+9 of column (n) g, b1 the same of column g + 8 (g = lane / 4, t = lane % 4).
__device__ __forceinline__ void decode_tile(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t p = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
    uint32_t s = __funnelshift_r(w, p, 20);
    b0[0] = mcg2((s >> 8) & 0xffffu, (s >> 4) & 0xffffu);
    b0[1] = mcg2(s & 0xffffu, w >> 16);
    b1[0] = mcg2((w >> 12) & 0xffffu, (w >> 8) & 0xffffu);
    b1[1] = mcg2((w >> 4) & 0xffffu, w & 0xffffu);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(x) : 0u;
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// -- the Hadamard transform on mma accumulators -----------------------------------------------------------------------
// A warp's accumulators for one member tile and the block's 128 columns: v[nt][h][c] holds row g + 8 * (c >> 1),
// column nt * 16 + h * 8 + 2t + (c & 1). Column bit 0 is c & 1, bits 1-2 are t (lane bits 0-1), bit 3 is h, bits 4-6
// are nt. The butterflies run bit 0 to bit 6, each as (lower + upper, lower - upper): the order of exl3.cu's fwht128,
// so an element gets the same sums as there.
__device__ __forceinline__ void fwht_frag(float (&v)[NB][2][4], int lane) {
#pragma unroll
    for (int nt = 0; nt < NB; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; c += 2) {
                const float a = v[nt][h][c], b = v[nt][h][c + 1];
                v[nt][h][c] = a + b;
                v[nt][h][c + 1] = a - b;
            }
#pragma unroll
    for (int m = 1; m <= 2; m <<= 1)
#pragma unroll
        for (int nt = 0; nt < NB; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[nt][h][c], m);
                    v[nt][h][c] = (lane & m) ? o - v[nt][h][c] : v[nt][h][c] + o;
                }
#pragma unroll
    for (int nt = 0; nt < NB; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float a = v[nt][0][c], b = v[nt][1][c];
            v[nt][0][c] = a + b;
            v[nt][1][c] = a - b;
        }
#pragma unroll
    for (int m = 1; m < NB; m <<= 1)
#pragma unroll
        for (int nt = 0; nt < NB; ++nt) {
            if (nt & m) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float a = v[nt][h][c], b = v[nt | m][h][c];
                    v[nt][h][c] = a + b;
                    v[nt | m][h][c] = a - b;
                }
        }
}

// -- the mainloop -----------------------------------------------------------------------------------------------------
// A K slab of MATS matrices x KS k tiles x NB n tiles, decoded: per tile, each lane's (b0[0], b0[1], b1[0], b1[1]).
template <int MATS, int KS>
struct Slab {
    uint4 f[MATS * KS * NB][32];
};

// Member tiles warp + WARPS * j (j < MTW) of this pass (rows_sh: pair rows, -1 = none) times the block's 128 columns
// of matrix mat over all of K: acc[j][mat]. K goes in slabs of KS k tiles; slab s is decoded into buffer s & 1 while
// the words of slab s + 1 load, then multiplied (one __syncthreads a slab: a warp writing buffer s & 1 has passed the
// barrier of slab s - 1, which every warp reaches only after multiplying slab s - 2).
template <int MATS, int KS, int MTW, bool PREFETCH>
__device__ __forceinline__ void mainloop(const half* __restrict__ X0, const half* __restrict__ X1,
                                         const uint32_t* __restrict__ T0, const uint32_t* __restrict__ T1, int e,
                                         int K, int N, int nb, const int* rows_sh, Slab<MATS, KS>* slabs,
                                         float (&acc)[MTW][MATS][NB][2][4]) {
    static_assert(MATS * KS == WARPS, "warp w decodes row w of a slab: (matrix w / KS, k tile w % KS), all NB n tiles");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4, S = KT / KS;

    int r0[MTW], r1[MTW];
    bool act[MTW];
#pragma unroll
    for (int j = 0; j < MTW; ++j) {
        const int m = warp + WARPS * j;
        r0[j] = rows_sh[16 * m + g];
        r1[j] = rows_sh[16 * m + g + 8];
        act[j] = rows_sh[16 * m] >= 0;             // members come first: an empty tile has no member at all
    }
#pragma unroll
    for (int j = 0; j < MTW; ++j)
#pragma unroll
        for (int mat = 0; mat < MATS; ++mat)
#pragma unroll
            for (int nt = 0; nt < NB; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[j][mat][nt][h][c] = 0.f;

    // this warp's tiles of a slab: (matrix warp / KS, k tile warp % KS) x n tiles 0..NB-1, i = warp * NB + nt
    const uint32_t* src = (warp / KS ? T1 : T0) + (((size_t)e * KT + warp % KS) * NTILES + nb * NB) * 32 + lane;
    const size_t slab_step = (size_t)KS * NTILES * 32;
    uint32_t words[NB];
#pragma unroll
    for (int q = 0; q < NB; ++q) words[q] = __ldg(src + q * 32);

    // The A fragments (this warp's member rows) of k tile kt; loaded one k tile ahead of their mma, so the L2
    // latency of the row gathers overlaps the previous k tile's products (the values, hence the bits, are the same).
    uint32_t a_cur[MTW][MATS][4], a_nxt[MTW][MATS][4];
    auto load_a = [&](int kt, uint32_t (&a)[MTW][MATS][4]) {
        const int k = kt * 16 + 2 * t;
#pragma unroll
        for (int j = 0; j < MTW; ++j)
#pragma unroll
            for (int mat = 0; mat < MATS; ++mat) {
                const half* X = mat ? X1 : X0;
                const half* x0 = X + (size_t)(r0[j] < 0 ? 0 : r0[j]) * K + k;
                const half* x1 = X + (size_t)(r1[j] < 0 ? 0 : r1[j]) * K + k;
                const bool ok = act[j];
                a[j][mat][0] = load_pair(x0, ok && r0[j] >= 0);
                a[j][mat][1] = load_pair(x1, ok && r1[j] >= 0);
                a[j][mat][2] = load_pair(x0 + 8, ok && r0[j] >= 0);
                a[j][mat][3] = load_pair(x1 + 8, ok && r1[j] >= 0);
            }
    };
    if (PREFETCH) load_a(0, a_cur);

    for (int s = 0; s < S; ++s) {
        Slab<MATS, KS>& sl = slabs[s & 1];
#pragma unroll
        for (int q = 0; q < NB; ++q) {
            uint32_t b0[2], b1[2];
            decode_tile(words[q], lane, b0, b1);
            sl.f[warp * NB + q][lane] = make_uint4(b0[0], b0[1], b1[0], b1[1]);
        }
        if (s + 1 < S) {
            src += slab_step;
#pragma unroll
            for (int q = 0; q < NB; ++q) words[q] = __ldg(src + q * 32);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int kt = s * KS + kk;
            if (PREFETCH && kt + 1 < KT) load_a(kt + 1, a_nxt);
#pragma unroll
            for (int j = 0; j < MTW; ++j) {
                if (!act[j]) continue;                 // warp-uniform
#pragma unroll
                for (int mat = 0; mat < MATS; ++mat) {
                    uint32_t a[4];
                    if (PREFETCH) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) a[c] = a_cur[j][mat][c];
                    } else {
                        const int k = kt * 16 + 2 * t;
                        const half* X = mat ? X1 : X0;
                        const half* x0 = X + (size_t)(r0[j] < 0 ? 0 : r0[j]) * K + k;
                        const half* x1 = X + (size_t)(r1[j] < 0 ? 0 : r1[j]) * K + k;
                        a[0] = load_pair(x0, r0[j] >= 0);
                        a[1] = load_pair(x1, r1[j] >= 0);
                        a[2] = load_pair(x0 + 8, r0[j] >= 0);
                        a[3] = load_pair(x1 + 8, r1[j] >= 0);
                    }
#pragma unroll
                    for (int nt = 0; nt < NB; ++nt) {
                        const uint4 f = sl.f[(mat * KS + kk) * NB + nt][lane];
                        mma16816(acc[j][mat][nt][0], a, f.x, f.y);
                        mma16816(acc[j][mat][nt][1], a, f.z, f.w);
                    }
                }
            }
            if (PREFETCH) {
#pragma unroll
                for (int j = 0; j < MTW; ++j)
#pragma unroll
                    for (int mat = 0; mat < MATS; ++mat)
#pragma unroll
                        for (int c = 0; c < 4; ++c) a_cur[j][mat][c] = a_nxt[j][mat][c];
            }
        }
    }
}

// The pass loop of both kernels: members of expert u, 16 * WARPS * MTW at a time, into rows_sh (pair rows).
__device__ __forceinline__ bool load_rows(int* rows_sh, int count, const int* __restrict__ members, int u, int maxm,
                                          int m0, int slots) {
    __syncthreads();                               // the previous pass is done with rows_sh and the slabs
    for (int i = threadIdx.x; i < count; i += WARPS * 32) {
        const int m = m0 + i;
        const int code = m < maxm ? members[(size_t)u * maxm + m] : -1;
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    return rows_sh[0] >= 0;                        // same for every thread
}

// Program (128-column block nb of the rank's expert width, distinct expert u): gate and up of every member, then
// Xd = fp16(H(act * suh_d)) for the block (exl3.cu gateup_epilogue's formulas, per element in the same order).
template <int KS>
__global__ void __launch_bounds__(WARPS * 32) gateup_kernel(
    const half* __restrict__ XG, const half* __restrict__ XU, const uint32_t* __restrict__ TG,
    const uint32_t* __restrict__ TU, const int* __restrict__ uids, const int* __restrict__ ucount,
    const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int maxm, int slots, int E, float limit) {
    constexpr int MTW = 1, ROWS = 16 * WARPS * MTW;
    const int u = blockIdx.y, nb = blockIdx.x;
    if (u >= ucount[0] || uids[u] >= E) return;    // the shared expert (id E) is not EXL3
    const int e = uids[u];
    __shared__ int rows_sh[ROWS];
    __shared__ Slab<2, KS> slabs[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    for (int m0 = 0; m0 < maxm; m0 += ROWS) {
        if (!load_rows(rows_sh, ROWS, members, u, maxm, m0, slots)) break;
        float acc[MTW][2][NB][2][4];
        mainloop<2, KS, MTW, false>(XG, XU, TG, TU, e, K, N, nb, rows_sh, slabs, acc);
        if (rows_sh[16 * warp] < 0) continue;       // this warp's member tile is empty (warp-uniform)
        float (&gv)[NB][2][4] = acc[0][0];
        float (&uv)[NB][2][4] = acc[0][1];
        fwht_frag(gv, lane);
        fwht_frag(uv, lane);
        const half* sg = svh_g + (size_t)e * N + nb * 128;
        const half* su = svh_u + (size_t)e * N + nb * 128;
        const half* sd = suh_d + (size_t)e * N + nb * 128;
#pragma unroll
        for (int nt = 0; nt < NB; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int col = nt * 16 + h * 8 + 2 * t + (c & 1);
                    const float gg = fminf(bf16r(gv[nt][h][c] * HAD_SCALE * __half2float(sg[col])), limit);
                    const float uu = fminf(fmaxf(bf16r(uv[nt][h][c] * HAD_SCALE * __half2float(su[col])), -limit),
                                           limit);
                    const float a = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
                    gv[nt][h][c] = a * __half2float(sd[col]);
                }
        fwht_frag(gv, lane);
        const int ra = rows_sh[16 * warp + g], rb = rows_sh[16 * warp + g + 8];
#pragma unroll
        for (int nt = 0; nt < NB; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = nb * 128 + nt * 16 + h * 8 + 2 * t;
                if (ra >= 0)
                    *reinterpret_cast<half2*>(xd + (size_t)ra * N + n) = __halves2half2(
                        __float2half_rn(gv[nt][h][0] * HAD_SCALE), __float2half_rn(gv[nt][h][1] * HAD_SCALE));
                if (rb >= 0)
                    *reinterpret_cast<half2*>(xd + (size_t)rb * N + n) = __halves2half2(
                        __float2half_rn(gv[nt][h][2] * HAD_SCALE), __float2half_rn(gv[nt][h][3] * HAD_SCALE));
            }
    }
}

// Program (128-column block nb of the model width, distinct expert u): Y[p][cols] = H(Xd[p] @ Wd_q) * svh_d
// (exl3.cu down_epilogue's formula), for every member p of expert u.
template <int KS>
__global__ void __launch_bounds__(WARPS * 32) down_kernel(
    const half* __restrict__ XD, const uint32_t* __restrict__ TD, const int* __restrict__ uids,
    const int* __restrict__ ucount, const int* __restrict__ members, const half* __restrict__ svh_d,
    float* __restrict__ y, int K, int N, int maxm, int slots, int E) {
    constexpr int MTW = 2, ROWS = 16 * WARPS * MTW;
    const int u = blockIdx.y, nb = blockIdx.x;
    if (u >= ucount[0] || uids[u] >= E) return;
    const int e = uids[u];
    __shared__ int rows_sh[ROWS];
    __shared__ Slab<1, KS> slabs[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    for (int m0 = 0; m0 < maxm; m0 += ROWS) {
        if (!load_rows(rows_sh, ROWS, members, u, maxm, m0, slots)) break;
        float acc[MTW][1][NB][2][4];
        mainloop<1, KS, MTW, true>(XD, XD, TD, TD, e, K, N, nb, rows_sh, slabs, acc);
        const half* sv = svh_d + (size_t)e * N + nb * 128;
#pragma unroll
        for (int j = 0; j < MTW; ++j) {
            const int m = warp + WARPS * j;
            if (rows_sh[16 * m] < 0) continue;      // warp-uniform
            float (&v)[NB][2][4] = acc[j][0];
            fwht_frag(v, lane);
            const int ra = rows_sh[16 * m + g], rb = rows_sh[16 * m + g + 8];
#pragma unroll
            for (int nt = 0; nt < NB; ++nt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = nt * 16 + h * 8 + 2 * t;
                    const float s0 = __half2float(sv[col]), s1 = __half2float(sv[col + 1]);
                    if (ra >= 0)
                        *reinterpret_cast<float2*>(y + (size_t)ra * N + nb * 128 + col) =
                            make_float2(v[nt][h][0] * HAD_SCALE * s0, v[nt][h][1] * HAD_SCALE * s1);
                    if (rb >= 0)
                        *reinterpret_cast<float2*>(y + (size_t)rb * N + nb * 128 + col) =
                            make_float2(v[nt][h][2] * HAD_SCALE * s0, v[nt][h][3] * HAD_SCALE * s1);
                }
        }
    }
}

// -- fast2 (the default; GLM53_TF_FAST_EXPERTS=v1 runs the kernels above): the weights as the mma's A operand ----------
// ncu on the v1 kernels (8192-row chunks): 2 blocks of 4 warps an SM, 43% of the stalls at the slab barrier. With
// every warp decoding and multiplying they were bound by shared memory instead: each warp re-read every decoded 16 x 16
// fragment (512 B) for its 16 member rows, ~300 KB a 32-k stage and SM, as long as the stage's mma.
// So fast2 computes Y^T = W^T X^T. A warp owns MTL 16-column tiles of the item's 128 columns (of one matrix) for ALL
// the item's BM members and decodes its own trellis tiles straight into registers: a decoded tile, as decode_tile lays
// it out, is exactly an m16n8k16 A fragment, so decoded weights never touch shared memory and each fragment feeds
// BM / 8 mma. Only the member rows are shared: gathered by cp.async into an NSA-deep ring of KS-k-tile stages
// (zero-filled past the last member), read with ldmatrix as B fragments that each feed MTL mma. One __syncthreads a
// stage. Work items (distinct expert u, pass of BM members, 128-column block nb) come from plan_kernel's per-expert
// pass counts; a persistent grid walks them t-major with nb fastest, so the column blocks of a pass read its rows from
// L2 together and an expert's passes read its weights together, and no program is launched for an absent expert.
// Epilogue: the accumulators go to shared memory as fp32 rows (ER rows a round), then one warp a row runs the
// 128-point transforms with butterflies bit 0 to bit 6, (lo + hi, lo - hi) -- fwht128's order, as fwht_frag -- and
// v1's formulas element by element.
//
// Exactness: every output element is the same chain of m16n8k16 products over ascending k tiles as in v1 (A and B
// swapped give the same element bits: checked against v1 bit for bit on GB10, 1024-8192 rows, uniform and skewed
// routing), the same transforms and the same epilogue arithmetic, so fast2 == v1 bit for bit. Row-independent and
// deterministic: the tiling is fixed by the shapes, a pair's outputs depend only on its own row, no atomics on data.
namespace fast2 {

constexpr int MAXU = 1024;

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool ok) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], const void* p) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(s));
}

// plan[0] = items (passes) in all, plan[1 + u] = the first pass of distinct expert u (plan[1 + maxu] = plan[0]).
__global__ void plan_kernel(const int* __restrict__ uids, const int* __restrict__ ucount,
                            const int* __restrict__ members, int maxu, int maxm, int E, int BM, int* __restrict__ plan) {
    __shared__ int sc[MAXU];
    const int u = threadIdx.x;
    int items = 0;
    if (u < maxu && u < ucount[0] && uids[u] < E) {
        const int* m = members + (size_t)u * maxm;
        int lo = 0, hi = maxm;                     // members come first: the count is the first -1
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (m[mid] >= 0) lo = mid + 1; else hi = mid;
        }
        items = (lo + BM - 1) / BM;
    }
    sc[u] = items;
    __syncthreads();
    for (int d = 1; d < MAXU; d <<= 1) {
        const int v = u >= d ? sc[u - d] : 0;
        __syncthreads();
        sc[u] += v;
        __syncthreads();
    }
    if (u < maxu) plan[2 + u] = sc[u];
    if (u == 0) {
        plan[1] = 0;
        plan[0] = sc[maxu - 1];
    }
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR>
struct Cfg {
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int LDA = KS * 16 + 8, LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t RING = (size_t)NSA * MATS * BM * LDA * sizeof(half);
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
};

// 128-point transform of one row, 4 values a lane (column 4 * lane + j), butterflies bit 0 to bit 6.
__device__ __forceinline__ void fwht_row(float (&v)[4], int lane) {
    float a = v[0], b = v[1];
    v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3];
    v[2] = a + b; v[3] = a - b;
    a = v[0]; b = v[2];
    v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3];
    v[1] = a + b; v[3] = a - b;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR>
__global__ void __launch_bounds__(Cfg<MATS, MTL, NG, KS, NSA, NGR>::THREADS) expert_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ uids, const int* __restrict__ members,
    const int* __restrict__ plan, int K, int N, int maxm, int slots, int maxu, const half* __restrict__ sv0,
    const half* __restrict__ sv1, const half* __restrict__ sd, half* __restrict__ xd, float* __restrict__ y,
    float limit) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR>;
    constexpr int W = C::W, THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER;
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0, "n groups in pairs");
    extern __shared__ __align__(16) unsigned char smem[];
    half* ring = reinterpret_cast<half*>(smem);              // [NSA][MATS][BM][LDA]
    float* ep = reinterpret_cast<float*>(smem);              // [MATS][ER][LDE], after the K loop
    __shared__ int rows_sh[BM];
    __shared__ int offs[MAXU + 1];
    __shared__ int cnt_sh;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;   // columns slice * 16 MTL .. + 16 MTL of the item
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4, S = KT / KS, NBLK = N / 128;
    const int total = plan[0] * NBLK;
    for (int i = threadIdx.x; i <= maxu; i += THREADS) offs[i] = plan[1 + i];

    for (int item = blockIdx.x; item < total; item += gridDim.x) {
        const int tt = item / NBLK, nb = item % NBLK;
        __syncthreads();
        int lo = 0, hi = maxu;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (offs[mid] <= tt) lo = mid; else hi = mid;
        }
        const int u = lo, pass = tt - offs[u], e = uids[u];
        if (threadIdx.x == 0) cnt_sh = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < BM; i += THREADS) {
            const int m = pass * BM + i;
            const int code = m < maxm ? members[(size_t)u * maxm + m] : -1;
            rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
            if (code >= 0) atomicMax(&cnt_sh, i + 1);
        }
        __syncthreads();
        const int cnt = cnt_sh;                                 // members of this pass (they come first)

        auto load_a = [&](int s) {
            constexpr int CPR = KS * 2;
            const int k0 = s * KS * 16;
            half* dst = ring + (size_t)(s % NSA) * MATS * BM * LDA;
#pragma unroll
            for (int i = threadIdx.x; i < MATS * BM * CPR; i += THREADS) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                const int row = rows_sh[r];
                const half* src = (m ? X1 : X0) + (size_t)(row < 0 ? 0 : row) * K + k0 + c * 8;
                cp_async16(dst + ((size_t)m * BM + r) * LDA + c * 8, src, row >= 0);
            }
        };
        // this warp's trellis words: column tiles nb * 8 + slice * MTL + l, k tile kt
        const uint32_t* tw = (mat ? T1 : T0) + ((size_t)e * KT * NTILES + nb * NB + slice * MTL) * 32 + lane;
        uint32_t wr[KS][MTL];
        auto load_w = [&](int kt, uint32_t (&w)[MTL]) {
#pragma unroll
            for (int l = 0; l < MTL; ++l) w[l] = __ldg(tw + ((size_t)kt * NTILES + l) * 32);
        };

        float acc[MTL][NG][4];
#pragma unroll
        for (int l = 0; l < MTL; ++l)
#pragma unroll
            for (int n = 0; n < NG; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

#pragma unroll
        for (int s = 0; s < NSA - 1; ++s) {
            if (s < S) load_a(s);
            cp_commit();
        }
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) load_w(kk, wr[kk]);
        cp_wait<NSA - 2>();
        __syncthreads();
        for (int s = 0; s < S; ++s) {
            if (s + NSA - 1 < S) load_a(s + NSA - 1);
            cp_commit();
            const half* A = ring + ((size_t)(s % NSA) * MATS + mat) * BM * LDA;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                uint32_t af[MTL][4];
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    uint32_t b0[2], b1[2];
                    decode_tile(wr[kk][l], lane, b0, b1);
                    af[l][0] = b0[0]; af[l][1] = b1[0]; af[l][2] = b0[1]; af[l][3] = b1[1];
                }
                if (s + 1 < S) load_w((s + 1) * KS + kk, wr[kk]);
#pragma unroll
                for (int np = 0; np < NG / 2; ++np) {
                    if (16 * np < cnt) {                         // warp-uniform
                        uint32_t b[4];
                        ldsm4(b, A + (16 * np + (lane & 7) + ((lane >> 4) << 3)) * LDA + kk * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                        for (int l = 0; l < MTL; ++l) {
                            mma16816(acc[l][2 * np], af[l], b[0], b[1]);
                            mma16816(acc[l][2 * np + 1], af[l], b[2], b[3]);
                        }
                    }
                }
            }
            cp_wait<NSA - 2>();
            __syncthreads();
        }

        // epilogue, ER rows a round: accumulators -> ep[mat][row][col] (fp32), then one warp a row
#pragma unroll
        for (int rd = 0; rd < C::ROUNDS; ++rd) {
            if (rd) __syncthreads();
            if (ER * rd < cnt) {
#pragma unroll
                for (int n = 0; n < NGR; ++n) {
                    const int ng = rd * NGR + n;
                    float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                    for (int l = 0; l < MTL; ++l) {
                        E[l * 16] = acc[l][ng][0];
                        E[LDE + l * 16] = acc[l][ng][1];
                        E[l * 16 + 8] = acc[l][ng][2];
                        E[LDE + l * 16 + 8] = acc[l][ng][3];
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
                const int row = rows_sh[ER * rd + r];
                const int c0 = 4 * lane;
                float v[4];
                *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
                fwht_row(v, lane);
                if constexpr (MATS == 2) {
                    float w[4];
                    *reinterpret_cast<float4*>(w) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                    fwht_row(w, lane);
                    const half* sg = sv0 + (size_t)e * N + nb * 128 + c0;
                    const half* su = sv1 + (size_t)e * N + nb * 128 + c0;
                    const half* sdd = sd + (size_t)e * N + nb * 128 + c0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gg = fminf(bf16r(v[j] * HAD_SCALE * __half2float(sg[j])), limit);
                        const float uu = fminf(fmaxf(bf16r(w[j] * HAD_SCALE * __half2float(su[j])), -limit), limit);
                        const float a = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
                        v[j] = a * __half2float(sdd[j]);
                    }
                    fwht_row(v, lane);
                    half2* o = reinterpret_cast<half2*>(xd + (size_t)row * N + nb * 128 + c0);
                    o[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                    o[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                } else {
                    const half* sv = sv0 + (size_t)e * N + nb * 128 + c0;
                    float4 o;
                    o.x = v[0] * HAD_SCALE * __half2float(sv[0]);
                    o.y = v[1] * HAD_SCALE * __half2float(sv[1]);
                    o.z = v[2] * HAD_SCALE * __half2float(sv[2]);
                    o.w = v[3] * HAD_SCALE * __half2float(sv[3]);
                    *reinterpret_cast<float4*>(y + (size_t)row * N + nb * 128 + c0) = o;
                }
            }
        }
    }
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR>
void launch(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const half* sv0,
            const half* sv1, const half* sd, half* xd, float* y, int K, int N, int slots, float limit) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR>;
    auto kern = expert_kernel<MATS, MTL, NG, KS, NSA, NGR>;
    static int per_sm = 0;
    if (per_sm == 0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, C::THREADS, C::SMEM));
        TORCH_CHECK(per_sm > 0, "fast experts: the configuration does not fit an SM");
    }
    const int maxu = (int)uids.size(0), maxm = (int)members.size(1);
    const int E = (int)T0.size(0);
    TORCH_CHECK(maxu <= MAXU, "too many distinct experts");
    TORCH_CHECK((K / 16) % KS == 0 && N % 128 == 0, "fast experts: K % (16 KS), N % 128");
    auto stream = at::cuda::getCurrentCUDAStream();
    at::Tensor plan = at::empty({maxu + 2}, uids.options());
    plan_kernel<<<1, MAXU, 0, stream>>>(uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(),
                                            maxu, maxm, E, C::BM, plan.data_ptr<int>());
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    kern<<<sms * per_sm, C::THREADS, C::SMEM, stream>>>(
        reinterpret_cast<const half*>(X0.data_ptr()), reinterpret_cast<const half*>(X1.data_ptr()),
        reinterpret_cast<const uint32_t*>(T0.data_ptr()), reinterpret_cast<const uint32_t*>(T1.data_ptr()),
        uids.data_ptr<int>(), members.data_ptr<int>(), plan.data_ptr<int>(), K, N, maxm, slots, maxu, sv0, sv1, sd,
        xd, y, limit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

inline bool enabled() {
    static const bool on = [] {
        const char* s = getenv("GLM53_TF_FAST_EXPERTS");
        return !(s && std::string(s) == "v1");
    }();
    return on;
}

// (MTL, NG, KS, NSA, NGR), measured on GB10 at 300-8192 rows (``test_fast_expert_timing``): 2 column tiles a warp
// (8 warps for gate/up, 4 for down), 64 members an item, 4 k tiles a stage, 3 stages; down on chunks of 4096+ rows:
// 128 members an item, 2 k tiles a stage (the configurations give the same bits: the choice is free).
#define FAST2_GU 2, 8, 4, 3, 4
#define FAST2_DN 2, 8, 4, 3, 8
#define FAST2_DN_LARGE 2, 16, 2, 3, 8

}  // namespace fast2

// -- fat (patches/0170, GLM53_TF_FAST_EXPERTS=fat): fast2 with the data movement of the MiaAI-Lab / Reederey87 E2/E3
// grouped "fat" expert GEMM (overlay/exl3_fat_moe.cu, Apache-2.0 / MIT; see NOTICE). What is taken from it:
//
//   * the trellis words go through the same cp.async multi-stage ring as the member rows (fast2 loaded them with
//     __ldg one stage ahead into registers): NSA - 1 stages of weights AND rows in flight, and no word registers;
//   * gate/up read ONE rotated input when the checkpoint's gate and up input sign vectors are identical (true for
//     every expert of the GLM-5.3-Flash EXL3 checkpoints; ``exl3_mm`` checks it per layer at first use): ``rot_in1``
//     writes Xg only (half of rot_in's 1.2 GB at 8192 rows), and the ring holds one matrix of rows (half the cp.async
//     traffic and shared memory of a stage);
//   * XOR-swizzled row stages (no padding: ldmatrix phases hit 8 distinct 16-byte bank groups), so a CTA fits 48 KB
//     and two CTAs of 8 warps share an SM (``__launch_bounds__(256, 2)``; fast2's gate/up ran one CTA an SM at
//     ~224 registers);
//   * a ticket scheduler (Mia's S2a): CTAs claim work items with one atomicAdd each instead of a static stride, so a
//     skewed expert's passes do not leave SMs idle at the end (``GLM53_TF_FAT_TICKET=0``: the static stride).
//
// What is NOT taken: Mia's orientation (rows as the mma A operand, weights as B) and its epilogue arithmetic. fat keeps
// fast2's: weights decoded into registers as the m16n8k16 A fragment, the member rows as B, every output element the
// same chain of mma over ascending k tiles, the same 128-point transforms and formulas. So fat == fast2 == v1 BIT FOR
// BIT whatever the stages, the ticket or the CTA count (only the data movement changed), and it inherits their
// guarantees (patches/0085): row-independent (a pair's outputs depend only on its own row; the member count only
// decides how many B columns are zero-filled), deterministic (no atomics on data; the ticket only decides which CTA
// runs an item). With the shared input, bit equality also needs rot_in1 == rot_in (the same code, one matrix);
// tests/cuda/test_mia_prefill_patches.py checks both on hardware.
namespace fat {

// the row ring's 16-byte chunk c of row r (CPR chunks a row): XOR-swizzled so the 8 rows of an ldmatrix phase hit
// 8 distinct bank groups
template <int CPR>
__device__ __forceinline__ int swz(int r, int c) {
    static_assert(CPR == 8 || CPR == 4, "rows of 64 or 32 halves");
    return CPR == 8 ? (c ^ (r & 7)) : (c ^ ((r >> 1) & 3));
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX>
struct Cfg {
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int XM = SHX ? 1 : MATS;                       // matrices of member rows in a stage
    static constexpr int CPR = KS * 2;                              // 16-byte chunks of a row in a stage
    static constexpr int LDA = KS * 16;                             // halves a row (swizzled, no padding)
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)XM * BM * LDA * sizeof(half);
    static constexpr size_t W_BYTES = (size_t)MATS * KS * NB * 32 * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    static_assert(A_BYTES % 16 == 0, "stage alignment");
};

// MINB: CTAs an SM the registers are capped for (2: <= 128 registers at 256 threads)
template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX, int MINB>
__global__ void __launch_bounds__(Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>::THREADS, MINB) expert_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ uids, const int* __restrict__ members,
    const int* __restrict__ plan, int* __restrict__ ticket, int K, int N, int maxm, int slots, int maxu,
    const half* __restrict__ sv0, const half* __restrict__ sv1, const half* __restrict__ sd, half* __restrict__ xd,
    float* __restrict__ y, float limit) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>;
    constexpr int W = C::W, THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR;
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0, "n groups in pairs");
    extern __shared__ __align__(16) unsigned char smem[];
    float* ep = reinterpret_cast<float*>(smem);              // [MATS][ER][LDE], after the K loop
    __shared__ int rows_sh[BM];
    __shared__ int item_sh, u_sh, cnt_sh;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;   // columns slice * 16 MTL .. + 16 MTL of the item
    const int xmat = SHX ? 0 : mat;                          // the matrix of rows this warp multiplies
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4, S = KT / KS, NBLK = N / 128;
    const int total = plan[0] * NBLK;
    // ldmatrix: this lane's row within a 16-row pair of n groups, and its chunk's swizzle (constant per lane)
    const int lr = (lane & 7) + ((lane >> 4) << 3);
    const int lc = (lane >> 3) & 1;

    int u = 0;                                               // thread 0: the distinct expert of the last item
    int next = blockIdx.x;                                   // static stride (no ticket)
    for (;;) {
        __syncthreads();                                     // the previous item is done with rows_sh / smem
        if (threadIdx.x == 0) {
            const int it = ticket ? atomicAdd(ticket, 1) : next;
            item_sh = it;
            if (it < total) {
                // items come in ascending order per CTA (stride or ticket): walk u forward from the last one
                const int tt = it / NBLK;
                while (u + 1 < maxu && __ldg(plan + 2 + u) <= tt) ++u;
                u_sh = u;
            }
            cnt_sh = 0;
        }
        next += gridDim.x;
        __syncthreads();
        const int item = item_sh;
        if (item >= total) break;
        const int tt = item / NBLK, nb = item % NBLK;
        const int uu = u_sh, pass = tt - plan[1 + uu], e = uids[uu];
        for (int i = threadIdx.x; i < BM; i += THREADS) {
            const int m = pass * BM + i;
            const int code = m < maxm ? members[(size_t)uu * maxm + m] : -1;
            rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
            if (code >= 0) atomicMax(&cnt_sh, i + 1);
        }
        __syncthreads();
        const int cnt = cnt_sh;                              // members of this pass (they come first)

        // stage s: the member rows' k range [s KS 16, (s + 1) KS 16) (zero-filled past the last member), then the
        // item's trellis words of k tiles s KS .. s KS + KS - 1, all MATS matrices, the NB column tiles of block nb
        auto load_stage = [&](int s) {
            unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
            half* ra = reinterpret_cast<half*>(st);
            const int k0 = s * KS * 16;
#pragma unroll
            for (int i = threadIdx.x; i < C::XM * BM * CPR; i += THREADS) {
                const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
                const int row = rows_sh[r];
                const half* src = (m ? X1 : X0) + (size_t)(row < 0 ? 0 : row) * K + k0 + c * 8;
                fast2::cp_async16(ra + ((size_t)m * BM + r) * LDA + swz<CPR>(r, c) * 8, src, row >= 0);
            }
            uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
            constexpr int WCH = MATS * KS * NB * 8;          // 16-byte chunks: 8 a 16 x 16 tile
#pragma unroll
            for (int i = threadIdx.x; i < WCH; i += THREADS) {
                const int q = i & 7, n = (i >> 3) % NB, kk = (i / (8 * NB)) % KS, m = i / (8 * NB * KS);
                const uint32_t* src = (m ? T1 : T0) + (((size_t)e * KT + s * KS + kk) * NTILES + nb * NB + n) * 32 + q * 4;
                fast2::cp_async16(rw + ((m * KS + kk) * NB + n) * 32 + q * 4, src, true);
            }
        };

        float acc[MTL][NG][4];
#pragma unroll
        for (int l = 0; l < MTL; ++l)
#pragma unroll
            for (int n = 0; n < NG; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

#pragma unroll
        for (int s = 0; s < NSA - 1; ++s) {
            if (s < S) load_stage(s);
            fast2::cp_commit();
        }
        fast2::cp_wait<NSA - 2>();
        __syncthreads();
        for (int s = 0; s < S; ++s) {
            if (s + NSA - 1 < S) load_stage(s + NSA - 1);
            fast2::cp_commit();
            const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
            const half* A = reinterpret_cast<const half*>(st) + (size_t)xmat * BM * LDA;
            const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * 32 +
                                 slice * MTL * 32 + lane;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                uint32_t af[MTL][4];
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    uint32_t b0[2], b1[2];
                    decode_tile(Wd[(kk * NB + l) * 32], lane, b0, b1);
                    af[l][0] = b0[0]; af[l][1] = b1[0]; af[l][2] = b0[1]; af[l][3] = b1[1];
                }
                const int chunk = swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
                for (int np = 0; np < NG / 2; ++np) {
                    if (16 * np < cnt) {                         // warp-uniform
                        uint32_t b[4];
                        fast2::ldsm4(b, A + (16 * np + lr) * LDA + chunk * 8);
#pragma unroll
                        for (int l = 0; l < MTL; ++l) {
                            mma16816(acc[l][2 * np], af[l], b[0], b[1]);
                            mma16816(acc[l][2 * np + 1], af[l], b[2], b[3]);
                        }
                    }
                }
            }
            fast2::cp_wait<NSA - 2>();
            __syncthreads();
        }

        // epilogue: fast2's, unchanged (ER rows a round: accumulators -> ep[mat][row][col] fp32, one warp a row)
#pragma unroll
        for (int rd = 0; rd < C::ROUNDS; ++rd) {
            if (rd) __syncthreads();
            if (ER * rd < cnt) {
#pragma unroll
                for (int n = 0; n < NGR; ++n) {
                    const int ng = rd * NGR + n;
                    float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                    for (int l = 0; l < MTL; ++l) {
                        E[l * 16] = acc[l][ng][0];
                        E[LDE + l * 16] = acc[l][ng][1];
                        E[l * 16 + 8] = acc[l][ng][2];
                        E[LDE + l * 16 + 8] = acc[l][ng][3];
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
                const int row = rows_sh[ER * rd + r];
                const int c0 = 4 * lane;
                float v[4];
                *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
                fast2::fwht_row(v, lane);
                if constexpr (MATS == 2) {
                    float w[4];
                    *reinterpret_cast<float4*>(w) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                    fast2::fwht_row(w, lane);
                    const half* sg = sv0 + (size_t)e * N + nb * 128 + c0;
                    const half* su = sv1 + (size_t)e * N + nb * 128 + c0;
                    const half* sdd = sd + (size_t)e * N + nb * 128 + c0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float gg = fminf(bf16r(v[j] * HAD_SCALE * __half2float(sg[j])), limit);
                        const float uu2 = fminf(fmaxf(bf16r(w[j] * HAD_SCALE * __half2float(su[j])), -limit), limit);
                        const float a = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu2);
                        v[j] = a * __half2float(sdd[j]);
                    }
                    fast2::fwht_row(v, lane);
                    half2* o = reinterpret_cast<half2*>(xd + (size_t)row * N + nb * 128 + c0);
                    o[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                    o[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                } else {
                    const half* sv = sv0 + (size_t)e * N + nb * 128 + c0;
                    float4 o;
                    o.x = v[0] * HAD_SCALE * __half2float(sv[0]);
                    o.y = v[1] * HAD_SCALE * __half2float(sv[1]);
                    o.z = v[2] * HAD_SCALE * __half2float(sv[2]);
                    o.w = v[3] * HAD_SCALE * __half2float(sv[3]);
                    *reinterpret_cast<float4*>(y + (size_t)row * N + nb * 128 + c0) = o;
                }
            }
        }
    }
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX, int MINB>
void launch(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const half* sv0,
            const half* sv1, const half* sd, half* xd, float* y, int K, int N, int slots, float limit, bool ticket) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>;
    auto kern = expert_kernel<MATS, MTL, NG, KS, NSA, NGR, SHX, MINB>;
    static int per_sm = 0;
    if (per_sm == 0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, C::THREADS, C::SMEM));
        TORCH_CHECK(per_sm > 0, "fat experts: the configuration does not fit an SM");
    }
    const int maxu = (int)uids.size(0), maxm = (int)members.size(1);
    TORCH_CHECK(maxu <= fast2::MAXU, "too many distinct experts");
    TORCH_CHECK((K / 16) % KS == 0 && N % 128 == 0, "fat experts: K % (16 KS), N % 128");
    auto stream = at::cuda::getCurrentCUDAStream();
    // plan[0] = items, plan[1 + u] = first pass of u (fast2's plan kernel), plan[maxu + 2] = the ticket counter
    at::Tensor plan = at::zeros({maxu + 3}, uids.options());
    fast2::plan_kernel<<<1, fast2::MAXU, 0, stream>>>(uids.data_ptr<int>(), ucount.data_ptr<int>(),
                                                      members.data_ptr<int>(), maxu, maxm, (int)T0.size(0), C::BM,
                                                      plan.data_ptr<int>());
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    kern<<<sms * per_sm, C::THREADS, C::SMEM, stream>>>(
        reinterpret_cast<const half*>(X0.data_ptr()), reinterpret_cast<const half*>(X1.data_ptr()),
        reinterpret_cast<const uint32_t*>(T0.data_ptr()), reinterpret_cast<const uint32_t*>(T1.data_ptr()),
        uids.data_ptr<int>(), members.data_ptr<int>(), plan.data_ptr<int>(),
        ticket ? plan.data_ptr<int>() + maxu + 2 : nullptr, K, N, maxm, slots, maxu, sv0, sv1, sd, xd, y, limit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// rot_in for one matrix (the gate's sign vector; used when gate and up share it): exl3.cu rot_in_kernel's code for
// mat 0, 8 warps a block (one (pair, 128-block of K) a warp, as there), so Xg gets rot_in's bits.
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

__global__ void __launch_bounds__(256) rot_in1_kernel(const __nv_bfloat16* __restrict__ x, int x_stride,
                                                      const int* __restrict__ pick, const half* __restrict__ suh0,
                                                      half* __restrict__ out0, int K, int slots, int items) {
    const int item = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (item >= items) return;                     // warp-uniform
    const int KB = K / 128;
    const int p = item / KB, blk = item % KB;
    const int row = p / slots, slot = p % slots;
    if (slot == slots - 1) return;
    const int lane = threadIdx.x & 31;
    const int e = pick[row * slots + slot];
    const half* suh = suh0 + (size_t)e * K + blk * 128 + 4 * lane;
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(suh[j]);
    fwht128(v, lane);
    half* o = out0 + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// (MTL, NG, KS, NSA, NGR) as fast2's configurations (the tiling of a pass is the same; the choice is free).
#define FAT_GU 2, 8, 4
#define FAT_DN 2, 8, 4
#define FAT_DN_LARGE 2, 16, 2

}  // namespace fat

namespace fat {
// 2 CTAs an SM when two fit the shared memory (102,400 B an SM, 1 KB reserved a CTA, ~0.3 KB static)
template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX>
constexpr int minb() {
    return 2 * (Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>::SMEM + 1024 + 512) <= 102400 ? 2 : 1;
}
}  // namespace fat

// -- once (patches/0260, GLM53_TF_FAST_EXPERTS=once): fat with TWO work items a CTA that share their trellis decode --
// How often fat decodes a weight tile: an item is (distinct expert u, pass of BM members, 128-column block nb), and
// each warp decodes its own MTL column tiles of the item into registers once, for the item's BM members (the decoded
// fragment is the mma A operand of all NG n8 groups). So a tile is decoded ceil(n_u / BM) times a chunk: gate/up
// BM = 64, down BM = 64 (128 from 4096 rows). With top-8 of 288 experts, n_u ~ 8 C / 288: C = 1024 decodes every tile
// once already; 2048 1.15x (uniform) / 1.44x (skewed); 4096 1.75 / 1.96x; 8192 3.34 / 3.44x (gate/up 4.0, down 2.0).
// A CTA cannot hold more members' accumulators than fat's two CTAs an SM already do (gate/up: 2 x 64 members x 256
// fp32 columns = 128 KB of registers, half the register file; the chain over K must stay whole for fat's bits), so
// the decode is shared ACROSS the two items an SM holds instead:
//
//   * a CTA is two fat CTAs ("halves", 2 x 8 warps for gate/up, 2 x 4 for down) that claim one unit;
//   * a PAIR unit is passes 2q and 2q + 1 of the same (u, nb): the halves multiply the same weight tiles by different
//     members, so warp (h, mat, slice) decodes only the column tiles l = 2i + h of its MTL, hands them to its partner
//     warp (1 - h, mat, slice) through a 2 x 512 B shared buffer, and takes the partner's (one 64-thread named barrier a
//     k tile). The words are loaded once for both halves;
//   * a SPLIT unit is one pass and two adjacent column blocks nb, nb + 1 (an expert's last odd pass, or every pass with
//     GLM53_TF_ONCE_PAIR=0): each half decodes its own tiles as fat does, and the halves share the member rows of the
//     stage (loaded once instead of twice);
//   * units come from a plan kernel (per expert: P / 2 pair passes x NBLK units, then the odd pass as ceil(NBLK / 2)
//     split units) and are claimed by ticket; nb is fastest, so the units of a pass run together (rows from L2).
//
// Decodes a tile a chunk: ceil(P / 2) instead of P (8192 rows: gate/up 4.0 -> 2.0, down 2.0 -> 1.0; see the table
// in PATCHES 0260). Shared memory: 3 stages of max(2 row sets + 1 word set, 1 row set + 2 word sets) + the exchange
// buffer: gate/up (shared input) 3 x 24 + 16 = 88 KB, down 68 / 62 KB, one CTA of 16 / 8 warps an SM (fat: two of
// 8 / 4). The epilogue (both halves' fp32 rows) reuses the ring.
//
// Exactness: fat == fast2 == v1 BIT FOR BIT carries over. Every output element is the same chain of m16n8k16 mma over
// ascending k tiles with the same A fragment (decode_tile of the same word is a pure function: the partner's decode is
// the value this warp would have computed) and the same B values (the row stage holds the same fp16 rows), then fat's
// transforms and epilogue code. Which unit kind covers an item, which half, which CTA, and the ticket order only move
// data. Row-independent (patches/0085): a pair's outputs depend only on its own row; the member counts decide only
// how items are grouped into units and which B columns are zero-filled. Deterministic: no atomics on data.
namespace once {

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX>
struct Cfg {
    static constexpr int BM = NG * 8, WPM = NB / MTL, HW = MATS * WPM, W = 2 * HW, THREADS = W * 32;
    static constexpr int XM = SHX ? 1 : MATS;                       // matrices of member rows in a stage
    static constexpr int CPR = KS * 2, LDA = KS * 16;               // fat's swizzled rows
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr int XF = MTL / 2;                              // fragments a warp decodes for its partner
    static constexpr size_t ROWS = (size_t)XM * BM * LDA * sizeof(half);            // one pass's rows of a stage
    static constexpr size_t WSET = (size_t)MATS * KS * NB * 32 * sizeof(uint32_t);  // one column block's words
    static constexpr size_t STAGE = 2 * ROWS + WSET > ROWS + 2 * WSET ? 2 * ROWS + WSET : ROWS + 2 * WSET;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t XBUF = (size_t)2 * W * XF * 32 * sizeof(uint4);       // [k tile parity][warp][XF][lane]
    static constexpr size_t EPI_H = (size_t)MATS * ER * LDE * sizeof(float);      // one half's epilogue rows
    static constexpr size_t SMEM = RING + XBUF > 2 * EPI_H ? RING + XBUF : 2 * EPI_H;
    static_assert(MTL % 2 == 0, "a pair splits each warp's column tiles in two");
    static_assert(ROWS % 16 == 0 && WSET % 16 == 0 && STAGE % 16 == 0 && EPI_H % 16 == 0, "16-byte alignment");
    static_assert(HW <= 15, "named barriers 1 .. HW (0 is __syncthreads)");
};

__device__ __forceinline__ void pair_sync(int id) { asm volatile("bar.sync %0, 64;\n" ::"r"(id) : "memory"); }

// plan[0] = units in all; plan[1 + u] = the first unit of distinct expert u (plan[1 + maxu] = plan[0]);
// plan[2 + maxu + u] = u's passes of BM members; plan[2 + 2 maxu] = the ticket counter (zeroed by the host).
// Units of u: pair units (passes 2q, 2q + 1; one column block) q < P / 2, nb fastest; then split units (one pass, column
// blocks 2c and 2c + 1) for the odd last pass, or for every pass when pair == 0.
__global__ void plan_kernel(const int* __restrict__ uids, const int* __restrict__ ucount,
                            const int* __restrict__ members, int maxu, int maxm, int E, int BM, int nblk, int pair,
                            int* __restrict__ plan) {
    __shared__ int sc[fast2::MAXU];
    const int u = threadIdx.x;
    int passes = 0;
    if (u < maxu && u < ucount[0] && uids[u] < E) {
        const int* m = members + (size_t)u * maxm;
        int lo = 0, hi = maxm;                     // members come first: the count is the first -1
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (m[mid] >= 0) lo = mid + 1; else hi = mid;
        }
        passes = (lo + BM - 1) / BM;
    }
    const int pairs = pair ? passes / 2 : 0;
    sc[u] = pairs * nblk + (passes - 2 * pairs) * ((nblk + 1) / 2);
    if (u < maxu) plan[2 + maxu + u] = passes;
    __syncthreads();
    for (int d = 1; d < fast2::MAXU; d <<= 1) {
        const int v = u >= d ? sc[u - d] : 0;
        __syncthreads();
        sc[u] += v;
        __syncthreads();
    }
    if (u < maxu) plan[2 + u] = sc[u];
    if (u == 0) {
        plan[1] = 0;
        plan[0] = sc[maxu - 1];
    }
}

// PROBE (timing only, never used for outputs): 1 = no trellis decode (the raw word as the A fragment), 2 = no mma
template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX, int PROBE>
__global__ void __launch_bounds__(Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>::THREADS, 1) expert_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ uids, const int* __restrict__ members,
    const int* __restrict__ plan, int* __restrict__ ticket, int K, int N, int maxm, int slots, int maxu, int pair,
    const half* __restrict__ sv0, const half* __restrict__ sv1, const half* __restrict__ sd, half* __restrict__ xd,
    float* __restrict__ y, float limit) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>;
    constexpr int W = C::W, HW = C::HW, THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER,
                  CPR = C::CPR, XF = C::XF;
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0, "n groups in pairs");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* xbuf = reinterpret_cast<uint4*>(smem + C::RING);
    __shared__ int rows_sh[2 * BM];                          // [half][BM] pair rows (-1: none)
    __shared__ int item_sh, u_sh, cnt_sh[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = warp / HW, hw = warp % HW;                 // half, warp within the half (fat's warp index)
    const int mat = hw / C::WPM, slice = hw % C::WPM;        // columns slice * 16 MTL .. + 16 MTL of the item
    const int xmat = SHX ? 0 : mat;
    const int partner = (1 - h) * HW + hw;                   // the other half's warp with the same columns
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4, S = KT / KS, NBLK = N / 128, HB = (NBLK + 1) / 2;
    const int total = plan[0];
    const int lr = (lane & 7) + ((lane >> 4) << 3);
    const int lc = (lane >> 3) & 1;

    int u = 0;                                               // thread 0: the distinct expert of the last unit
    int next = blockIdx.x;
    for (;;) {
        __syncthreads();                                     // the previous unit is done with rows_sh / smem
        if (threadIdx.x == 0) {
            const int it = ticket ? atomicAdd(ticket, 1) : next;
            item_sh = it;
            if (it < total) {
                while (u + 1 < maxu && __ldg(plan + 2 + u) <= it) ++u;     // units ascend per CTA
                u_sh = u;
            }
            cnt_sh[0] = cnt_sh[1] = 0;
        }
        next += gridDim.x;
        __syncthreads();
        const int item = item_sh;
        if (item >= total) break;
        const int uu = u_sh, e = uids[uu], P = plan[2 + maxu + uu];
        const int j = item - plan[1 + uu];
        const int pairs = pair ? P / 2 : 0;
        const bool paired = j < pairs * NBLK;                // CTA-uniform
        int pass0, pass1, nb0, nb1;
        if (paired) {
            pass0 = 2 * (j / NBLK);
            pass1 = pass0 + 1;
            nb0 = nb1 = j % NBLK;
        } else {
            const int j2 = j - pairs * NBLK;
            pass0 = pass1 = 2 * pairs + j2 / HB;
            nb0 = 2 * (j2 % HB);
            nb1 = nb0 + 1;
        }
        const bool valid1 = nb1 < NBLK;                      // an odd NBLK's last split unit has one column block
        if (!valid1) nb1 = nb0;                              // (loads stay in range; half 1 has no members)
        for (int i = threadIdx.x; i < 2 * BM; i += THREADS) {
            const int hh = i >= BM, r = i - hh * BM;
            const int m = (hh ? pass1 : pass0) * BM + r;
            const int code = m < maxm ? members[(size_t)uu * maxm + m] : -1;
            rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
            if (code >= 0) atomicMax(&cnt_sh[hh], r + 1);
        }
        __syncthreads();
        const int cnt = (h == 0 || valid1) ? cnt_sh[h] : 0;  // this half's members (they come first)
        const int nb = h ? nb1 : nb0;
        const int nrs = paired ? 2 : 1;                      // row sets in a stage (split: the halves share pass0's)
        const size_t rows_bytes = (size_t)nrs * C::ROWS;

        // stage s: the member rows' k range (both passes of a pair, or the one pass of a split unit), zero-filled past
        // the last member, then the trellis words of k tiles s KS .. s KS + KS - 1 (one column block, or two)
        auto load_stage = [&](int s) {
            unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
            half* ra = reinterpret_cast<half*>(st);
            const int k0 = s * KS * 16, RR = nrs * BM;
            for (int i = threadIdx.x; i < C::XM * RR * CPR; i += THREADS) {
                const int m = i / (RR * CPR), r = (i / CPR) % RR, c = i % CPR;
                const int row = rows_sh[r];
                const half* src = (m ? X1 : X0) + (size_t)(row < 0 ? 0 : row) * K + k0 + c * 8;
                fast2::cp_async16(ra + ((size_t)m * RR + r) * LDA + fat::swz<CPR>(r, c) * 8, src, row >= 0);
            }
            uint32_t* rw = reinterpret_cast<uint32_t*>(st + rows_bytes);
            const int wch = (3 - nrs) * MATS * KS * NB * 8;  // 16-byte chunks: 8 a 16 x 16 tile
            for (int i = threadIdx.x; i < wch; i += THREADS) {
                const int q = i & 7, n = (i >> 3) % NB, kk = (i / (8 * NB)) % KS, m = (i / (8 * NB * KS)) % MATS;
                const int js = i / (8 * NB * KS * MATS);
                const uint32_t* src = (m ? T1 : T0) +
                                      (((size_t)e * KT + s * KS + kk) * NTILES + (js ? nb1 : nb0) * NB + n) * 32 + q * 4;
                fast2::cp_async16(rw + (((js * MATS + m) * KS + kk) * NB + n) * 32 + q * 4, src, true);
            }
        };

        float acc[MTL][NG][4];
#pragma unroll
        for (int l = 0; l < MTL; ++l)
#pragma unroll
            for (int n = 0; n < NG; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

#pragma unroll
        for (int s = 0; s < NSA - 1; ++s) {
            if (s < S) load_stage(s);
            fast2::cp_commit();
        }
        fast2::cp_wait<NSA - 2>();
        __syncthreads();
        const size_t a_off = (size_t)(xmat * nrs * BM + (paired ? h * BM : 0)) * LDA;
        const size_t w_off = (size_t)((paired ? 0 : h) * MATS + mat) * KS * NB * 32 + slice * MTL * 32 + lane;
        for (int s = 0; s < S; ++s) {
            if (s + NSA - 1 < S) load_stage(s + NSA - 1);
            fast2::cp_commit();
            const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
            const half* A = reinterpret_cast<const half*>(st) + a_off;
            const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + rows_bytes) + w_off;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                uint32_t af[MTL][4];
                if (paired) {
                    // decode column tiles 2i + h, hand them over, take the partner's 2i + 1 - h
                    uint4* xb = xbuf + (size_t)((s * KS + kk) & 1) * W * XF * 32;
                    uint32_t mine[XF][4], theirs[XF][4];
#pragma unroll
                    for (int i = 0; i < XF; ++i) {
                        uint32_t b0[2], b1[2];
                        const uint32_t w = Wd[(kk * NB + 2 * i + h) * 32];
                        if (PROBE == 1) {
                            b0[0] = b0[1] = b1[0] = b1[1] = w;
                        } else {
                            decode_tile(w, lane, b0, b1);
                        }
                        mine[i][0] = b0[0]; mine[i][1] = b1[0]; mine[i][2] = b0[1]; mine[i][3] = b1[1];
                        xb[(warp * XF + i) * 32 + lane] = make_uint4(mine[i][0], mine[i][1], mine[i][2], mine[i][3]);
                    }
                    pair_sync(1 + hw);
#pragma unroll
                    for (int i = 0; i < XF; ++i) {
                        const uint4 f = xb[(partner * XF + i) * 32 + lane];
                        theirs[i][0] = f.x; theirs[i][1] = f.y; theirs[i][2] = f.z; theirs[i][3] = f.w;
                    }
#pragma unroll
                    for (int i = 0; i < XF; ++i)
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            af[2 * i][c] = h ? theirs[i][c] : mine[i][c];
                            af[2 * i + 1][c] = h ? mine[i][c] : theirs[i][c];
                        }
                } else {
#pragma unroll
                    for (int l = 0; l < MTL; ++l) {
                        uint32_t b0[2], b1[2];
                        const uint32_t w = Wd[(kk * NB + l) * 32];
                        if (PROBE == 1) {
                            b0[0] = b0[1] = b1[0] = b1[1] = w;
                        } else {
                            decode_tile(w, lane, b0, b1);
                        }
                        af[l][0] = b0[0]; af[l][1] = b1[0]; af[l][2] = b0[1]; af[l][3] = b1[1];
                    }
                }
                const int chunk = fat::swz<CPR>(lr, kk * 2 + lc);
#pragma unroll
                for (int np = 0; np < NG / 2; ++np) {
                    if (PROBE != 2 && 16 * np < cnt) {           // warp-uniform
                        uint32_t b[4];
                        fast2::ldsm4(b, A + (16 * np + lr) * LDA + chunk * 8);
#pragma unroll
                        for (int l = 0; l < MTL; ++l) {
                            mma16816(acc[l][2 * np], af[l], b[0], b[1]);
                            mma16816(acc[l][2 * np + 1], af[l], b[2], b[3]);
                        }
                    }
                }
                if (PROBE == 2) {                                // keep the decode alive
#pragma unroll
                    for (int l = 0; l < MTL; ++l) acc[l][0][0] += __uint_as_float(af[l][0] ^ af[l][1] ^ af[l][2] ^ af[l][3]);
                }
            }
            fast2::cp_wait<NSA - 2>();
            __syncthreads();
        }

        // epilogue: fat's, per half (its own fp32 rows in smem; ER rows a round, one warp of the half a row)
        float* ep = reinterpret_cast<float*>(smem + h * C::EPI_H);
        const int* rows_h = rows_sh + h * BM;                // split units: both halves hold pass0's rows
#pragma unroll
        for (int rd = 0; rd < C::ROUNDS; ++rd) {
            if (rd) __syncthreads();
            if (ER * rd < cnt) {
#pragma unroll
                for (int n = 0; n < NGR; ++n) {
                    const int ng = rd * NGR + n;
                    float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                    for (int l = 0; l < MTL; ++l) {
                        E[l * 16] = acc[l][ng][0];
                        E[LDE + l * 16] = acc[l][ng][1];
                        E[l * 16 + 8] = acc[l][ng][2];
                        E[LDE + l * 16 + 8] = acc[l][ng][3];
                    }
                }
            }
            __syncthreads();
            for (int r = hw; r < ER && ER * rd + r < cnt; r += HW) {
                const int row = rows_h[ER * rd + r];
                const int c0 = 4 * lane;
                float v[4];
                *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
                fast2::fwht_row(v, lane);
                if constexpr (MATS == 2) {
                    float w[4];
                    *reinterpret_cast<float4*>(w) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                    fast2::fwht_row(w, lane);
                    const half* sg = sv0 + (size_t)e * N + nb * 128 + c0;
                    const half* su = sv1 + (size_t)e * N + nb * 128 + c0;
                    const half* sdd = sd + (size_t)e * N + nb * 128 + c0;
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const float gg = fminf(bf16r(v[jj] * HAD_SCALE * __half2float(sg[jj])), limit);
                        const float uu2 = fminf(fmaxf(bf16r(w[jj] * HAD_SCALE * __half2float(su[jj])), -limit), limit);
                        const float a = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu2);
                        v[jj] = a * __half2float(sdd[jj]);
                    }
                    fast2::fwht_row(v, lane);
                    half2* o = reinterpret_cast<half2*>(xd + (size_t)row * N + nb * 128 + c0);
                    o[0] = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                    o[1] = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                } else {
                    const half* sv = sv0 + (size_t)e * N + nb * 128 + c0;
                    float4 o;
                    o.x = v[0] * HAD_SCALE * __half2float(sv[0]);
                    o.y = v[1] * HAD_SCALE * __half2float(sv[1]);
                    o.z = v[2] * HAD_SCALE * __half2float(sv[2]);
                    o.w = v[3] * HAD_SCALE * __half2float(sv[3]);
                    *reinterpret_cast<float4*>(y + (size_t)row * N + nb * 128 + c0) = o;
                }
            }
        }
    }
}

template <int MATS, int MTL, int NG, int KS, int NSA, int NGR, bool SHX, int PROBE>
void launch(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const half* sv0,
            const half* sv1, const half* sd, half* xd, float* y, int K, int N, int slots, float limit, bool ticket,
            bool pair) {
    using C = Cfg<MATS, MTL, NG, KS, NSA, NGR, SHX>;
    auto kern = expert_kernel<MATS, MTL, NG, KS, NSA, NGR, SHX, PROBE>;
    static int per_sm = 0;
    if (per_sm == 0) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::SMEM));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, C::THREADS, C::SMEM));
        TORCH_CHECK(per_sm > 0, "once experts: the configuration does not fit an SM");
    }
    const int maxu = (int)uids.size(0), maxm = (int)members.size(1);
    TORCH_CHECK(maxu <= fast2::MAXU, "too many distinct experts");
    TORCH_CHECK((K / 16) % KS == 0 && N % 128 == 0, "once experts: K % (16 KS), N % 128");
    auto stream = at::cuda::getCurrentCUDAStream();
    at::Tensor plan = at::zeros({2 * maxu + 3}, uids.options());
    plan_kernel<<<1, fast2::MAXU, 0, stream>>>(uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(),
                                               maxu, maxm, (int)T0.size(0), C::BM, N / 128, pair ? 1 : 0,
                                               plan.data_ptr<int>());
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    kern<<<sms * per_sm, C::THREADS, C::SMEM, stream>>>(
        reinterpret_cast<const half*>(X0.data_ptr()), reinterpret_cast<const half*>(X1.data_ptr()),
        reinterpret_cast<const uint32_t*>(T0.data_ptr()), reinterpret_cast<const uint32_t*>(T1.data_ptr()),
        uids.data_ptr<int>(), members.data_ptr<int>(), plan.data_ptr<int>(),
        ticket ? plan.data_ptr<int>() + 2 * maxu + 2 : nullptr, K, N, maxm, slots, maxu, pair ? 1 : 0, sv0, sv1, sd, xd,
        y, limit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// (MTL, NG, KS, NSA, NGR) a half: fat's tilings (the same bits whatever the choice). Gate/up with its own up input
// takes 2-k-tile stages (two row matrices a stage would not fit with 4).
#define ONCE_GU_SHX 2, 8, 4, 3, 4
#define ONCE_GU_OWN 2, 8, 2, 3, 4
#define ONCE_DN 2, 8, 4, 3, 8
#define ONCE_DN_LARGE 2, 16, 2, 3, 8

}  // namespace once

constexpr int GATEUP_KS = 2;     // 2 matrices x 2 k tiles x 8 n tiles a slab (one row a warp): 16 KB a buffer
constexpr int DOWN_KS = 4;       // 1 matrix x 4 k tiles x 8 n tiles (one row a warp): 16 KB a buffer

}  // namespace

// Xd [P, N] fp16 for every routed pair of the window's distinct experts (``gateup_kernel``). K: the model width, N:
// the rank's expert width.
void exl3_fast_gateup_cuda(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                           const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members,
                           const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd,
                           int64_t K, int64_t N, int64_t slots, double limit) {
    const int maxm = (int)members.size(1);
    const int64_t E = TG.size(0);
    TORCH_CHECK(N % 128 == 0 && (K / 16) % GATEUP_KS == 0 && K % 16 == 0, "fast gate/up: N % 128, K % 32");
    TORCH_CHECK(uids.size(0) <= 65535, "too many distinct experts");
    if (fast2::enabled()) {
        fast2::launch<2, FAST2_GU>(XG, XU, TG, TU, uids, ucount, members, reinterpret_cast<const half*>(svh_g.data_ptr()),
                                   reinterpret_cast<const half*>(svh_u.data_ptr()),
                                   reinterpret_cast<const half*>(suh_d.data_ptr()), reinterpret_cast<half*>(xd.data_ptr()),
                                   nullptr, (int)K, (int)N, (int)slots, (float)limit);
        return;
    }
    dim3 grid((unsigned)(N / 128), (unsigned)uids.size(0));
    gateup_kernel<GATEUP_KS><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(XG.data_ptr()), reinterpret_cast<const half*>(XU.data_ptr()),
        reinterpret_cast<const uint32_t*>(TG.data_ptr()), reinterpret_cast<const uint32_t*>(TU.data_ptr()),
        uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(),
        reinterpret_cast<const half*>(svh_g.data_ptr()), reinterpret_cast<const half*>(svh_u.data_ptr()),
        reinterpret_cast<const half*>(suh_d.data_ptr()), reinterpret_cast<half*>(xd.data_ptr()), (int)K, (int)N, maxm,
        (int)slots, (int)E, (float)limit);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Y [P, N] fp32 (this rank's share of each routed pair's output, ``down_kernel``). K: the rank's expert width, N: the
// model width.
void exl3_fast_down_cuda(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
                         const at::Tensor& members, const at::Tensor& svh_d, at::Tensor& y, int64_t K, int64_t N,
                         int64_t slots) {
    const int maxm = (int)members.size(1);
    const int64_t E = TD.size(0);
    TORCH_CHECK(N % 128 == 0 && (K / 16) % DOWN_KS == 0 && K % 16 == 0, "fast down: N % 128, K % 64");
    TORCH_CHECK(uids.size(0) <= 65535, "too many distinct experts");
    if (fast2::enabled()) {
        const half* sv = reinterpret_cast<const half*>(svh_d.data_ptr());
        if (members.size(1) >= 4096)
            fast2::launch<1, FAST2_DN_LARGE>(XD, XD, TD, TD, uids, ucount, members, sv, sv, sv, nullptr,
                                             y.data_ptr<float>(), (int)K, (int)N, (int)slots, 0.f);
        else
            fast2::launch<1, FAST2_DN>(XD, XD, TD, TD, uids, ucount, members, sv, sv, sv, nullptr, y.data_ptr<float>(),
                                       (int)K, (int)N, (int)slots, 0.f);
        return;
    }
    dim3 grid((unsigned)(N / 128), (unsigned)uids.size(0));
    down_kernel<DOWN_KS><<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(XD.data_ptr()), reinterpret_cast<const uint32_t*>(TD.data_ptr()),
        uids.data_ptr<int>(), ucount.data_ptr<int>(), members.data_ptr<int>(),
        reinterpret_cast<const half*>(svh_d.data_ptr()), y.data_ptr<float>(), (int)K, (int)N, maxm, (int)slots, (int)E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// patches/0170: the fat variant of exl3_fast_gateup_cuda / exl3_fast_down_cuda (same arguments and outputs, same bits;
// ``shared_x``: XU is not read, both matrices multiply XG; ``stages``: 3 or 4; ``ticket``: dynamic item claiming).
void exl3_fat_gateup_cuda(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                          const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members,
                          const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd,
                          int64_t K, int64_t N, int64_t slots, double limit, bool shared_x, int64_t stages,
                          bool ticket) {
    TORCH_CHECK(N % 128 == 0 && K % 64 == 0, "fat gate/up: N % 128, K % 64");
    TORCH_CHECK(stages == 3 || stages == 4, "fat gate/up: 3 or 4 stages");
    const half* sg = reinterpret_cast<const half*>(svh_g.data_ptr());
    const half* su = reinterpret_cast<const half*>(svh_u.data_ptr());
    const half* sd = reinterpret_cast<const half*>(suh_d.data_ptr());
    half* o = reinterpret_cast<half*>(xd.data_ptr());
#define FAT_GU_LAUNCH(NSA, SHX)                                                                                     \
    fat::launch<2, FAT_GU, NSA, 4, SHX, fat::minb<2, FAT_GU, NSA, 4, SHX>()>(                                      \
        XG, SHX ? XG : XU, TG, TU, uids, ucount, members, sg, su, sd, o, nullptr, (int)K, (int)N, (int)slots,      \
        (float)limit, ticket)
    if (stages == 3) {
        if (shared_x) FAT_GU_LAUNCH(3, true); else FAT_GU_LAUNCH(3, false);
    } else {
        if (shared_x) FAT_GU_LAUNCH(4, true); else FAT_GU_LAUNCH(4, false);
    }
#undef FAT_GU_LAUNCH
}

void exl3_fat_down_cuda(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
                        const at::Tensor& members, const at::Tensor& svh_d, at::Tensor& y, int64_t K, int64_t N,
                        int64_t slots, int64_t stages, bool ticket) {
    TORCH_CHECK(N % 128 == 0 && K % 64 == 0, "fat down: N % 128, K % 64");
    TORCH_CHECK(stages == 3 || stages == 4, "fat down: 3 or 4 stages");
    const half* sv = reinterpret_cast<const half*>(svh_d.data_ptr());
    float* out = y.data_ptr<float>();
    const bool large = members.size(1) >= 4096;       // fast2's switch (same bits either way)
#define FAT_DN_LAUNCH(CFG, NSA)                                                                                     \
    fat::launch<1, CFG, NSA, 8, false, fat::minb<1, CFG, NSA, 8, false>()>(                                        \
        XD, XD, TD, TD, uids, ucount, members, sv, sv, sv, nullptr, out, (int)K, (int)N, (int)slots, 0.f, ticket)
    if (large) {
        if (stages == 3) FAT_DN_LAUNCH(FAT_DN_LARGE, 3); else FAT_DN_LAUNCH(FAT_DN_LARGE, 4);
    } else {
        if (stages == 3) FAT_DN_LAUNCH(FAT_DN, 3); else FAT_DN_LAUNCH(FAT_DN, 4);
    }
#undef FAT_DN_LAUNCH
}

// Xg only (``fat::rot_in1_kernel``: rot_in's code for the gate's sign vector), for gate and up sharing it.
void exl3_rot_in1_cuda(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0,
                       at::Tensor& out0, int64_t rows, int64_t K, int64_t slots) {
    TORCH_CHECK(K % 128 == 0, "rot_in1: K % 128");
    const int64_t items = rows * slots * (K / 128);
    if (items == 0) return;
    TORCH_CHECK(items < (int64_t)1 << 31, "rot_in1: too many items");
    fat::rot_in1_kernel<<<(unsigned)((items + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x_stride, pick.data_ptr<int>(),
        reinterpret_cast<const half*>(suh0.data_ptr()), reinterpret_cast<half*>(out0.data_ptr()), (int)K, (int)slots,
        (int)items);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// patches/0260: the once variant of exl3_fat_gateup_cuda / exl3_fat_down_cuda (same arguments and outputs, same bits;
// ``pair``: two passes of an expert share a decode (0: every unit is two column blocks of one pass); ``probe``: timing
// only, 1 = no trellis decode, 2 = no mma -- the outputs are then garbage).
void exl3_once_gateup_cuda(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                           const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members,
                           const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd,
                           int64_t K, int64_t N, int64_t slots, double limit, bool shared_x, bool ticket, bool pair,
                           int64_t probe) {
    TORCH_CHECK(N % 128 == 0 && K % 64 == 0, "once gate/up: N % 128, K % 64");
    TORCH_CHECK(probe >= 0 && probe <= 2 && (probe == 0 || shared_x), "once gate/up: probe 0-2 (with the shared input)");
    const half* sg = reinterpret_cast<const half*>(svh_g.data_ptr());
    const half* su = reinterpret_cast<const half*>(svh_u.data_ptr());
    const half* sd = reinterpret_cast<const half*>(suh_d.data_ptr());
    half* o = reinterpret_cast<half*>(xd.data_ptr());
#define ONCE_GU_LAUNCH(CFG, SHX, PROBE)                                                                             \
    once::launch<2, CFG, SHX, PROBE>(XG, SHX ? XG : XU, TG, TU, uids, ucount, members, sg, su, sd, o, nullptr,      \
                                     (int)K, (int)N, (int)slots, (float)limit, ticket, pair)
    if (!shared_x) ONCE_GU_LAUNCH(ONCE_GU_OWN, false, 0);
    else if (probe == 1) ONCE_GU_LAUNCH(ONCE_GU_SHX, true, 1);
    else if (probe == 2) ONCE_GU_LAUNCH(ONCE_GU_SHX, true, 2);
    else ONCE_GU_LAUNCH(ONCE_GU_SHX, true, 0);
#undef ONCE_GU_LAUNCH
}

void exl3_once_down_cuda(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
                         const at::Tensor& members, const at::Tensor& svh_d, at::Tensor& y, int64_t K, int64_t N,
                         int64_t slots, bool ticket, bool pair, int64_t probe) {
    TORCH_CHECK(N % 128 == 0 && K % 64 == 0, "once down: N % 128, K % 64");
    TORCH_CHECK(probe >= 0 && probe <= 2, "once down: probe 0-2");
    const half* sv = reinterpret_cast<const half*>(svh_d.data_ptr());
    float* out = y.data_ptr<float>();
    const bool large = members.size(1) >= 4096;       // fast2's switch (same bits either way)
#define ONCE_DN_LAUNCH(CFG, PROBE)                                                                                  \
    once::launch<1, CFG, false, PROBE>(XD, XD, TD, TD, uids, ucount, members, sv, sv, sv, nullptr, out, (int)K,     \
                                       (int)N, (int)slots, 0.f, ticket, pair)
    if (large) {
        if (probe == 1) ONCE_DN_LAUNCH(ONCE_DN_LARGE, 1);
        else if (probe == 2) ONCE_DN_LAUNCH(ONCE_DN_LARGE, 2);
        else ONCE_DN_LAUNCH(ONCE_DN_LARGE, 0);
    } else {
        if (probe == 1) ONCE_DN_LAUNCH(ONCE_DN, 1);
        else if (probe == 2) ONCE_DN_LAUNCH(ONCE_DN, 2);
        else ONCE_DN_LAUNCH(ONCE_DN, 0);
    }
#undef ONCE_DN_LAUNCH
}
