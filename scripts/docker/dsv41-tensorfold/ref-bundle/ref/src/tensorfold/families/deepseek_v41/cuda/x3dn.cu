// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Dense EXL3 linears (dense.py, TF_DSV41_DENSE), v2: upstream's grid shape (one program a 128-column strip x K
// split) with the x3ld load path (16-byte cp.async into a PD-deep shared-memory ring a warp, the input fragments
// cp.async too), PDL (a program's first weights requested before griddepcontrol.wait), and few K splits chosen a
// shape (dense.split_of: none where N alone fills the GPU). One launch runs up to MAXSEG matrices of one width.
//
// v1 (persistent CTAs over 16-step atoms from a work counter) measured 9-24% SLOWER than upstream in the engine
// (G9-RESULTS section 2): 16-20 partials a strip, each with a fence, two atomics and a last-arriver sum, against
// upstream's 8 (1 for wq_b). v2 has one reduction a program: the 4 warps in shared memory, and only with SK > 1 one
// Z partial + one arrival atomic, the last split summing the SK partials.
//
// The arithmetic (the bits' parameters: K and SK, both the matrix's): split s of a strip = k steps
// [s KT / SK, (s + 1) KT / SK); warp w of its program walks the quarter [lo + w L / 4, lo + (w + 1) L / 4) as one
// mma.m16n8k16 chain (ascending k, from +0.0), decode.cuh's decode; the 4 warps added in warp order; the SK split
// partials in split order; upstream's epilogue (fwht128, * 1/sqrt(128), * svh) and output rounding. Rows never mix:
// row invariance, batched == alone, a matrix's bits in any group.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#ifndef DSV41_X3DN_NO_TORCH       // the kernels alone (tests/test_dsv41_dense_compile.py: nvcc, no torch)
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif
#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include "decode.cuh"

using namespace tf_exl3;

namespace dsv41_x3dn {

constexpr int MAXSEG = 8;
constexpr int W = 4;                 // warps a CTA
constexpr int RB = 4;                // rows a reduction round (one a warp)
enum DType : int { F16 = 0, BF16 = 1, F32 = 2 };

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

// upstream linear.cu's epilogue (no bias): H / sqrt(128), * svh
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// release / acquire at GPU scope (the arrival counters' pattern; lighter than __threadfence's fence.sc)
__device__ __forceinline__ void fence_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

__device__ __forceinline__ void cp16(uint32_t* dst, const uint32_t* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(src) : "memory");
}

__device__ __forceinline__ void cp4(uint32_t* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(d), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// -- the tables (kernel parameters: graph-capture safe) ----------------------------------------------------------------
struct RotSeg {
    const void* x;          // [M, K] rows at x + row * ld (fp16, bf16 or fp32)
    const half* suh;        // [K]
    half* xh;               // [M, K] fp16, contiguous
    long long ld;
    int K, x_dtype;
};
struct RotTable {
    RotSeg s[MAXSEG];
    int n;
};

struct Seg {
    const half* xh;          // [M, K] fp16 rotated input
    const uint32_t* T;       // trellis words, upstream's strips layout [N/128, K/16, 8, TW]
    const half* svh;         // [N]
    void* y;                 // element (row, col) at y + row * ld + col
    int* cnt;                // [passes, N / 128] strip arrivals (SK > 1), left zero
    long long stride_nb;     // words between 128-column strips
    int K, N, SK, p0, ld;    // SK: K splits of a strip (the shape's, dense.split_of); p0: first program
};
struct Table {
    Seg s[MAXSEG];
    int n, P;                // segments; programs of the launch
};

// the segment of program p: the last one with p0 <= p (unrolled selects: no local copy of the table)
__device__ __forceinline__ int seg_of(const Table& tab, int p) {
    int s = 0;
#pragma unroll
    for (int i = 1; i < MAXSEG; ++i)
        if (i < tab.n && p >= tab.s[i].p0) s = i;
    return s;
}

template <typename F>
__device__ __forceinline__ auto field(const Table& tab, int s, F f) -> decltype(f(tab.s[0])) {
    auto v = f(tab.s[0]);
#pragma unroll
    for (int i = 1; i < MAXSEG; ++i)
        if (i == s) v = f(tab.s[i]);
    return v;
}

template <int K2>
__device__ __forceinline__ void req_w(const uint32_t* T, int kt, uint32_t* dst, int lane) {
    constexpr int WORDS = 8 * tile_words<K2>();
    constexpr int NV = (WORDS + 127) / 128;
    const uint32_t* src = T + (size_t)kt * WORDS;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
        const int off = 128 * v + 4 * lane;
        if (WORDS % 128 == 0 || off < WORDS) cp16(dst + off, src + off);
    }
}

__device__ __forceinline__ void req_a(const half* x0, const half* x1, int kt, uint32_t* a) {
    const int k = kt * 16;
    cp4(a + 0, x0 + k);
    cp4(a + 1, x1 + k);
    cp4(a + 2, x0 + k + 8);
    cp4(a + 3, x1 + k + 8);
}

template <int K2>
__host__ __device__ constexpr int smem_words(int PD) {
    return W * PD * (8 * tile_words<K2>() + 128) + W * RB * 128;
}

// Program p: strip nb, K split `split` of its segment ((nb, split) = divmod(p - p0, SK): a strip's splits are
// consecutive programs, consecutive memory). Split s covers k steps [s KT / SK, (s + 1) KT / SK), warp w its quarter.
template <int K2, int PD>
__global__ void __launch_bounds__(W * 32, 3) dense_kernel(const Table tab, float* __restrict__ Z, int y_dtype,
                                                          int M) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>(), WORDS = 8 * TW;
    static_assert(PD >= 2 && PD <= 4, "PD 2-4");
    extern __shared__ __align__(16) uint32_t smem[];
    __shared__ int last;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    uint32_t* stage = smem + warp * PD * WORDS;
    uint32_t* astg = smem + W * PD * WORDS + warp * PD * 128;
    float* red = reinterpret_cast<float*>(smem + W * PD * (WORDS + 128));
    const int RP = min(M, 16), passes = (M + 15) >> 4;
    const int p = blockIdx.x, sg = seg_of(tab, p);
    const int K = field(tab, sg, [](const Seg& s) { return s.K; });
    const int SK = field(tab, sg, [](const Seg& s) { return s.SK; });
    const int q = p - field(tab, sg, [](const Seg& s) { return s.p0; });
    const int nb = q / SK, split = q - nb * SK, KT = K >> 4;
    const int ka = split * KT / SK, L = (split + 1) * KT / SK - ka;
    const int lo = ka + warp * L / W, n = ka + (warp + 1) * L / W - lo;
    const uint32_t* Ts = field(tab, sg, [](const Seg& s) { return s.T; }) +
                         (size_t)nb * field(tab, sg, [](const Seg& s) { return s.stride_nb; });
    const half* xh = field(tab, sg, [](const Seg& s) { return s.xh; });
    int wsel[LW];
    {
        int word, offset;
        lane_start<K2>(lane, word, offset);
#pragma unroll
        for (int qq = 0; qq < LW; ++qq) wsel[qq] = (word + qq) % TW;
    }

    for (int pass = 0; pass < passes; ++pass) {
        const int m0 = pass * 16, R = min(16, M - m0);
        const half* x0 = xh + (size_t)(m0 + (g < R ? g : R - 1)) * K + 2 * t;
        const half* x1 = xh + (size_t)(m0 + (g + 8 < R ? g + 8 : R - 1)) * K + 2 * t;
        // the ring's first PD steps: weights before griddepcontrol.wait (the previous kernel's tail), inputs after
#pragma unroll
        for (int d = 0; d < PD; ++d)
            if (d < n) req_w<K2>(Ts, lo + d, stage + d * WORDS, lane);
        if (pass == 0) pdl_wait();
#pragma unroll
        for (int d = 0; d < PD; ++d)
            if (d < n) req_a(x0, x1, lo + d, astg + d * 128 + 4 * lane);
        cp_commit();

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

#pragma unroll 1
        for (int i = 0; i < n; ++i) {
            const int slot = i % PD;
            if (i == 0) cp_wait<0>();
            else cp_wait<PD - 1>();
            __syncwarp();
            uint32_t w[8][LW];
            const uint32_t* st = stage + slot * WORDS;
#pragma unroll
            for (int j = 0; j < 8; ++j)
#pragma unroll
                for (int qq = 0; qq < LW; ++qq) w[j][qq] = st[j * TW + wsel[qq]];
            const uint4 av = *reinterpret_cast<const uint4*>(astg + slot * 128 + 4 * lane);
            const uint32_t a[4] = {av.x, av.y, av.z, av.w};
            __syncwarp();                    // every lane has read the slot: refill it
            if (i + PD < n) {
                req_w<K2>(Ts, lo + i + PD, stage + slot * WORDS, lane);
                req_a(x0, x1, lo + i + PD, astg + slot * 128 + 4 * lane);
            }
            cp_commit();
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t b0[2], b1[2];
                decode_lane<K2, 2>(w[j], lane, b0, b1);
                mma16816(acc[j][0], a, b0);
                mma16816(acc[j][1], a, b1);
            }
        }
        cp_wait<0>();

        // the warps' partials in warp order, RB rows a round (warp w sums row rlo + w)
        const int NB = field(tab, sg, [](const Seg& s) { return s.N; }) >> 7;
        const half* svh = field(tab, sg, [](const Seg& s) { return s.svh; });
        void* y = field(tab, sg, [](const Seg& s) { return s.y; });
        const int ld = field(tab, sg, [](const Seg& s) { return s.ld; });
        const int col0 = nb * 128;
        for (int rlo = 0; rlo < R; rlo += RB) {
            __syncthreads();
            const int gr = g - (rlo & 7);
            if (gr >= 0 && gr < RB) {
#pragma unroll
                for (int i = 0; i < 8; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(red + (warp * RB + gr) * 128 + col) =
                            rlo >= 8 ? make_float2(acc[i][h][2], acc[i][h][3])
                                     : make_float2(acc[i][h][0], acc[i][h][1]);
                    }
            }
            __syncthreads();
            const int r = rlo + warp;
            if (r < R) {
                float4 s = *reinterpret_cast<const float4*>(red + warp * 128 + 4 * lane);
#pragma unroll
                for (int ww = 1; ww < W; ++ww) {
                    const float4 v4 = *reinterpret_cast<const float4*>(red + (ww * RB + warp) * 128 + 4 * lane);
                    s.x += v4.x; s.y += v4.y; s.z += v4.z; s.w += v4.w;
                }
                if (SK == 1) {
                    float v[4] = {s.x, s.y, s.z, s.w};
                    finish(v, lane, svh, col0 + 4 * lane);
                    store4(y, y_dtype, (size_t)(m0 + r) * ld + col0 + 4 * lane, v);
                } else {
                    *reinterpret_cast<float4*>(Z + ((size_t)(pass * tab.P + p) * RP + r) * 128 + 4 * lane) = s;
                }
            }
        }
        if (SK > 1) {                        // the strip's last split to arrive sums the SK partials in split order
            int* cnt = field(tab, sg, [](const Seg& s) { return s.cnt; }) + pass * NB + nb;
            fence_gpu();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicAdd(cnt, 1) == SK - 1;
            __syncthreads();
            if (last) {
                fence_gpu();
                for (int r = warp; r < R; r += W) {
                    const float* zp = Z + ((size_t)(pass * tab.P + p - split) * RP + r) * 128 + 4 * lane;
                    float4 s = __ldcg(reinterpret_cast<const float4*>(zp));
#pragma unroll 4
                    for (int j = 1; j < SK; ++j) {
                        const float4 v4 = __ldcg(reinterpret_cast<const float4*>(zp + (size_t)j * RP * 128));
                        s.x += v4.x; s.y += v4.y; s.z += v4.z; s.w += v4.w;
                    }
                    float v[4] = {s.x, s.y, s.z, s.w};
                    finish(v, lane, svh, col0 + 4 * lane);
                    store4(y, y_dtype, (size_t)(m0 + r) * ld + col0 + 4 * lane, v);
                }
                if (threadIdx.x == 0) *cnt = 0;
            }
        }
    }
    pdl_trigger();
}

// upstream's rot_in for up to MAXSEG (input, suh) pairs (blockIdx.z = segment), a PDL dependent that lets its own
// dependent (the dense kernel) launch at once: that one's weight prologue overlaps this kernel.
__global__ void __launch_bounds__(128) rot_in_kernel(const RotTable tab) {
    pdl_wait();
    pdl_trigger();
    RotSeg s = tab.s[0];
#pragma unroll
    for (int i = 1; i < MAXSEG; ++i)
        if (i == (int)blockIdx.z) s = tab.s[i];
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), row = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 128 >= s.K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], sc[4];
    load4(s.x, s.x_dtype, (size_t)row * s.ld + k, v);
    load4(s.suh, F16, k, sc);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= sc[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(s.xh, F16, (size_t)row * s.K + k, v);
}

}  // namespace dsv41_x3dn

#ifndef DSV41_X3DN_NO_TORCH

using namespace dsv41_x3dn;

namespace {

int dtype_of(const at::Tensor& t) {
    return t.scalar_type() == at::kFloat ? F32 : t.scalar_type() == at::kBFloat16 ? BF16 : F16;
}

template <typename K, typename... A>
void launch_ex(K kernel, dim3 grid, dim3 block, int smem, bool pdl, A... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, args...));
}

// the kernel's attributes, once (the schedule only, never a value)
template <typename K>
void prepare(K kernel, int smem) {
    static std::map<const void*, bool> done;
    if (done.count(reinterpret_cast<const void*>(kernel))) return;
    if (smem > 48 * 1024)
        C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    // the ring lives in shared memory and the weights bypass L1: the largest carveout (3 CTAs an SM at K2 10)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                        (int)cudaSharedmemCarveoutMaxShared));
    done[reinterpret_cast<const void*>(kernel)] = true;
}

}  // namespace

void dsv41_x3dn_rot_in_cuda(const std::vector<at::Tensor>& xs, const std::vector<at::Tensor>& suh, at::Tensor& xh,
                            const std::vector<int64_t>& xh_off, bool pdl) {
    RotTable tab{};
    tab.n = (int)xs.size();
    const int M = (int)xs[0].size(0);
    int kmax = 0;
    for (int i = 0; i < tab.n; ++i) {
        const int K = (int)xs[i].size(1);
        tab.s[i] = RotSeg{xs[i].data_ptr(), reinterpret_cast<const half*>(suh[i].data_ptr()),
                          reinterpret_cast<half*>(xh.data_ptr()) + xh_off[i], (long long)xs[i].stride(0), K,
                          dtype_of(xs[i])};
        kmax = std::max(kmax, K);
    }
    launch_ex(rot_in_kernel, dim3((unsigned)((kmax / 128 + 3) / 4), (unsigned)M, (unsigned)tab.n), dim3(128), 0, pdl,
              tab);
}

// meta: 8 ints a segment (K, N, SK, p0, xh_off, c_off, col, K2 check); ys[i]: the segment's output [M, >= col + N]
void dsv41_x3dn_linear_cuda(const at::Tensor& xh, const std::vector<at::Tensor>& T,
                            const std::vector<at::Tensor>& svh, const std::vector<at::Tensor>& ys, at::Tensor& Z,
                            at::Tensor& counters, const std::vector<int64_t>& meta, int64_t programs, int64_t K2,
                            int64_t PD, bool pdl) {
    Table tab{};
    tab.n = (int)T.size();
    tab.P = (int)programs;
    const int M = (int)ys[0].size(0);
    for (int i = 0; i < tab.n; ++i) {
        const int64_t* m = meta.data() + 8 * i;
        const size_t esz = ys[i].element_size();
        tab.s[i] = Seg{reinterpret_cast<const half*>(xh.data_ptr()) + m[4],
                       reinterpret_cast<const uint32_t*>(T[i].data_ptr()),
                       reinterpret_cast<const half*>(svh[i].data_ptr()),
                       static_cast<char*>(ys[i].data_ptr()) + (size_t)m[6] * esz, counters.data_ptr<int>() + m[5],
                       (long long)((m[0] / 16) * 8 * 4 * K2), (int)m[0], (int)m[1], (int)m[2], (int)m[3],
                       (int)ys[i].stride(0)};
    }
#define TF_DN_LAUNCH(K2_, PD_)                                                                                     \
    if (K2 == K2_ && PD == PD_) {                                                                                 \
        auto kernel = dense_kernel<K2_, PD_>;                                                                     \
        const int smem = smem_words<K2_>(PD_) * 4;                                                                \
        prepare(kernel, smem);                                                                                    \
        launch_ex(kernel, dim3((unsigned)programs), dim3(W * 32), smem, pdl, tab, Z.data_ptr<float>(),            \
                  dtype_of(ys[0]), M);                                                                            \
        return;                                                                                                   \
    }
#define TF_DN_WIDTH(K2_) TF_DN_LAUNCH(K2_, 2) TF_DN_LAUNCH(K2_, 3) TF_DN_LAUNCH(K2_, 4)
    TF_DN_WIDTH(6) TF_DN_WIDTH(8) TF_DN_WIDTH(10) TF_DN_WIDTH(12) TF_DN_WIDTH(16)
#undef TF_DN_WIDTH
#undef TF_DN_LAUNCH
    TORCH_CHECK(false, "x3dn: unsupported EXL3 width / ring depth: K2=", K2, " PD=", PD);
}
#endif  // DSV41_X3DN_NO_TORCH
