// patches/0130 (GLM53_TF_DECODE_KERNELS=v2, feature ``exl3``): GLM-5.3-Flash's EXL3 routed experts for decode
// windows (<= 16 rows, so every distinct expert has at most one 16-row member tile) in three kernels instead of
// exl3.cu's five, with exl3.cu's bits:
//
//   rot_in        exl3.cu's rot_in_kernel, verbatim
//   gateup        exl3.cu's grouped_kernel for the gate and up trellises (same work item: the same warps' K ranges,
//                 the same mma sequence, warps added in order into Z), with the trellis words and the A fragments
//                 of the next k tile loaded before the current one is decoded (registers only). Then the last of
//                 the programs that write one 128-column Hadamard block of an expert (every K split of gate and
//                 up) runs exl3.cu's gateup_epilogue on the block for the expert's members: Z summed over the
//                 splits in order, the same code.
//   down          the same for the down trellis and down_epilogue.
//
// Which program runs an epilogue is decided by a ticket (atomicAdd after a fence), never what it adds. The counters
// are left at zero. With ``pdl`` every kernel is launched with programmatic stream serialization and waits
// (griddepcontrol.wait) before its first read of anything the previous kernels wrote.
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

__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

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

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(x) : 0u;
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

__global__ void rot_in_kernel(const __nv_bfloat16* __restrict__ x, int x_stride, const int* __restrict__ pick,
                              const half* __restrict__ suh0, const half* __restrict__ suh1, half* __restrict__ out0,
                              half* __restrict__ out1, int K, int slots) {
    pdl_enter();
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int row = p / slots, slot = p % slots;
    if (slot == slots - 1) return;
    const int lane = threadIdx.x;
    const int e = pick[row * slots + slot];
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane;
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(suh[j]);
    fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// exl3.cu's gateup_epilogue_kernel body for member row p (Z row) and Hadamard block blk of expert e; Z through L2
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

// exl3.cu's down_epilogue_kernel body for member row p and Hadamard block blk of expert e; Z through L2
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

// ---- the grouped GEMV with loads one k tile ahead ----------------------------------------------------------------
template <int NT>
__device__ __forceinline__ void load_step(const uint32_t* tile, const half* x0, const half* x1, bool ok0, bool ok1,
                                          int k, uint32_t (&words)[NT], uint32_t (&a)[4]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) words[i] = __ldg(tile + i * 32);
    a[0] = load_pair(x0 + k, ok0);
    a[1] = load_pair(x1 + k, ok1);
    a[2] = load_pair(x0 + k + 8, ok0);
    a[3] = load_pair(x1 + k + 8, ok1);
}

template <int NT>
__device__ __forceinline__ void mma_step(const uint32_t (&words)[NT], const uint32_t (&a)[4], int lane,
                                         float (&acc)[NT][2][4]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        uint32_t b0[2], b1[2];
        decode_tile(words[i], lane, b0, b1);
        mma16816(acc[i][0], a, b0);
        mma16816(acc[i][1], a, b1);
    }
}

// exl3.cu's member_tiles<NT, W, 1>: 16 member rows (rows_sh) of expert e times W_q of one matrix over one K split,
// for NT column tiles from nt0, into Z[mat][split][row][n]; the k tiles in the same order through the same mma,
// the next tile's words and A fragments loaded before the current tile is decoded.
template <int NT, int W>
__device__ __forceinline__ void member_tile(const half* __restrict__ X, const uint32_t* __restrict__ T, int e,
                                            const int* rows_sh, float (*red)[16][NT * 16], float* __restrict__ Z,
                                            int K, int N, int P, int SK, int split, int mat, int nt0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;
    const bool ok0 = r0 >= 0, ok1 = r1 >= 0;

    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const uint32_t* tile = T + (((size_t)e * KT + kt0) * NTILES + nt0) * 32 + lane;
    const size_t step = (size_t)NTILES * 32;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    uint32_t words[NT], a[4];
    load_step<NT>(tile, x0, x1, ok0, ok1, kt0 * 16, words, a);
    for (int it = 0; it + 1 < per_warp; ++it) {
        uint32_t nwords[NT], na[4];
        load_step<NT>(tile + (size_t)(it + 1) * step, x0, x1, ok0, ok1, (kt0 + it + 1) * 16, nwords, na);
        mma_step<NT>(words, a, lane, acc);
#pragma unroll
        for (int i = 0; i < NT; ++i) words[i] = nwords[i];
#pragma unroll
        for (int c = 0; c < 4; ++c) a[c] = na[c];
    }
    mma_step<NT>(words, a, lane, acc);

    // warps' partial sums through shared memory, added in warp order (member_tiles, MG = 1)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
    }
}

// Program (u, n block, mat * SK + split): grouped_kernel's work item (one member tile), then a ticket on the
// (expert, 128-column block); the last of its mats * SK * (128 / (16 NT)) programs runs the block's epilogue for
// every member (MODE 0: gate/up -> Xd; MODE 1: down -> Y).
template <int NT, int W, int MODE>
__global__ void __launch_bounds__(W * 32) grouped_epi_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ uids, const int* __restrict__ ucount,
    const int* __restrict__ members, float* __restrict__ Z, int K, int N, int P, int SK, int maxm, int slots, int E,
    int mats, const half* __restrict__ sv0, const half* __restrict__ sv1, const half* __restrict__ su_next,
    half* __restrict__ xd, float* __restrict__ y, int* __restrict__ cnt, float limit) {
    pdl_enter();
    const int u = blockIdx.x;
    if (u >= ucount[0] || uids[u] >= E) return;          // the shared expert (id E) is not EXL3
    const int split = blockIdx.z % SK;
    const int mat = blockIdx.z / SK;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = mat ? T1 : T0;
    const int e = uids[u];

    __shared__ int rows_sh[16];
    __shared__ int last;
    if (threadIdx.x < 16) {
        int code = (int)threadIdx.x < maxm ? members[u * maxm + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                           // members come first (a live expert always has one)
    __shared__ float red[W][16][NT * 16];
    member_tile<NT, W>(X, T, e, rows_sh, red, Z, K, N, P, SK, split, mat, blockIdx.y * NT);

    constexpr int PER_HB = 128 / (NT * 16);
    const int hb = blockIdx.y / PER_HB;
    const int expected = mats * SK * PER_HB;
    const int ci = u * (N / 128) + hb;
    __threadfence();                                      // this block's Z rows, visible device-wide
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = expected > 1 ? atomicAdd(cnt + ci, 1) : 0;
        last = prev == expected - 1;
        if (last && expected > 1) cnt[ci] = 0;            // every program of the block has arrived
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int m = warp; m < 16; m += W) {
        const int p = rows_sh[m];
        if (p < 0) continue;
        if (MODE == 0) gateup_epilogue(Z, e, sv0, sv1, su_next, xd, p, hb, lane, P, N, SK, limit);
        else down_epilogue(Z, e, sv0, y, p, hb, lane, P, N, SK);
    }
}

template <typename... KArgs, typename... Args>
void launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, bool pdl, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

template <int MODE>
void grouped_epi(int nt, const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
                 const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, at::Tensor& Z,
                 int64_t mats, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, const half* sv0,
                 const half* sv1, const half* su_next, half* xd, float* y, at::Tensor& cnt, double limit, bool pdl) {
    constexpr int W = 4;
    const int maxm = (int)members.size(1);
    const int E = (int)T0.size(0);
    TORCH_CHECK(maxm <= 16, "decode kernels: at most 16 members an expert");
    TORCH_CHECK(K % (16 * SK * W) == 0 && N % 128 == 0, "K and N must split evenly");
    dim3 grid((unsigned)uids.size(0), (unsigned)(N / (16 * nt)), (unsigned)(mats * SK));
    auto x0 = reinterpret_cast<const half*>(X0.data_ptr());
    auto x1 = reinterpret_cast<const half*>(X1.data_ptr());
    auto t0 = reinterpret_cast<const uint32_t*>(T0.data_ptr());
    auto t1 = reinterpret_cast<const uint32_t*>(T1.data_ptr());
#define LAUNCH(NT_)                                                                                               \
    launch(grouped_epi_kernel<NT_, W, MODE>, grid, dim3(W * 32), pdl, x0, x1, t0, t1, uids.data_ptr<int>(),      \
           ucount.data_ptr<int>(), members.data_ptr<int>(), Z.data_ptr<float>(), (int)K, (int)N, (int)P, (int)SK, \
           maxm, (int)slots, E, (int)mats, sv0, sv1, su_next, xd, y, cnt.data_ptr<int>(), (float)limit)
    if (nt == 8) LAUNCH(8);
    else if (nt == 4) LAUNCH(4);
    else if (nt == 2) LAUNCH(2);
    else TORCH_CHECK(false, "unsupported column tiles");
#undef LAUNCH
}

}  // namespace

void exl3_dec_rot_in_cuda(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0,
                          const at::Tensor& suh1, at::Tensor& out0, at::Tensor& out1, int64_t rows, int64_t K,
                          int64_t slots, bool pdl) {
    dim3 grid((unsigned)(rows * slots), (unsigned)(K / 128), 2);
    launch(rot_in_kernel, grid, dim3(32), pdl, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x_stride,
           pick.data_ptr<int>(), reinterpret_cast<const half*>(suh0.data_ptr()),
           reinterpret_cast<const half*>(suh1.data_ptr()), reinterpret_cast<half*>(out0.data_ptr()),
           reinterpret_cast<half*>(out1.data_ptr()), (int)K, (int)slots);
}

void exl3_dec_gateup_cuda(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                          const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, at::Tensor& Z,
                          const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd,
                          at::Tensor& cnt, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt,
                          double limit, bool pdl) {
    grouped_epi<0>((int)nt, XG, XU, TG, TU, uids, ucount, members, Z, 2, K, N, P, SK, slots,
                   reinterpret_cast<const half*>(svh_g.data_ptr()), reinterpret_cast<const half*>(svh_u.data_ptr()),
                   reinterpret_cast<const half*>(suh_d.data_ptr()), reinterpret_cast<half*>(xd.data_ptr()), nullptr,
                   cnt, limit, pdl);
}

void exl3_dec_down_cuda(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
                        const at::Tensor& members, at::Tensor& Z, const at::Tensor& svh_d, at::Tensor& y,
                        at::Tensor& cnt, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt,
                        bool pdl) {
    grouped_epi<1>((int)nt, XD, XD, TD, TD, uids, ucount, members, Z, 1, K, N, P, SK, slots,
                   reinterpret_cast<const half*>(svh_d.data_ptr()), nullptr, nullptr, nullptr, y.data_ptr<float>(),
                   cnt, 0.0, pdl);
}
