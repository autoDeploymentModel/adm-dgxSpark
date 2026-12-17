// patches/0440 (GLM53_TF_DEC_QMM=1): the 4-bit group-64 matmul of qmm.py (``_qmm`` + ``_reduce``) for windows of
// 1-64 rows as one persistent streaming kernel, with ``_qmm``'s bits.
//
// What ``_qmm`` computes for output (row m, column n), as compiled by Triton for sm_121 (checked on its PTX by
// tests/test_decode_kernels_compile.py): for each 64-input group g of the K slice, in order,
//
//     p   = mma(k 48-63, mma(k 32-47, mma(k 16-31, mma(k 0-15, +0.0))))     mma.m16n8k16 bf16 -> f32, q as exact bf16
//     acc = fma(xs[m, g], b[n, g], fma(p, s[n, g], acc))                    acc from +0.0
//
// then the K slices' accumulators added in slice order (``_reduce``: t = part_0; t = t + part_1; ...) and stored as
// bf16 (cvt.rn) or fp32. This kernel runs the same instructions on the same operands:
//   - the dot of a group is the same four chained mma.m16n8k16 (canonical fragments: row g / g + 8, k 2t, 2t + 1 and
//     2t + 8, 2t + 9 of each 16-wide k chunk), the weights converted to bf16 exactly (integers 0-15);
//   - the epilogue is the two fmas above (__fmaf_rn, the same operands in the same roles), acc starting at +0.0;
//   - the K slices are qmm.split_k's (passed in), each slice's partial stored exactly (fp32) and added in slice order
//     by the last slice to finish (a ticket after a fence), exactly ``_reduce``'s sum; SK == 1 stores directly.
// A row's bits never depend on the other rows (mma rows are independent; rows past M are never stored), on the row
// tile, on which CTA runs an item, or on which slice finishes last.
//
// What changes: a persistent grid (one CTA an SM slot) walks items (64-column weight tile, K slice), slices of one
// tile adjacent; a CTA-wide ring of STAGES shared-memory stages keeps STAGES - 1 groups of words, scales, biases,
// input rows and group sums in flight (16-byte cp.async; 4-byte for the group sums), across item boundaries; the
// weights go from shared memory straight into mma B fragments (no dequantized tile in shared memory); the split
// reduction runs in the same launch; each CTA's first item's weights can be prefetched into L2 before a programmatic
// dependent launch waits for the previous kernel.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

constexpr int WARPS = 4;                  // a CTA: 4 warps x 16 columns = one stored 64-column weight tile
constexpr int BN = 64;                    // columns an item (qmm.BN: the stored tile)
constexpr int GS = 64;                    // inputs a quantization group
constexpr int XROW = 72;                  // shared-memory row of an input group, in bf16 (64 + 8 pad: conflict-free)

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem) : "memory");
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

// the mma of qmm._qmm's tl.dot (bf16 x bf16 -> f32, m16n8k16, accumulate in place)
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Nibbles 2j and 2j + 1 of a word (k = 8w + 2j, 8w + 2j + 1) as a bf16x2 of their exact values: 0x4300 | q is
// bf16(128 + q) (exact), minus 128 is exact.
__device__ __forceinline__ uint32_t q2_bf16(uint32_t w, int j) {
    const uint32_t v = w >> (8 * j);
    const uint32_t biased = (v & 0xFu) | ((v & 0xF0u) << 12) | 0x43004300u;
    uint32_t out;
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(biased), "r"(0x43004300u));
    return out;
}

__device__ __forceinline__ float bf16_bits_to_f32(unsigned short h) { return __uint_as_float((uint32_t)h << 16); }

struct Args {
    const __nv_bfloat16* X;
    const float* XS;
    const int32_t* W;         // [ceil(N / 64)][K / 64][64][8]
    const __nv_bfloat16* S;   // [K / 64][N]
    const __nv_bfloat16* B;
    void* OUT;
    float* PART;              // [SK][M][N]
    int* CNT;                 // a ticket per 64-column tile (left at zero)
    int M, N, K, SK, x_stride, xs_stride, out_stride, f32;
    int serial;               // 1: an item is a whole tile, its K slices run in order and are added in registers
};

// Shared memory of one stage (GPS groups): words [GPS][64 cols][8], scales and biases [GPS][64] bf16, input rows
// [GPS][RT * 16][XROW] bf16, group sums [GPS][RT * 16] fp32.
template <int RT, int GPS>
struct Stage {
    static constexpr int WORDS = GPS * BN * 8 * 4;
    static constexpr int SB = GPS * BN * 2;
    static constexpr int XB = GPS * RT * 16 * XROW * 2;
    static constexpr int XSB = GPS * RT * 16 * 4;
    static constexpr int BYTES = WORDS + 2 * SB + XB + XSB;
};

// Issue the copies of the GPS groups from g0 of weight tile `tile`: every thread a share of the 16-byte chunks.
template <int RT, int GPS>
__device__ __forceinline__ void load_stage(const Args& A, unsigned char* st, int tile, int g0) {
    using ST = Stage<RT, GPS>;
    const int KG = A.K / GS;
    const int tid = threadIdx.x;
    // words: GPS contiguous 2 KB blocks
    const int32_t* wsrc = A.W + ((size_t)tile * KG + g0) * (BN * 8);
    for (int q = tid; q < GPS * BN * 2; q += WARPS * 32) cp_async16(st + q * 16, wsrc + q * 4, 16);
    // scales / biases: 64 columns of each group (zero past N)
    const int n0 = tile * BN;
    for (int q = tid; q < GPS * 16; q += WARPS * 32) {
        const int gi = q >> 4, which = (q >> 3) & 1, c8 = (q & 7) * 8;
        const __nv_bfloat16* src = (which ? A.B : A.S) + (size_t)(g0 + gi) * A.N + n0 + c8;
        const int left = A.N - (n0 + c8);
        cp_async16(st + ST::WORDS + which * ST::SB + (gi * BN + c8) * 2, left > 0 ? src : A.S, left >= 8 ? 16 : 0);
    }
    // input rows (live rows only: a dead row's mma row is never stored) and group sums
    unsigned char* xb = st + ST::WORDS + 2 * ST::SB;
    for (int q = tid; q < GPS * RT * 16 * 8; q += WARPS * 32) {
        const int gi = q / (RT * 16 * 8), r = (q >> 3) % (RT * 16), c = q & 7;
        if (r < A.M)
            cp_async16(xb + ((gi * RT * 16 + r) * XROW + c * 8) * 2,
                       A.X + (size_t)r * A.x_stride + (size_t)(g0 + gi) * GS + c * 8, 16);
    }
    float* xs = reinterpret_cast<float*>(xb + ST::XB);
    for (int q = tid; q < GPS * RT * 16; q += WARPS * 32) {
        const int gi = q / (RT * 16), r = q % (RT * 16);
        if (r < A.M) cp_async4(xs + gi * RT * 16 + r, A.XS + (size_t)r * A.xs_stride + g0 + gi);
    }
}

template <int RT, int GPS, int STAGES>
__global__ void __launch_bounds__(WARPS * 32) q4_kernel(Args A, int pdl) {
    using ST = Stage<RT, GPS>;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KG = A.K / GS;
    const int PER = KG / A.SK;                            // groups a K slice
    const int STEPS = PER / GPS;                          // ring stages a K slice
    const int NT = (A.N + BN - 1) / BN;
    // an item: (tile, slice) -- or, serial, a whole tile whose slices run one after the other
    const int SLICES = A.serial ? A.SK : 1;               // slices an item
    const int n_items = A.serial ? NT : NT * A.SK;
    const int stride = gridDim.x;
    auto first_group = [&](int it) { return A.serial ? 0 : (it % A.SK) * PER; };
    auto tile_of = [&](int it) { return A.serial ? it : it / A.SK; };

    if (pdl) {
        const int it = blockIdx.x;
        if (it < n_items) {                               // this CTA's first item's weight words into L2
            const char* w = reinterpret_cast<const char*>(A.W + ((size_t)tile_of(it) * KG + first_group(it)) * (BN * 8));
            for (int q = threadIdx.x; q < SLICES * PER * 16; q += WARPS * 32) l2_prefetch(w + q * 128);
        }
        pdl_wait();
        pdl_launch_dependents();
    }
    if ((int)blockIdx.x >= n_items) return;

    // the loader's cursor: item l_it, stage l_step of its SLICES * STEPS
    int l_it = blockIdx.x, l_step = 0;
    auto load_next = [&](int slot_) {
        if (l_it < n_items) {
            load_stage<RT, GPS>(A, smem + slot_ * ST::BYTES, tile_of(l_it), first_group(l_it) + l_step * GPS);
            if (++l_step == SLICES * STEPS) {
                l_step = 0;
                l_it += stride;
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load_next(s);

    float acc[RT][2][4], tot[RT][2][4];
    int slot = 0;
    for (int it = blockIdx.x; it < n_items; it += stride) {
        const int tile = tile_of(it), slice0 = A.serial ? 0 : it % A.SK;
        for (int sl = 0; sl < SLICES; ++sl) {
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[r][h][e] = 0.f;

            for (int step = 0; step < STEPS; ++step) {
                cp_wait<STAGES - 2>();
                __syncthreads();                          // the stage has landed for every thread; the one refilled
                load_next(slot == 0 ? STAGES - 1 : slot - 1);     // next was consumed by every warp
                const unsigned char* st = smem + slot * ST::BYTES;
#pragma unroll
                for (int gi = 0; gi < GPS; ++gi) {
                    const uint32_t* wd = reinterpret_cast<const uint32_t*>(st) + gi * BN * 8;
                    const unsigned short* ss = reinterpret_cast<const unsigned short*>(st + ST::WORDS) + gi * BN;
                    const unsigned short* bs =
                        reinterpret_cast<const unsigned short*>(st + ST::WORDS + ST::SB) + gi * BN;
                    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(st + ST::WORDS + 2 * ST::SB) +
                                              gi * RT * 16 * XROW;
                    const float* xs =
                        reinterpret_cast<const float*>(st + ST::WORDS + 2 * ST::SB + ST::XB) + gi * RT * 16;
                    // B fragments of the warp's two n8 blocks for the four k chunks: column warp * 16 + h * 8 + g,
                    // k 16c + 2t, 2t + 1 (word 2c) and 16c + 8 + 2t, 2t + 1 (word 2c + 1)
                    uint32_t bq[2][4][2];
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4* col = reinterpret_cast<const uint4*>(wd + (warp * 16 + h * 8 + g) * 8);
                        const uint4 lo = col[0], hi = col[1];
                        const uint32_t w8[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            bq[h][c][0] = q2_bf16(w8[2 * c], t);
                            bq[h][c][1] = q2_bf16(w8[2 * c + 1], t);
                        }
                    }
                    float sv[2][2], bv[2][2];
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const int col = warp * 16 + h * 8 + 2 * t + j;
                            sv[h][j] = bf16_bits_to_f32(ss[col]);
                            bv[h][j] = bf16_bits_to_f32(bs[col]);
                        }
#pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        const uint32_t* x0 = reinterpret_cast<const uint32_t*>(xr + (r * 16 + g) * XROW);
                        const uint32_t* x1 = reinterpret_cast<const uint32_t*>(xr + (r * 16 + g + 8) * XROW);
                        float p[2][4];
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int e = 0; e < 4; ++e) p[h][e] = 0.f;
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            uint32_t a[4];
                            a[0] = x0[c * 8 + t];
                            a[1] = x1[c * 8 + t];
                            a[2] = x0[c * 8 + 4 + t];
                            a[3] = x1[c * 8 + 4 + t];
                            mma_bf16(p[0], a, bq[0][c][0], bq[0][c][1]);
                            mma_bf16(p[1], a, bq[1][c][0], bq[1][c][1]);
                        }
                        const float xs0 = xs[r * 16 + g], xs1 = xs[r * 16 + g + 8];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            acc[r][h][0] = __fmaf_rn(xs0, bv[h][0], __fmaf_rn(p[h][0], sv[h][0], acc[r][h][0]));
                            acc[r][h][1] = __fmaf_rn(xs0, bv[h][1], __fmaf_rn(p[h][1], sv[h][1], acc[r][h][1]));
                            acc[r][h][2] = __fmaf_rn(xs1, bv[h][0], __fmaf_rn(p[h][2], sv[h][0], acc[r][h][2]));
                            acc[r][h][3] = __fmaf_rn(xs1, bv[h][1], __fmaf_rn(p[h][3], sv[h][1], acc[r][h][3]));
                        }
                    }
                }
                slot = slot == STAGES - 1 ? 0 : slot + 1;
            }
            // serial: qmm._reduce's sum in registers (t = part_0; t = t + part_s), the slices in order
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) tot[r][h][e] = sl == 0 ? acc[r][h][e] : tot[r][h][e] + acc[r][h][e];
        }

        // the item's outputs: rows < M, columns < N
        const int n_base = tile * BN + warp * 16 + 2 * t;
        if (A.serial || A.SK == 1) {
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int m = r * 16 + g + (e >> 1) * 8, n = n_base + h * 8 + (e & 1);
                        if (m < A.M && n < A.N) {
                            if (A.f32) reinterpret_cast<float*>(A.OUT)[(size_t)m * A.out_stride + n] = tot[r][h][e];
                            else reinterpret_cast<__nv_bfloat16*>(A.OUT)[(size_t)m * A.out_stride + n] =
                                     __float2bfloat16_rn(tot[r][h][e]);
                        }
                    }
        } else {
#pragma unroll
            for (int r = 0; r < RT; ++r)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int m = r * 16 + g + (e >> 1) * 8, n = n_base + h * 8 + (e & 1);
                        if (m < A.M && n < A.N) A.PART[((size_t)slice0 * A.M + m) * A.N + n] = acc[r][h][e];
                    }
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                const int prev = atomicAdd(A.CNT + tile, 1);
                last = prev == A.SK - 1;
                if (last) A.CNT[tile] = 0;                // every slice of the tile has arrived
            }
            __syncthreads();
            if (last) {
                __threadfence();
                // qmm._reduce over this tile: t = part_0; t = t + part_s for s = 1 .. SK - 1
                const int cols = min(BN, A.N - tile * BN);
                for (int idx = threadIdx.x; idx < A.M * cols; idx += WARPS * 32) {
                    const int m = idx / cols, n = tile * BN + idx % cols;
                    float sum = __ldcg(A.PART + (size_t)m * A.N + n);
                    for (int s = 1; s < A.SK; ++s) sum = sum + __ldcg(A.PART + ((size_t)s * A.M + m) * A.N + n);
                    if (A.f32) reinterpret_cast<float*>(A.OUT)[(size_t)m * A.out_stride + n] = sum;
                    else reinterpret_cast<__nv_bfloat16*>(A.OUT)[(size_t)m * A.out_stride + n] = __float2bfloat16_rn(sum);
                }
            }
        }
    }
    cp_wait<0>();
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

template <int RT, int GPS, int STAGES>
void run(const Args& A, int ctas, bool pdl) {
    auto kernel = q4_kernel<RT, GPS, STAGES>;
    constexpr int SMEM = STAGES * Stage<RT, GPS>::BYTES;
    static int per_sm = -1;
    if (per_sm < 0) {
        if (SMEM > 48 * 1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, WARPS * 32, SMEM));
        TORCH_CHECK(per_sm > 0, "q4_stream: the kernel does not fit an SM");
    }
    const int items = ((A.N + BN - 1) / BN) * (A.serial ? 1 : A.SK);
    int grid = sm_count() * per_sm;
    if (ctas > 0 && ctas < grid) grid = ctas;
    if (grid > items) grid = items;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(WARPS * 32);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, A, (int)pdl));
}

}  // namespace

void q4_stream_cuda(const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& s,
                    const at::Tensor& b, at::Tensor& out, at::Tensor& part, at::Tensor& cnt, int64_t n, int64_t k,
                    int64_t sk, int64_t gps, int64_t stages, int64_t ctas, bool pdl, bool serial) {
    const int M = (int)x.size(0);
    Args A{reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xs.data_ptr<float>(), w.data_ptr<int32_t>(),
           reinterpret_cast<const __nv_bfloat16*>(s.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()),
           out.data_ptr(), part.data_ptr<float>(), cnt.data_ptr<int>(), M, (int)n, (int)k, (int)sk,
           (int)x.stride(0), (int)xs.stride(0), (int)out.stride(0), out.scalar_type() == at::kFloat ? 1 : 0,
           (sk == 1 || serial) ? 1 : 0};
    const int rt = (M + 15) / 16;
#define RUN(RT_, G_, S_) run<RT_, G_, S_>(A, (int)ctas, pdl)
    if (rt == 1) {
        if (gps == 1 && stages == 4) RUN(1, 1, 4);
        else if (gps == 1 && stages == 6) RUN(1, 1, 6);
        else if (gps == 1 && stages == 8) RUN(1, 1, 8);
        else if (gps == 2 && stages == 4) RUN(1, 2, 4);
        else TORCH_CHECK(false, "q4_stream: unsupported (groups a stage, stages)");
    } else if (rt == 2) {
        RUN(2, 1, 4);
    } else if (rt <= 4) {
        RUN(4, 1, 4);
    } else {
        TORCH_CHECK(false, "q4_stream: at most 64 rows");
    }
#undef RUN
}
