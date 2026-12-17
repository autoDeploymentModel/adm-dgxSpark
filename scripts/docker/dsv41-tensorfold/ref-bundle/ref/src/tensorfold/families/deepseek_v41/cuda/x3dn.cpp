// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of x3dn.cu (TF_DSV41_DENSE: dense EXL3 linears at bandwidth; dense.py). Every bound the kernels rely on
// is checked here, so a wrong table from Python is an error, never an out-of-bounds access.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

void dsv41_x3dn_rot_in_cuda(const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, at::Tensor&,
                            const std::vector<int64_t>&, bool);
void dsv41_x3dn_linear_cuda(const at::Tensor&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                            const std::vector<at::Tensor>&, at::Tensor&, at::Tensor&, const std::vector<int64_t>&,
                            int64_t, int64_t, int64_t, bool);

static constexpr int MAXSEG = 8;
static constexpr int META = 8;

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

static bool io_dtype(const at::Tensor& x) {
    const auto t = x.scalar_type();
    return t == at::kHalf || t == at::kBFloat16 || t == at::kFloat;
}

static bool aligned16(const at::Tensor& x) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0; }

// xh (flat fp16) at xh_off[i] = fp16(((xs[i] * suh[i]) @ H) / sqrt(128)), [M, K_i] contiguous
void rot_in(const std::vector<at::Tensor>& xs, const std::vector<at::Tensor>& suh, at::Tensor xh,
            const std::vector<int64_t>& xh_off, bool pdl) {
    const size_t n = xs.size();
    TORCH_CHECK(n >= 1 && n <= MAXSEG && suh.size() == n && xh_off.size() == n, "x3dn.rot_in: 1-8 segments");
    check(xh, at::kHalf, "xh");
    const int64_t M = xs[0].size(0);
    for (size_t i = 0; i < n; ++i) {
        const auto& x = xs[i];
        TORCH_CHECK(x.is_cuda() && x.dim() == 2 && io_dtype(x) && x.stride(1) == 1 && x.size(0) == M,
                    "x3dn.rot_in: x [M, K] fp16 / bf16 / fp32 CUDA rows of unit stride, the same M");
        TORCH_CHECK(M >= 1 && M <= 65535 && x.size(1) % 128 == 0, "x3dn.rot_in: K a multiple of 128");
        TORCH_CHECK(aligned16(x) && (x.stride(0) * x.element_size()) % 16 == 0, "x3dn.rot_in: 16-byte rows");
        check(suh[i], at::kHalf, "suh");
        TORCH_CHECK(suh[i].numel() == x.size(1), "x3dn.rot_in: suh [K]");
        TORCH_CHECK(xh_off[i] >= 0 && xh_off[i] % 8 == 0 && xh_off[i] + M * x.size(1) <= xh.numel(),
                    "x3dn.rot_in: xh slice out of range or misaligned");
    }
    c10::cuda::CUDAGuard guard(xh.device());
    dsv41_x3dn_rot_in_cuda(xs, suh, xh, xh_off, pdl);
}

// one launch over the segments' programs; meta: 8 ints a segment (dense.layout): K, N, SK, p0, xh_off, c_off, col, K2
void linear(const at::Tensor& xh, const std::vector<at::Tensor>& T, const std::vector<at::Tensor>& svh,
            const std::vector<at::Tensor>& ys, at::Tensor Z, at::Tensor counters, const std::vector<int64_t>& meta,
            int64_t programs, int64_t K2, int64_t PD, bool pdl) {
    const size_t n = T.size();
    TORCH_CHECK(n >= 1 && n <= MAXSEG && svh.size() == n && ys.size() == n && meta.size() == META * n,
                "x3dn.linear: 1-8 segments, 8 meta ints each");
    TORCH_CHECK(PD >= 2 && PD <= 4, "x3dn.linear: PD 2-4");
    check(xh, at::kHalf, "xh");
    check(counters, at::kInt, "counters");
    check(Z, at::kFloat, "Z");
    const int64_t M = ys[0].size(0);
    TORCH_CHECK(M >= 1 && M <= 64, "x3dn.linear: 1-64 rows a launch");
    const int64_t passes = (M + 15) / 16, RP = std::min<int64_t>(M, 16);
    int64_t p = 0;
    bool split = false;
    for (size_t i = 0; i < n; ++i) {
        const int64_t* m = meta.data() + META * i;
        const int64_t K = m[0], N = m[1], SK = m[2], p0 = m[3], xo = m[4], co = m[5], col = m[6];
        TORCH_CHECK(m[7] == K2, "x3dn.linear: one width a launch");
        TORCH_CHECK(K % 128 == 0 && N % 128 == 0 && K > 0 && N > 0, "x3dn.linear: K and N multiples of 128");
        TORCH_CHECK(SK >= 1 && SK <= 16 && (K / 16) >= SK, "x3dn.linear: 1-16 K splits, at least a k step each");
        TORCH_CHECK(p0 == p, "x3dn.linear: p0 must be the running sum of the programs");
        p += (N / 128) * SK;
        split |= SK > 1;
        check(T[i], at::kInt, "T");
        TORCH_CHECK(T[i].numel() == K * N * K2 / 64 && aligned16(T[i]), "x3dn.linear: T holds K * N * bits / 32 words");
        check(svh[i], at::kHalf, "svh");
        TORCH_CHECK(svh[i].numel() == N, "x3dn.linear: svh [N]");
        TORCH_CHECK(xo >= 0 && xo % 8 == 0 && xo + M * K <= xh.numel(), "x3dn.linear: xh slice");
        TORCH_CHECK(co >= 0 && co + passes * (N / 128) <= counters.numel(), "x3dn.linear: counter slice");
        const auto& y = ys[i];
        TORCH_CHECK(y.is_cuda() && y.dim() == 2 && io_dtype(y) && y.scalar_type() == ys[0].scalar_type() &&
                        y.size(0) == M && y.stride(1) == 1 && col >= 0 && col % 4 == 0 && col + N <= y.size(1) &&
                        (M == 1 || y.stride(0) >= y.size(1)),
                    "x3dn.linear: y [M, >= col + N], unit-stride rows, one dtype a launch");
        TORCH_CHECK(aligned16(y) && (y.stride(0) * y.element_size()) % 16 == 0, "x3dn.linear: 16-byte y rows");
    }
    TORCH_CHECK(p == programs && programs < (1 << 30), "x3dn.linear: programs != the segments' sum");
    TORCH_CHECK(!split || Z.numel() >= passes * programs * RP * 128, "x3dn.linear: Z holds passes x programs x rows x 128");
    c10::cuda::CUDAGuard guard(xh.device());
    dsv41_x3dn_linear_cuda(xh, T, svh, ys, Z, counters, meta, programs, K2, PD, pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rot_in", &rot_in);
    m.def("linear", &linear);
}
