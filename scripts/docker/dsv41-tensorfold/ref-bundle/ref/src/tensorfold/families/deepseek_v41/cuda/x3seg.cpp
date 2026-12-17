// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of x3seg.cu (TF_DSV41_FUSED_PROJ: segment-table EXL3 projections; fused_proj.py; pdl: TF_DSV41_PDL). Every bound the
// kernels rely on is checked here, so a wrong table from Python is an error, never an out-of-bounds write.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

void dsv41_x3seg_rot_in_cuda(const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, at::Tensor&,
                             const std::vector<int64_t>&, bool);
void dsv41_x3seg_linear_cuda(const at::Tensor&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                             const std::vector<at::Tensor>&, const c10::optional<at::Tensor>&, at::Tensor&,
                             const std::vector<int64_t>&, int64_t, int64_t, int64_t, int64_t, bool);

static constexpr int MAXSEG = 8;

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
    TORCH_CHECK(n >= 1 && n <= MAXSEG && suh.size() == n && xh_off.size() == n, "x3seg.rot_in: 1-8 segments");
    check(xh, at::kHalf, "xh");
    const int64_t M = xs[0].size(0);
    for (size_t i = 0; i < n; ++i) {
        const auto& x = xs[i];
        TORCH_CHECK(x.is_cuda() && x.dim() == 2 && io_dtype(x) && x.stride(1) == 1 && x.size(0) == M,
                    "x3seg.rot_in: x [M, K] fp16 / bf16 / fp32 CUDA rows of unit stride, the same M");
        TORCH_CHECK(M >= 1 && M <= 128 && x.size(1) % 128 == 0, "x3seg.rot_in: 1-128 rows, K a multiple of 128");
        TORCH_CHECK(aligned16(x) && (x.stride(0) * x.element_size()) % 16 == 0, "x3seg.rot_in: 16-byte rows");
        check(suh[i], at::kHalf, "suh");
        TORCH_CHECK(suh[i].numel() == x.size(1), "x3seg.rot_in: suh [K]");
        TORCH_CHECK(xh_off[i] >= 0 && xh_off[i] % 8 == 0 && xh_off[i] + M * x.size(1) <= xh.numel(),
                    "x3seg.rot_in: xh slice out of range or misaligned");
    }
    c10::cuda::CUDAGuard guard(xh.device());
    dsv41_x3seg_rot_in_cuda(xs, suh, xh, xh_off, pdl);
}

// one launch over the segments' programs; meta: 11 ints a segment (fused_proj.layout)
void linear(const at::Tensor& xh, const std::vector<at::Tensor>& T, const std::vector<at::Tensor>& svh,
            const std::vector<at::Tensor>& ys, const c10::optional<at::Tensor>& Z, at::Tensor counters,
            const std::vector<int64_t>& meta, int64_t programs, int64_t K2, int64_t WK, int64_t minb, bool pdl) {
    const size_t n = T.size();
    TORCH_CHECK(n >= 1 && n <= MAXSEG && svh.size() == n && ys.size() == n && meta.size() == 11 * n,
                "x3seg.linear: 1-8 segments, 11 meta ints each");
    TORCH_CHECK(WK == 4 || WK == 8, "x3seg.linear: WK 4 or 8");
    TORCH_CHECK(minb == 2 || minb == 3, "x3seg.linear: MINB 2 or 3");
    check(xh, at::kHalf, "xh");
    check(counters, at::kInt, "counters");
    if (Z) check(*Z, at::kFloat, "Z");
    const int64_t M = ys[0].size(0);
    TORCH_CHECK(M >= 1 && M <= 128, "x3seg.linear: 1-128 rows");
    int64_t p = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t* m = meta.data() + 11 * i;
        const int64_t K = m[0], N = m[1], SK = m[2], wk = m[3], xo = m[6], zo = m[7], co = m[8], col = m[9];
        TORCH_CHECK(K % 128 == 0 && N % 128 == 0 && K > 0 && N > 0, "x3seg.linear: K, N multiples of 128");
        TORCH_CHECK(SK >= 1 && (wk == 4 || wk == 8) && wk <= WK && (K / 16) % (SK * wk) == 0,
                    "x3seg.linear: K / 16 must split evenly over SK * wk warps, wk <= WK");
        TORCH_CHECK(m[10] == p, "x3seg.linear: p0 must be the running sum of the programs");
        p += (N / 128) * SK;
        check(T[i], at::kInt, "T");
        TORCH_CHECK(T[i].numel() == K * N * K2 / 64 && aligned16(T[i]),
                    "x3seg.linear: T holds K * N * bits / 32 words");
        TORCH_CHECK(m[4] == 32 * K2 && m[5] == (K / 16) * 32 * K2, "x3seg.linear: strips strides");
        check(svh[i], at::kHalf, "svh");
        TORCH_CHECK(svh[i].numel() == N, "x3seg.linear: svh [N]");
        TORCH_CHECK(xo >= 0 && xo + M * K <= xh.numel() && xo % 8 == 0, "x3seg.linear: xh slice");
        TORCH_CHECK(co >= 0 && co + 8 * (N / 128) <= counters.numel(), "x3seg.linear: counter slice");
        if (SK > 1) TORCH_CHECK(Z && zo >= 0 && zo % 4 == 0 && zo + SK * M * N <= Z->numel(), "x3seg.linear: Z slice");
        const auto& y = ys[i];
        TORCH_CHECK(y.is_cuda() && y.dim() == 2 && io_dtype(y) && y.scalar_type() == ys[0].scalar_type() &&
                        y.size(0) == M && y.stride(1) == 1 && col >= 0 && col % 4 == 0 && col + N <= y.size(1) &&
                        (M == 1 || y.stride(0) >= y.size(1)),
                    "x3seg.linear: y [M, >= col + N], unit-stride rows, one dtype a launch");
        TORCH_CHECK(aligned16(y) && (y.stride(0) * y.element_size()) % 16 == 0, "x3seg.linear: 16-byte y rows");
    }
    TORCH_CHECK(p == programs, "x3seg.linear: programs != the segments' sum");
    c10::cuda::CUDAGuard guard(xh.device());
    dsv41_x3seg_linear_cuda(xh, T, svh, ys, Z, counters, meta, programs, K2, WK, minb, pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // pdl (G10, TF_DSV41_PDL): launch as a programmatic dependent (sm_90+); default false = the launches before G10
    m.def("rot_in", &rot_in, pybind11::arg("xs"), pybind11::arg("suh"), pybind11::arg("xh"), pybind11::arg("xh_off"),
          pybind11::arg("pdl") = false);
    m.def("linear", &linear, pybind11::arg("xh"), pybind11::arg("T"), pybind11::arg("svh"), pybind11::arg("ys"),
          pybind11::arg("Z"), pybind11::arg("counters"), pybind11::arg("meta"), pybind11::arg("programs"),
          pybind11::arg("K2"), pybind11::arg("WK"), pybind11::arg("minb"), pybind11::arg("pdl") = false);
}
