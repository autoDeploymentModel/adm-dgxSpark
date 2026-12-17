// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of dense3.cu (TF_DSV41_DENSE_V3: x3seg's programs over the lanes layout; dense3.py). The linear launcher
// takes x3seg's tables (fused_proj.layout) and checks every bound x3seg.cpp checks, plus whole load groups a warp,
// so a wrong table from Python is an error, never an out-of-bounds read or write. rot_in is x3seg's own launch.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

#include <vector>

void dsv41_dense3_linear_cuda(const at::Tensor&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                              const std::vector<at::Tensor>&, const c10::optional<at::Tensor>&, at::Tensor&,
                              const std::vector<int64_t>&, int64_t, int64_t, int64_t, int64_t, bool);
void dsv41_dense3_relayout_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, bool);
void dsv41_dense3_unpack_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t);

static constexpr int MAXSEG = 8;

static int64_t group_steps(int64_t K2) { return K2 == 16 ? 1 : 2; }

static bool width_ok(int64_t K2) { return K2 == 4 || K2 == 6 || K2 == 8 || K2 == 10 || K2 == 12; }

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

static bool io_dtype(const at::Tensor& x) {
    const auto t = x.scalar_type();
    return t == at::kHalf || t == at::kBFloat16 || t == at::kFloat;
}

static bool aligned16(const at::Tensor& x) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0; }

void linear(const at::Tensor& xh, const std::vector<at::Tensor>& T, const std::vector<at::Tensor>& svh,
            const std::vector<at::Tensor>& ys, const c10::optional<at::Tensor>& Z, at::Tensor counters,
            const std::vector<int64_t>& meta, int64_t programs, int64_t K2, int64_t WK, int64_t minb, bool pdl) {
    const size_t n = T.size();
    TORCH_CHECK(n >= 1 && n <= MAXSEG && svh.size() == n && ys.size() == n && meta.size() == 11 * n,
                "dense3.linear: 1-8 segments, 11 meta ints each");
    TORCH_CHECK(width_ok(K2), "dense3.linear: K2 4, 6, 8, 10 or 12");
    TORCH_CHECK((WK == 4 && (minb == 3 || minb == 4)) || (WK == 8 && (minb == 1 || minb == 2)),
                "dense3.linear: WK 4 with MINB 3 / 4, WK 8 with MINB 1 / 2");
    check(xh, at::kHalf, "xh");
    check(counters, at::kInt, "counters");
    if (Z) check(*Z, at::kFloat, "Z");
    const int64_t M = ys[0].size(0);
    TORCH_CHECK(M >= 1 && M <= 128, "dense3.linear: 1-128 rows");
    int64_t p = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t* m = meta.data() + 11 * i;
        const int64_t K = m[0], N = m[1], SK = m[2], wk = m[3], xo = m[6], zo = m[7], co = m[8], col = m[9];
        TORCH_CHECK(K % 128 == 0 && N % 128 == 0 && K > 0 && N > 0, "dense3.linear: K, N multiples of 128");
        TORCH_CHECK(SK >= 1 && (wk == 4 || wk == 8) && wk <= WK && (K / 16) % (SK * wk) == 0,
                    "dense3.linear: K / 16 must split evenly over SK * wk warps, wk <= WK");
        TORCH_CHECK((K / 16 / (SK * wk)) % group_steps(K2) == 0, "dense3.linear: k steps a warp in whole groups");
        TORCH_CHECK(m[10] == p, "dense3.linear: p0 must be the running sum of the programs");
        p += (N / 128) * SK;
        check(T[i], at::kInt, "T");
        TORCH_CHECK(T[i].numel() == K * N * K2 / 64 && aligned16(T[i]),
                    "dense3.linear: T holds K * N * bits / 32 words, 16-byte aligned");
        TORCH_CHECK(m[4] == 32 * K2 && m[5] == (K / 16) * 32 * K2, "dense3.linear: strip strides");
        check(svh[i], at::kHalf, "svh");
        TORCH_CHECK(svh[i].numel() == N, "dense3.linear: svh [N]");
        TORCH_CHECK(xo >= 0 && xo + M * K <= xh.numel() && xo % 8 == 0, "dense3.linear: xh slice");
        TORCH_CHECK(co >= 0 && co + 8 * (N / 128) <= counters.numel(), "dense3.linear: counter slice");
        if (SK > 1) TORCH_CHECK(Z && zo >= 0 && zo % 4 == 0 && zo + SK * M * N <= Z->numel(), "dense3.linear: Z slice");
        const auto& y = ys[i];
        TORCH_CHECK(y.is_cuda() && y.dim() == 2 && io_dtype(y) && y.scalar_type() == ys[0].scalar_type() &&
                        y.size(0) == M && y.stride(1) == 1 && col >= 0 && col % 4 == 0 && col + N <= y.size(1) &&
                        (M == 1 || y.stride(0) >= y.size(1)),
                    "dense3.linear: y [M, >= col + N], unit-stride rows, one dtype a launch");
        TORCH_CHECK(aligned16(y) && (y.stride(0) * y.element_size()) % 16 == 0, "dense3.linear: 16-byte y rows");
    }
    TORCH_CHECK(p == programs, "dense3.linear: programs != the segments' sum");
    c10::cuda::CUDAGuard guard(xh.device());
    dsv41_dense3_linear_cuda(xh, T, svh, ys, Z, counters, meta, programs, K2, WK, minb, pdl);
}

// src -> dst, one matrix's words [N/128, K/16, 8, 4 K2] (int32): strips -> lanes (lanes = true) or back
void relayout(const at::Tensor& src, at::Tensor dst, int64_t K2, int64_t K, bool lanes) {
    check(src, at::kInt, "src");
    check(dst, at::kInt, "dst");
    TORCH_CHECK(width_ok(K2) && K % 128 == 0 && src.numel() == dst.numel() && src.data_ptr() != dst.data_ptr(),
                "dense3.relayout: K2 4-12, K a multiple of 128, two buffers of one size");
    TORCH_CHECK(src.numel() % ((K / 16) * 32 * K2) == 0, "dense3.relayout: whole strips");
    c10::cuda::CUDAGuard guard(src.device());
    dsv41_dense3_relayout_cuda(src, dst, K2, K, lanes);
}

// W_q [K, N] fp16 from lanes words (upstream unpack's output)
void unpack(const at::Tensor& T, at::Tensor W, int64_t stride_k, int64_t stride_nb, int64_t K2) {
    check(T, at::kInt, "T");
    check(W, at::kHalf, "W");
    const int64_t K = W.size(0), N = W.size(1);
    TORCH_CHECK(W.dim() == 2 && width_ok(K2) && K % 128 == 0 && N % 128 == 0 && T.numel() == K * N * K2 / 64 &&
                    stride_k == 32 * K2 && stride_nb == (K / 16) * 32 * K2 && aligned16(T),
                "dense3.unpack: W [K, N], T the matrix's lanes words, strip strides");
    c10::cuda::CUDAGuard guard(T.device());
    dsv41_dense3_unpack_cuda(T, W, stride_k, stride_nb, K2);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("linear", &linear, pybind11::arg("xh"), pybind11::arg("T"), pybind11::arg("svh"), pybind11::arg("ys"),
          pybind11::arg("Z"), pybind11::arg("counters"), pybind11::arg("meta"), pybind11::arg("programs"),
          pybind11::arg("K2"), pybind11::arg("WK"), pybind11::arg("minb"), pybind11::arg("pdl") = false);
    m.def("relayout", &relayout, pybind11::arg("src"), pybind11::arg("dst"), pybind11::arg("K2"), pybind11::arg("K"),
          pybind11::arg("lanes"));
    m.def("unpack", &unpack, pybind11::arg("T"), pybind11::arg("W"), pybind11::arg("stride_k"),
          pybind11::arg("stride_nb"), pybind11::arg("K2"));
}
