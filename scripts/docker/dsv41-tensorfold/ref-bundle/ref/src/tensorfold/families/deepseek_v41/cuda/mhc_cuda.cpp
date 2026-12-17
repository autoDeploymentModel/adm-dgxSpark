// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of mhc_cuda.cu (TF_DSV41_MHC_CUDA; mhc_cuda.py checks shapes, strides and alignment before calling).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void dsv41_mhc_run_cuda(const at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
                        at::Tensor&, at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&,
                        at::Tensor&, at::Tensor&, int64_t, int64_t, double, double, double, int64_t);
std::vector<int64_t> dsv41_mhc_info_cuda(int64_t);

static void check(const at::Tensor& t, std::initializer_list<at::ScalarType> dts, const char* name) {
    if (!t.numel()) return;                       // an absent operand
    bool ok = false;
    for (auto d : dts) ok = ok || t.scalar_type() == d;
    TORCH_CHECK(t.is_cuda() && ok, "mhc_cuda: ", name, " has the wrong device or dtype");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "mhc_cuda: ", name, " not 16-byte aligned");
}

void run(const at::Tensor& x, at::Tensor xout, const at::Tensor& g, const at::Tensor& post, const at::Tensor& comb,
         const at::Tensor& pre, const at::Tensor& fn, const at::Tensor& base, const at::Tensor& scale,
         at::Tensor part, at::Tensor c, at::Tensor tap, const at::Tensor& nw, at::Tensor out, at::Tensor opre,
         at::Tensor opost, at::Tensor ocomb, at::Tensor cnt, int64_t R, int64_t mode, double eps, double hc_eps,
         double post_alpha, int64_t iters) {
    const auto bf = at::kBFloat16, f32 = at::kFloat;
    check(x, {bf}, "x");
    check(xout, {bf}, "xout");
    check(g, {bf, f32}, "gathered");
    check(fn, {bf, f32}, "fn");
    check(nw, {bf, f32}, "norm_w");
    check(part, {f32}, "part");
    check(c, {bf}, "c");
    check(tap, {bf}, "tap");
    check(out, {bf}, "out");
    check(cnt, {at::kInt}, "counter");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 4 * 5120 && x.stride(1) == 1 && x.stride(0) % 8 == 0,
                "mhc_cuda: x [R, 4 D] with D = 5,120, unit stride, rows 16-byte aligned");
    TORCH_CHECK(R >= 1 && R <= 16 && x.size(0) >= R && cnt.numel() >= 1 && part.numel() >= R * 4 * 40 * 32 &&
                out.numel() >= R * 5120 && c.numel() >= R * 5120, "mhc_cuda: 1 <= R <= 16 and buffers sized");
    c10::cuda::CUDAGuard guard(x.device());
    dsv41_mhc_run_cuda(x, xout, g, post, comb, pre, fn, base, scale, part, c, tap, nw, out, opre, opost, ocomb, cnt,
                       R, mode, eps, hc_eps, post_alpha, iters);
}

std::vector<int64_t> info(int64_t device) { return dsv41_mhc_info_cuda(device); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &run);
    m.def("info", &info);
}
