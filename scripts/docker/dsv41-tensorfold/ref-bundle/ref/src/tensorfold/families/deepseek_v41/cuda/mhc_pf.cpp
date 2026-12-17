// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of mhc_pf.cu (TF_DSV41_MHC_PF; mhc_pf.py checks shapes, strides and alignment before calling).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void dsv41_mhc_pf_run_cuda(const at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, int64_t,
                           int64_t);

static void check(const at::Tensor& t, std::initializer_list<at::ScalarType> dts, const char* name) {
    if (!t.numel()) return;                       // an absent operand
    bool ok = false;
    for (auto d : dts) ok = ok || t.scalar_type() == d;
    TORCH_CHECK(t.is_cuda() && ok, "mhc_pf: ", name, " has the wrong device or dtype");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "mhc_pf: ", name, " not 16-byte aligned");
}

void run(const at::Tensor& x, at::Tensor xout, const at::Tensor& g, const at::Tensor& post, const at::Tensor& comb,
         const at::Tensor& pre, const at::Tensor& fn, at::Tensor part, at::Tensor c, at::Tensor tap, int64_t R,
         int64_t mode) {
    const auto bf = at::kBFloat16, f32 = at::kFloat;
    check(x, {bf}, "x");
    check(xout, {bf}, "xout");
    check(g, {bf, f32}, "gathered");
    check(fn, {bf, f32}, "fn");
    check(part, {f32}, "part");
    check(c, {bf}, "c");
    check(tap, {bf}, "tap");
    TORCH_CHECK(fn.numel() == 24LL * 4 * 5120 && fn.is_contiguous(), "mhc_pf: fn [24, 4 D] contiguous");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 4 * 5120 && x.stride(1) == 1 && x.stride(0) % 8 == 0,
                "mhc_pf: x [R, 4 D] with D = 5,120, unit stride, rows 16-byte aligned");
    TORCH_CHECK(R >= 1 && x.size(0) >= R && part.numel() >= R * 4 * 40 * 32 && c.numel() >= R * 5120,
                "mhc_pf: R >= 1 and buffers sized");
    TORCH_CHECK(mode >= 0 && mode <= 2, "mhc_pf: mode 0 (boundary), 1 / 2 (site)");
    if (mode == 0) {
        TORCH_CHECK(xout.numel() >= R * 4 * 5120 && g.dim() == 3 && g.size(1) >= R && g.size(2) == 5120 &&
                    g.stride(2) == 1 && g.stride(1) == 5120, "mhc_pf: xout and gathered [world, R, D]");
    }
    c10::cuda::CUDAGuard guard(x.device());
    dsv41_mhc_pf_run_cuda(x, xout, g, post, comb, pre, fn, part, c, tap, R, mode);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
