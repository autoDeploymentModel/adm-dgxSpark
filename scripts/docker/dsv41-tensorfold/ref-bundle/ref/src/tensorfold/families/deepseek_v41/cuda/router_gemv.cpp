// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of router_gemv.cu (TF_DSV41_ROUTER=gemv; router_gemv.py).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void dsv41_rg_route_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&,
                         at::Tensor&, at::Tensor&, int64_t, int64_t, double, int64_t, int64_t, int64_t, bool, bool,
                         at::Tensor&, at::Tensor&, at::Tensor&, int64_t, bool);

static void check(const at::Tensor& t, at::ScalarType dt, const char* name, bool contiguous = true) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == dt && (!contiguous || t.is_contiguous()), name,
                ": expected a ", contiguous ? "contiguous " : "", "CUDA tensor of the right dtype");
}

void route(const at::Tensor& X, const at::Tensor& W, const at::Tensor& B, at::Tensor pick, at::Tensor wts,
           at::Tensor LG, at::Tensor cnt, int64_t K, int64_t slots, double scale, int64_t rt, int64_t nw, int64_t ew,
           bool select, bool kit, at::Tensor gid, at::Tensor gcnt, at::Tensor gmem, int64_t GE, bool group) {
    check(X, at::kBFloat16, "x", false);
    check(W, at::kBFloat16, "weight");
    check(B, at::kFloat, "bias");
    check(pick, at::kInt, "pick");
    check(wts, at::kFloat, "wts");
    check(LG, at::kFloat, "logits");
    check(cnt, at::kInt, "counters");
    TORCH_CHECK(X.dim() == 2 && W.dim() == 2 && B.numel() == W.size(0),
                "router_gemv: x [R, D], weight [E, D], bias [E]");
    TORCH_CHECK(pick.numel() >= X.size(0) * slots && wts.numel() >= X.size(0) * slots,
                "router_gemv: pick / wts too small");
    if (group) {
        check(gid, at::kInt, "group ids");
        check(gcnt, at::kInt, "group count");
        check(gmem, at::kInt, "group members");
    }
    c10::cuda::CUDAGuard guard(X.device());
    dsv41_rg_route_cuda(X, W, B, pick, wts, LG, cnt, K, slots, scale, rt, nw, ew, select, kit, gid, gcnt, gmem, GE,
                        group);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("route", &route);
}
