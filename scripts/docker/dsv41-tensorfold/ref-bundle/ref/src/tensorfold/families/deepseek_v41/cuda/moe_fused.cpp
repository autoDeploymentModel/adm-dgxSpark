// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of moe_fused.cu (TF_DSV41_MOE_FUSED; moe_fused.py).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void dsv41_mf_route_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&,
                         at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, double, bool, bool, bool, int64_t,
                         int64_t, double, double, at::Tensor&, at::Tensor&, at::Tensor&, const at::Tensor&,
                         const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
                         bool);
void dsv41_mf_combine2_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
                            const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                            int64_t, int64_t);

static void check(const at::Tensor& t, at::ScalarType dt, const char* name, bool contiguous = true) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == dt && (!contiguous || t.is_contiguous()), name,
                ": expected a ", contiguous ? "contiguous " : "", "CUDA tensor of the right dtype");
}

void route(const at::Tensor& X, const at::Tensor& W, const at::Tensor& B, at::Tensor pick, at::Tensor wts,
           at::Tensor pickr, at::Tensor LG, at::Tensor cnt, int64_t K, int64_t slots, double scale, bool kit,
           bool prune, bool kept, int64_t min_k, int64_t drop, double min_w, double topp, at::Tensor gid,
           at::Tensor gcnt, at::Tensor gmem, const at::Tensor& suh_g, const at::Tensor& suh_u, at::Tensor xg,
           at::Tensor xu, int64_t rt, int64_t nw, int64_t help, int64_t rk, int64_t ge, bool fast) {
    check(X, at::kBFloat16, "x", false);
    check(W, at::kBFloat16, "weight");
    check(B, at::kFloat, "bias");
    check(pick, at::kInt, "pick");
    check(wts, at::kFloat, "wts");
    check(pickr, at::kInt, "pickr");
    check(LG, at::kFloat, "logits");
    check(cnt, at::kInt, "counters");
    check(gid, at::kInt, "group ids");
    check(gcnt, at::kInt, "group count");
    check(gmem, at::kInt, "group members");
    check(suh_g, at::kHalf, "suh_g");
    check(suh_u, at::kHalf, "suh_u");
    check(xg, at::kHalf, "xg");
    check(xu, at::kHalf, "xu");
    TORCH_CHECK(X.dim() == 2 && W.dim() == 2 && B.numel() == W.size(0), "moe_fused: x [R, D], weight [E, D], bias [E]");
    c10::cuda::CUDAGuard guard(X.device());
    dsv41_mf_route_cuda(X, W, B, pick, wts, pickr, LG, cnt, K, slots, scale, kit, prune, kept, min_k, drop, min_w,
                        topp, gid, gcnt, gmem, suh_g, suh_u, xg, xu, rt, nw, help, rk, ge, fast);
}

void combine2(const at::Tensor& Z, const at::Tensor& Zs, const at::Tensor& pick, const at::Tensor& svh_d,
              at::Tensor y, const at::Tensor& wts, at::Tensor out, int64_t rows, int64_t P, int64_t Ps, int64_t D,
              int64_t SK, int64_t slots, int64_t E, int64_t ks) {
    check(Z, at::kFloat, "Z");
    check(Zs, at::kFloat, "Zs");
    check(pick, at::kInt, "pick");
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    check(wts, at::kFloat, "wts");
    check(out, at::kFloat, "out");
    c10::cuda::CUDAGuard guard(Z.device());
    dsv41_mf_combine2_cuda(Z, Zs, pick, svh_d, y, wts, out, rows, P, Ps, D, SK, slots, E, ks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("route", &route);
    m.def("combine2", &combine2);
}
