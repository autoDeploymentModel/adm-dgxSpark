// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of x3gm.cu (TF_DSV41_FAST_EXPERTS=gm: fast prefill routed experts; x3gm.py).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void dsv41_x3gm_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                            const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, bool, int64_t, bool, double);
void dsv41_x3gm_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, bool);
void dsv41_x3gm_rot_cuda(const at::Tensor&, int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t);
void dsv41_x3gm_dequant_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

static void check_plan(const at::Tensor& order, const at::Tensor& pe, const at::Tensor& poff, const at::Tensor& pcnt,
                       const at::Tensor& npass, const at::Tensor& ticket) {
    check(order, at::kInt, "order");
    check(pe, at::kInt, "pe");
    check(poff, at::kInt, "poff");
    check(pcnt, at::kInt, "pcnt");
    check(npass, at::kInt, "npass");
    check(ticket, at::kInt, "ticket");
}

static void check_words(const at::Tensor& t, int64_t K, int64_t N, int64_t k2, const char* name) {
    check(t, at::kInt, name);
    TORCH_CHECK(t.dim() == 4 && t.size(1) * 16 == K && t.size(2) * 16 == N && t.size(3) == 4 * k2, name,
                ": trellis words [E, K/16, N/16, 4 K2]");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, ": 16-byte aligned");
}

// Xd [P, N] = fp16 rotated SwiGLU of gate / up (K = D, N = this rank's width); shx: xg feeds both matrices
void gateup(const at::Tensor& xg, const at::Tensor& xu, const at::Tensor& tg, const at::Tensor& tu,
            const at::Tensor& order, const at::Tensor& pe, const at::Tensor& poff, const at::Tensor& pcnt,
            const at::Tensor& npass, const at::Tensor& ticket, const at::Tensor& svh_g, const at::Tensor& svh_u,
            const at::Tensor& suh_d, at::Tensor xd, int64_t K, int64_t N, int64_t k2, bool shx, int64_t cfg,
            bool use_ticket, double limit) {
    check(xg, at::kHalf, "xg");
    check(xu, at::kHalf, "xu");
    check_words(tg, K, N, k2, "tg");
    check_words(tu, K, N, k2, "tu");
    TORCH_CHECK(tg.sizes() == tu.sizes(), "gate and up trellis shapes");
    check_plan(order, pe, poff, pcnt, npass, ticket);
    check(svh_g, at::kHalf, "svh_g");
    check(svh_u, at::kHalf, "svh_u");
    check(suh_d, at::kHalf, "suh_d");
    check(xd, at::kHalf, "xd");
    TORCH_CHECK(xg.size(-1) == K && xd.size(-1) == N && xd.size(0) >= order.size(0) && xg.size(0) >= order.size(0),
                "gateup: X [P, K], Xd [P, N]");
    TORCH_CHECK(svh_g.size(-1) == N && svh_u.size(-1) == N && suh_d.size(-1) == N, "gateup: scales [E, N]");
    TORCH_CHECK(cfg >= 0 && cfg < 6, "gateup: cfg 0..5 (x3gm.cu GM_GU*)");
    c10::cuda::CUDAGuard guard(xg.device());
    dsv41_x3gm_gateup_cuda(xg, xu, tg, tu, order, pe, poff, pcnt, npass, ticket, svh_g, svh_u, suh_d, xd, K, N, k2,
                           shx, cfg, use_ticket, limit);
}

// Y [P, N] fp32 = the down projection of Xd (K = this rank's width, N = D), * svh_d
void down(const at::Tensor& xd, const at::Tensor& td, const at::Tensor& order, const at::Tensor& pe,
          const at::Tensor& poff, const at::Tensor& pcnt, const at::Tensor& npass, const at::Tensor& ticket,
          const at::Tensor& svh_d, at::Tensor y, int64_t K, int64_t N, int64_t k2, int64_t cfg, bool use_ticket) {
    check(xd, at::kHalf, "xd");
    check_words(td, K, N, k2, "td");
    check_plan(order, pe, poff, pcnt, npass, ticket);
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    TORCH_CHECK(xd.size(-1) == K && y.size(-1) == N && y.size(0) >= order.size(0) && xd.size(0) >= order.size(0),
                "down: Xd [P, K], Y [P, N]");
    TORCH_CHECK(svh_d.size(-1) == N, "down: svh_d [E, N]");
    TORCH_CHECK(cfg >= 0 && cfg < 5, "down: cfg 0..4 (x3gm.cu GM_DN*)");
    c10::cuda::CUDAGuard guard(xd.device());
    dsv41_x3gm_down_cuda(xd, td, order, pe, poff, pcnt, npass, ticket, svh_d, y, K, N, k2, cfg, use_ticket);
}

// out_m [pairs, K] fp16 = rotated x rows of the routed pairs (mats 1: out0 only)
void rot(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0, const at::Tensor& suh1,
         at::Tensor out0, at::Tensor out1, int64_t K, int64_t slots, int64_t pairs, int64_t mats) {
    TORCH_CHECK(x.is_cuda() && (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf), "x: bf16/fp16");
    check(pick, at::kInt, "pick");
    check(suh0, at::kHalf, "suh0");
    check(suh1, at::kHalf, "suh1");
    check(out0, at::kHalf, "out0");
    check(out1, at::kHalf, "out1");
    TORCH_CHECK(K % 128 == 0 && pick.numel() >= pairs && out0.numel() >= pairs * K && (mats == 1 || mats == 2) &&
                (mats == 1 || out1.numel() >= pairs * K), "rot: shapes");
    c10::cuda::CUDAGuard guard(x.device());
    dsv41_x3gm_rot_cuda(x, x_stride, pick, suh0, suh1, out0, out1, K, slots, pairs, mats);
}

void dequant(const at::Tensor& t, at::Tensor out, int64_t k2) {
    check(out, at::kHalf, "out");
    const int64_t K = out.size(0), N = out.size(1);
    check(t, at::kInt, "t");
    TORCH_CHECK(K % 16 == 0 && N % 16 == 0 && t.numel() == K * N / 256 * 4 * k2, "dequant: words [K/16, N/16, 4 K2]");
    c10::cuda::CUDAGuard guard(t.device());
    dsv41_x3gm_dequant_cuda(t, out, K, N, k2);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gateup", &gateup);
    m.def("down", &down);
    m.def("rot", &rot);
    m.def("dequant", &dequant);
}
