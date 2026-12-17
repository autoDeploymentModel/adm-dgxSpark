// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of pfdense (TF_DSV41_PF_DENSE=fused; pfdense.py, pfdense.cuh). Every bound the kernels rely on is checked
// here (shapes, dtypes, 16-byte alignment of the cp.async sources, whole stages of K, the words' extent), so a wrong
// call from Python is an error, never an out-of-bounds read or write.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "pfdense_args.h"

using dsv41_pfd::Args;

static bool aligned(const at::Tensor& x, int bytes) { return reinterpret_cast<uintptr_t>(x.data_ptr()) % bytes == 0; }

static bool width_ok(int64_t K2, bool lanes) {
    return K2 == 8 || K2 == 10 || K2 == 12 || (K2 == 16 && !lanes);
}

static bool run(int64_t K2, const Args& a, bool lanes, int cfg, cudaStream_t s) {
    switch (K2) {
    case 8: return dsv41_pfd::run_k8(a, lanes, cfg, s);
    case 10: return dsv41_pfd::run_k10(a, lanes, cfg, s);
    case 12: return dsv41_pfd::run_k12(a, lanes, cfg, s);
    case 16: return dsv41_pfd::run_k16(a, lanes, cfg, s);
    default: return false;
    }
}

// y [M, N] (out: a view of fp16 / bf16 / fp32, unit column stride) = epi(xh @ W_q) for the trellis words T
void gemm(const at::Tensor& xh, const at::Tensor& T, int64_t stride_k, int64_t stride_nb, const at::Tensor& svh,
          const c10::optional<at::Tensor>& bias, at::Tensor& out, int64_t K2, bool lanes, int64_t cfg, int64_t group) {
    TORCH_CHECK(width_ok(K2, lanes), "pfdense: K2 8, 10, 12 (strips / stored / lanes) or 16 (strips / stored)");
    int c[5];
    dsv41_pfd::cfg_of((int)cfg, c);
    TORCH_CHECK(c[0] > 0, "pfdense: unknown configuration ", cfg);
    const int KS = c[3];
    TORCH_CHECK(xh.is_cuda() && xh.scalar_type() == at::kHalf && xh.dim() == 2 && xh.is_contiguous() && aligned(xh, 16),
                "pfdense: xh must be a contiguous, 16-byte aligned fp16 CUDA [M, K]");
    const int64_t M = xh.size(0), K = xh.size(1), N = out.dim() == 2 ? out.size(1) : -1;
    TORCH_CHECK(M >= 1 && M < (1LL << 31) && K % 128 == 0 && K >= 128 && K % (16 * KS) == 0,
                "pfdense: K a multiple of 128 and of the configuration's ", 16 * KS, "-wide stages");
    TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.size(0) == M && N % 128 == 0 && N >= 128 && out.stride(1) == 1,
                "pfdense: out must be an [M, N] CUDA view with unit column stride, N a multiple of 128");
    int ot;
    if (out.scalar_type() == at::kFloat) ot = dsv41_pfd::OUT_F32;
    else if (out.scalar_type() == at::kBFloat16) ot = dsv41_pfd::OUT_BF16;
    else if (out.scalar_type() == at::kHalf) ot = dsv41_pfd::OUT_F16;
    else TORCH_CHECK(false, "pfdense: out must be fp16, bf16 or fp32");
    TORCH_CHECK(out.stride(0) % 2 == 0 && out.stride(0) >= N && aligned(out, ot == dsv41_pfd::OUT_F32 ? 8 : 4),
                "pfdense: out's row stride must be even and >= N, its data aligned for pair stores");
    TORCH_CHECK(T.is_cuda() && T.scalar_type() == at::kInt && T.is_contiguous() && aligned(T, 16),
                "pfdense: words must be contiguous, 16-byte aligned int32 on the GPU");
    const int64_t TW = 4 * K2;
    TORCH_CHECK(stride_k % 4 == 0 && stride_nb % 4 == 0 && stride_k >= 8 * TW && stride_nb >= 8 * TW,
                "pfdense: word strides must be whole 16-byte chunks and cover a k step's 8 tiles");
    const int64_t last = (K / 16 - 1) * stride_k + (N / 128 - 1) * stride_nb + 8 * TW;
    TORCH_CHECK(last <= T.numel(), "pfdense: the strides reach past the words (", last, " > ", T.numel(), ")");
    TORCH_CHECK(svh.is_cuda() && svh.scalar_type() == at::kHalf && svh.is_contiguous() && svh.numel() == N &&
                aligned(svh, 4), "pfdense: svh must be fp16 [N]");
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->scalar_type() == at::kHalf && bias->is_contiguous() &&
                    bias->numel() == N && aligned(*bias, 4), "pfdense: bias must be fp16 [N]");
    }
    TORCH_CHECK(group >= 1 && group <= 1024, "pfdense: group 1-1024");
    const at::cuda::CUDAGuard guard(xh.device());
    Args a{};
    a.xh = xh.data_ptr();
    a.T = reinterpret_cast<const uint32_t*>(T.data_ptr());
    a.stride_k = stride_k;
    a.stride_nb = stride_nb;
    a.svh = svh.data_ptr();
    a.bias = bias ? bias->data_ptr() : nullptr;
    a.out = out.data_ptr();
    a.o_stride = out.stride(0);
    a.M = (int)M;
    a.K = (int)K;
    a.N = (int)N;
    a.group = (int)group;
    a.out_type = ot;
    TORCH_CHECK(run(K2, a, lanes, (int)cfg, at::cuda::getCurrentCUDAStream()), "pfdense: no kernel for K2=", K2,
                lanes ? " lanes" : " strips", " cfg ", cfg);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// [BM, WM, WN, KS, NST, threads, shared bytes, blocks an SM] of a configuration at (K2, layout)
std::vector<int64_t> describe(int64_t K2, bool lanes, int64_t cfg) {
    TORCH_CHECK(width_ok(K2, lanes), "pfdense: no kernels for K2=", K2, lanes ? " lanes" : "");
    long long o[8];
    switch (K2) {
    case 8: dsv41_pfd::describe_k8(lanes, (int)cfg, o); break;
    case 10: dsv41_pfd::describe_k10(lanes, (int)cfg, o); break;
    case 12: dsv41_pfd::describe_k12(lanes, (int)cfg, o); break;
    default: dsv41_pfd::describe_k16(lanes, (int)cfg, o); break;
    }
    return std::vector<int64_t>(o, o + 8);
}

// tests: W_q [K, N] fp16 through the kernel's own decode and fragment order
void dequant(const at::Tensor& T, at::Tensor& W, int64_t stride_k, int64_t stride_nb, int64_t K2, bool lanes) {
    TORCH_CHECK(width_ok(K2, lanes), "pfdense: no kernels for K2=", K2, lanes ? " lanes" : "");
    TORCH_CHECK(W.is_cuda() && W.scalar_type() == at::kHalf && W.dim() == 2 && W.is_contiguous(), "pfdense: W fp16");
    TORCH_CHECK(T.is_cuda() && T.scalar_type() == at::kInt && T.is_contiguous() && aligned(T, 16), "pfdense: words");
    const int64_t K = W.size(0), N = W.size(1), TW = 4 * K2;
    TORCH_CHECK(K % 32 == 0 && N % 128 == 0 && stride_k % 4 == 0 && stride_nb % 4 == 0, "pfdense: dequant shape");
    TORCH_CHECK((K / 16 - 1) * stride_k + (N / 128 - 1) * stride_nb + 8 * TW <= T.numel(), "pfdense: dequant strides");
    const at::cuda::CUDAGuard guard(T.device());
    const auto s = at::cuda::getCurrentCUDAStream();
    const auto* t = reinterpret_cast<const uint32_t*>(T.data_ptr());
    bool ok = false;
    switch (K2) {
    case 8: ok = dsv41_pfd::dequant_k8(lanes, t, stride_k, stride_nb, W.data_ptr(), (int)K, (int)N, s); break;
    case 10: ok = dsv41_pfd::dequant_k10(lanes, t, stride_k, stride_nb, W.data_ptr(), (int)K, (int)N, s); break;
    case 12: ok = dsv41_pfd::dequant_k12(lanes, t, stride_k, stride_nb, W.data_ptr(), (int)K, (int)N, s); break;
    default: ok = dsv41_pfd::dequant_k16(lanes, t, stride_k, stride_nb, W.data_ptr(), (int)K, (int)N, s); break;
    }
    TORCH_CHECK(ok, "pfdense: no dequant kernel");
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> cfg_list() {
    std::vector<int64_t> v;
    for (int i = 0; i < DSV41_PFD_NCFG; ++i) {
        int c[5];
        dsv41_pfd::cfg_of(i, c);
        v.insert(v.end(), c, c + 5);
    }
    return v;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &gemm, "the dense EXL3 prefill GEMM with the trellis decoded in it (pfdense.cuh)");
    m.def("describe", &describe, "a configuration's tiles, shared memory and blocks an SM");
    m.def("dequant", &dequant, "W_q through the kernel's decode (tests)");
    m.def("cfg_list", &cfg_list, "the configurations built, (BM, WM, WN, KS, NST) each");
}
