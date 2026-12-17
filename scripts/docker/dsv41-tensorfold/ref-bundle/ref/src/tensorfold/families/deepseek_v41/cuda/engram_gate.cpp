// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
// Bindings of engram_gate.cu (engram_gate.py). Host buffers are passed as addresses (pinned, mapped under UVA).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

cudaError_t dsv41_engram_gate_copy(long long*, int, int, const unsigned char*, long long, unsigned char*, long long,
                                   long long, int, cudaStream_t);

// the device address of pinned host memory (the same value under UVA; cudaHostGetDevicePointer where it differs)
int64_t device_ptr(int64_t host) {
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, reinterpret_cast<void*>(host), 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return host;
    }
    return reinterpret_cast<int64_t>(d);
}

void gate_copy(int64_t ctl, int64_t ready, int64_t err_slot, int64_t base, int64_t stride, at::Tensor dst,
               int64_t nbytes, int64_t timeout_ns) {
    TORCH_CHECK(dst.is_cuda() && dst.is_contiguous(), "engram_gate: dst must be a contiguous CUDA tensor");
    TORCH_CHECK(nbytes >= 0 && nbytes <= dst.numel() * (int64_t)dst.element_size(), "engram_gate: dst too small");
    c10::cuda::CUDAGuard guard(dst.device());
    const bool vec = base % 16 == 0 && stride % 16 == 0 && reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0;
    C10_CUDA_CHECK(dsv41_engram_gate_copy(reinterpret_cast<long long*>(ctl), (int)ready, (int)err_slot,
                                          reinterpret_cast<const unsigned char*>(base), (long long)stride,
                                          static_cast<unsigned char*>(dst.data_ptr()), (long long)nbytes,
                                          (long long)timeout_ns, vec ? 1 : 0, at::cuda::getCurrentCUDAStream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gate_copy", &gate_copy);
    m.def("device_ptr", &device_ptr);
}
