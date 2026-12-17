// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
//
// Binding of l2pace.cu (G14, TF_DSV41_L2PF_PACE_GBPS): the launch goes on the CURRENT stream (l2pf.py switches to its
// side stream first), so CUDA graphs capture it like any kernel.

#include <stdint.h>

#include <stdexcept>
#include <string>

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace dsv41_l2pace {

cudaError_t launch_paced(const int64_t *table, int n, int ctas, uint32_t chunk, uint64_t ns_per_piece,
                         uint64_t delay_ns, cudaStream_t stream);

// table: int64 [n, 2] (address, bytes) on the device; pieces of ``chunk`` bytes, one every ``ns_per_piece`` over all
// ``ctas`` CTAs, the first ``delay_ns`` after the kernel starts
void paced(torch::Tensor table, int64_t ctas, int64_t chunk, int64_t ns_per_piece, int64_t delay_ns) {
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kInt64 && table.dim() == 2 && table.size(1) == 2 &&
                    table.is_contiguous(),
                "l2pace.paced: an int64 [n, 2] contiguous CUDA table");
    if (chunk < 16 || chunk % 16 != 0 || chunk > (int64_t(1) << 24)) {
        throw std::invalid_argument("l2pace: chunk must be a multiple of 16 bytes in [16, 16 MiB]");
    }
    if (ctas < 1 || ctas > 64 || ns_per_piece < 0 || delay_ns < 0) {
        throw std::invalid_argument("l2pace: ctas 1..64, ns_per_piece and delay_ns >= 0");
    }
    if (table.size(0) == 0) {
        return;
    }
    cudaError_t e = launch_paced(table.data_ptr<int64_t>(), int(table.size(0)), int(ctas), uint32_t(chunk),
                                 uint64_t(ns_per_piece), uint64_t(delay_ns), c10::cuda::getCurrentCUDAStream().stream());
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("l2pace: launch: ") + cudaGetErrorString(e));
    }
}

}  // namespace dsv41_l2pace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paced", &dsv41_l2pace::paced);
}
