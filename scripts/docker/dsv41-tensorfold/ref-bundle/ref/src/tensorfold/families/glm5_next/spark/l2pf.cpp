// Bindings of the L2 prefetch kernels (patches/0460, GLM53_TF_L2PF; l2pf.cu). Launches go on the CURRENT stream
// (l2pf.py switches to its side stream first), so they are captured in CUDA graphs like any kernel.

#include <stdint.h>

#include <stdexcept>
#include <string>

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace tfl2pf {

cudaError_t launch_segments(const int64_t *table, int n, int grid, int threads, uint32_t chunk, bool bulk,
                            cudaStream_t stream);
cudaError_t launch_experts(const int32_t *ids, const int32_t *count, int maxu, const int64_t *bases, int nmat,
                           int64_t stride_bytes, int64_t bytes, int64_t experts, int grid, int threads, uint32_t chunk,
                           bool bulk, cudaStream_t stream);

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("l2pf: ") + what + ": " + cudaGetErrorString(e));
    }
}

static void chunk_ok(int64_t chunk) {
    if (chunk < 16 || chunk % 16 != 0 || chunk > (int64_t(1) << 24)) {
        throw std::invalid_argument("l2pf: chunk must be a multiple of 16 bytes in [16, 16 MiB]");
    }
}

// table: int64 [n, 2] on the device, (address, bytes) rows; addresses 16-byte aligned, bytes multiples of 16
void segments(torch::Tensor table, int64_t grid, int64_t threads, int64_t chunk, bool bulk) {
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kInt64 && table.dim() == 2 && table.size(1) == 2 &&
                    table.is_contiguous(),
                "l2pf.segments: an int64 [n, 2] contiguous CUDA table");
    chunk_ok(chunk);
    if (table.size(0) == 0) {
        return;
    }
    check(launch_segments(table.data_ptr<int64_t>(), int(table.size(0)), int(grid), int(threads), uint32_t(chunk), bulk,
                          c10::cuda::getCurrentCUDAStream().stream()),
          "segments launch");
}

// ids int32 [MAXU], count int32 [1]: qmm.Group; bases int64 [nmat] (device addresses of expert 0 of each matrix)
void experts(torch::Tensor ids, torch::Tensor count, torch::Tensor bases, int64_t stride_bytes, int64_t bytes,
             int64_t n_experts, int64_t grid, int64_t threads, int64_t chunk, bool bulk) {
    TORCH_CHECK(ids.is_cuda() && ids.scalar_type() == torch::kInt32 && ids.is_contiguous(), "l2pf.experts: ids");
    TORCH_CHECK(count.is_cuda() && count.scalar_type() == torch::kInt32 && count.numel() >= 1, "l2pf.experts: count");
    TORCH_CHECK(bases.is_cuda() && bases.scalar_type() == torch::kInt64 && bases.is_contiguous(), "l2pf.experts: bases");
    TORCH_CHECK(bytes > 0 && bytes % 16 == 0 && bytes <= stride_bytes, "l2pf.experts: bytes a multiple of 16, <= stride");
    chunk_ok(chunk);
    check(launch_experts(ids.data_ptr<int32_t>(), count.data_ptr<int32_t>(), int(ids.numel()),
                         bases.data_ptr<int64_t>(), int(bases.numel()), stride_bytes, bytes, n_experts, int(grid),
                         int(threads), uint32_t(chunk), bulk, c10::cuda::getCurrentCUDAStream().stream()),
          "experts launch");
}

}  // namespace tfl2pf

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("segments", &tfl2pf::segments);
    m.def("experts", &tfl2pf::experts);
}
