// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jay Leaton. The DeepSeek-V4.1-Flash family of TensorFold (Apache-2.0): see THIRD_PARTY_NOTICES.md.
//
// Binding of xmap.cu (G15, TF_DSV41_XMAP): every launch goes on the CURRENT stream (xmap.py switches to its side
// stream for the prefetch), so CUDA graphs capture them like any kernel.

#include <stdint.h>

#include <stdexcept>
#include <string>

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace dsv41_xmap {

struct Map {
    const int *ids;
    const long long *ctr;
    const int *hdr;
    int R, S;
    int smax;
    int W;
    long long slot_stride;
    long long layer_off;
    int use_prev;
};

struct Weights {
    const long long *gate_ptr;
    const int *gate_k2;
    int E;
    int K, N, SK;
};

cudaError_t launch_prefetch(const Map &m, const Weights &w, uint32_t cap, uint64_t budget, uint32_t chunk,
                            uint64_t ns_per_piece, cudaStream_t stream);
cudaError_t launch_record(const int *src, int R, int S, int src_stride, int *ring, const long long *ctr, int W,
                          long long slot_stride, long long layer_off, int smax, cudaStream_t stream);
cudaError_t launch_advance(long long *ctr, int *hdr, int W, int R, cudaStream_t stream);

static void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("xmap: ") + what + ": " + cudaGetErrorString(e));
}

static void int32_cuda(const torch::Tensor &t, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32, "xmap: ", name, " must be an int32 CUDA tensor");
}

static void weights_of(Weights &w, const torch::Tensor &gate_ptr, const torch::Tensor &gate_k2, int64_t E, int64_t K,
                       int64_t N, int64_t SK) {
    TORCH_CHECK(gate_ptr.is_cuda() && gate_ptr.scalar_type() == torch::kInt64 && gate_ptr.is_contiguous(),
                "xmap: gate_ptr int64 contiguous CUDA");
    int32_cuda(gate_k2, "gate_k2");
    TORCH_CHECK(E >= 1 && E <= gate_ptr.size(0) && gate_k2.size(0) == gate_ptr.size(0), "xmap: E past the table");
    TORCH_CHECK(K % 16 == 0 && N % 16 == 0 && SK >= 1 && (K / 16) % SK == 0, "xmap: K, N multiples of 16; SK | K/16");
    w.gate_ptr = reinterpret_cast<const long long *>(gate_ptr.data_ptr<int64_t>());
    w.gate_k2 = gate_k2.data_ptr<int>();
    w.E = int(E);
    w.K = int(K);
    w.N = int(N);
    w.SK = int(SK);
}

static void knobs(int64_t cap, int64_t budget, int64_t chunk, int64_t ns) {
    if (cap < 0 || budget < 16 || chunk < 16 || chunk % 16 != 0 || chunk > (int64_t(1) << 24) || ns < 0 ||
        cap > (int64_t(1) << 31))
        throw std::invalid_argument("xmap: cap >= 0, budget >= 16, chunk a multiple of 16 in [16, 16 MiB], ns >= 0");
}

// this window's map: ids [R, S] int32 (row stride ids.stride(0))
void prefetch_now(torch::Tensor ids, torch::Tensor gate_ptr, torch::Tensor gate_k2, int64_t E, int64_t K, int64_t N,
                  int64_t SK, int64_t cap, int64_t budget, int64_t chunk, int64_t ns_per_piece) {
    int32_cuda(ids, "ids");
    TORCH_CHECK(ids.dim() == 2 && ids.stride(1) == 1 && ids.size(0) * ids.size(1) <= 128, "xmap: ids [R, S], R*S <= 128");
    knobs(cap, budget, chunk, ns_per_piece);
    Map m{};
    m.ids = ids.data_ptr<int>();
    m.R = int(ids.size(0));
    m.S = int(ids.size(1));
    m.smax = int(ids.stride(0));
    m.W = 1;
    m.use_prev = 0;
    Weights w{};
    weights_of(w, gate_ptr, gate_k2, E, K, N, SK);
    if (m.R == 0) return;
    check(launch_prefetch(m, w, uint32_t(cap), uint64_t(budget), uint32_t(chunk), uint64_t(ns_per_piece),
                          c10::cuda::getCurrentCUDAStream().stream()),
          "prefetch");
}

// the previous window's map of ``layer`` from the ring [W, layers, rmax, S]
void prefetch_prev(torch::Tensor ring, torch::Tensor ctr, torch::Tensor hdr, int64_t layer, torch::Tensor gate_ptr,
                   torch::Tensor gate_k2, int64_t E, int64_t K, int64_t N, int64_t SK, int64_t cap, int64_t budget,
                   int64_t chunk, int64_t ns_per_piece) {
    int32_cuda(ring, "ring");
    int32_cuda(hdr, "hdr");
    TORCH_CHECK(ring.dim() == 4 && ring.is_contiguous() && ring.size(2) * ring.size(3) <= 128,
                "xmap: ring [W, layers, rows, S] contiguous, rows*S <= 128");
    TORCH_CHECK(ctr.is_cuda() && ctr.scalar_type() == torch::kInt64 && ctr.numel() == 1, "xmap: ctr int64 [1]");
    TORCH_CHECK(hdr.numel() == ring.size(0), "xmap: hdr [W]");
    TORCH_CHECK(layer >= 0 && layer < ring.size(1), "xmap: layer past the ring");
    knobs(cap, budget, chunk, ns_per_piece);
    Map m{};
    m.ids = ring.data_ptr<int>();
    m.ctr = reinterpret_cast<const long long *>(ctr.data_ptr<int64_t>());
    m.hdr = hdr.data_ptr<int>();
    m.S = int(ring.size(3));
    m.smax = int(ring.size(3));
    m.W = int(ring.size(0));
    m.slot_stride = ring.stride(0);
    m.layer_off = layer * ring.stride(1);
    m.use_prev = 1;
    Weights w{};
    weights_of(w, gate_ptr, gate_k2, E, K, N, SK);
    check(launch_prefetch(m, w, uint32_t(cap), uint64_t(budget), uint32_t(chunk), uint64_t(ns_per_piece),
                          c10::cuda::getCurrentCUDAStream().stream()),
          "prefetch_prev");
}

// src [R, S'] int32 (S' <= the ring's S) into ring slot (*ctr % W), layer ``layer``
void record(torch::Tensor src, torch::Tensor ring, torch::Tensor ctr, int64_t layer) {
    int32_cuda(src, "src");
    int32_cuda(ring, "ring");
    TORCH_CHECK(src.dim() == 2 && src.stride(1) == 1, "xmap: src [R, S] unit-stride rows");
    TORCH_CHECK(ring.dim() == 4 && ring.is_contiguous(), "xmap: ring [W, layers, rows, S]");
    TORCH_CHECK(src.size(0) <= ring.size(2) && src.size(1) <= ring.size(3), "xmap: src wider than the ring");
    TORCH_CHECK(ctr.is_cuda() && ctr.scalar_type() == torch::kInt64 && ctr.numel() == 1, "xmap: ctr int64 [1]");
    TORCH_CHECK(layer >= 0 && layer < ring.size(1), "xmap: layer past the ring");
    if (src.size(0) == 0) return;
    check(launch_record(src.data_ptr<int>(), int(src.size(0)), int(src.size(1)), int(src.stride(0)),
                        ring.data_ptr<int>(), reinterpret_cast<const long long *>(ctr.data_ptr<int64_t>()),
                        int(ring.size(0)), ring.stride(0), layer * ring.stride(1), int(ring.size(3)),
                        c10::cuda::getCurrentCUDAStream().stream()),
          "record");
}

void advance(torch::Tensor ctr, torch::Tensor hdr, int64_t rows) {
    TORCH_CHECK(ctr.is_cuda() && ctr.scalar_type() == torch::kInt64 && ctr.numel() == 1, "xmap: ctr int64 [1]");
    int32_cuda(hdr, "hdr");
    check(launch_advance(reinterpret_cast<long long *>(ctr.data_ptr<int64_t>()), hdr.data_ptr<int>(),
                         int(hdr.numel()), int(rows), c10::cuda::getCurrentCUDAStream().stream()),
          "advance");
}

}  // namespace dsv41_xmap

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prefetch_now", &dsv41_xmap::prefetch_now);
    m.def("prefetch_prev", &dsv41_xmap::prefetch_prev);
    m.def("record", &dsv41_xmap::record);
    m.def("advance", &dsv41_xmap::advance);
}
