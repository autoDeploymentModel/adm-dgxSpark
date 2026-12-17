// patches/0440: bindings of q4_stream.cu (persistent streaming 4-bit matmul for decode windows, GLM53_TF_DEC_QMM=1).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void q4_stream_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                    at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, bool);

void q4_stream(const at::Tensor& x, const at::Tensor& xs, const at::Tensor& w, const at::Tensor& s,
               const at::Tensor& b, at::Tensor out, at::Tensor part, at::Tensor cnt, int64_t n, int64_t k, int64_t sk,
               int64_t gps, int64_t stages, int64_t ctas, bool pdl, bool serial) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.stride(1) == 1, "x: bf16 rows");
    TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= 64 && x.size(1) == k && k % 64 == 0, "x: 1-64 rows of K");
    TORCH_CHECK(x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x: 16-byte rows");
    TORCH_CHECK(xs.is_cuda() && xs.scalar_type() == at::kFloat && xs.stride(1) == 1 && xs.size(0) == x.size(0) &&
                xs.size(1) >= k / 64, "xs: fp32 group sums");
    TORCH_CHECK(w.is_cuda() && w.scalar_type() == at::kInt && w.is_contiguous() &&
                w.numel() == ((n + 63) / 64) * (k / 64) * 512, "w: tiled 4-bit words");
    TORCH_CHECK(s.is_cuda() && s.scalar_type() == at::kBFloat16 && s.is_contiguous() && s.numel() == (k / 64) * n,
                "s: [K/64, N] bf16");
    TORCH_CHECK(b.is_cuda() && b.scalar_type() == at::kBFloat16 && b.is_contiguous() && b.numel() == (k / 64) * n,
                "b: [K/64, N] bf16");
    TORCH_CHECK(n % 8 == 0, "N must be a multiple of 8");
    for (const at::Tensor* t : {&w, &s, &b})
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "weights: 16-byte aligned");
    TORCH_CHECK(out.is_cuda() && (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kFloat) &&
                out.size(0) == x.size(0) && out.size(1) == n && out.stride(1) == 1, "out: (M, N) rows");
    TORCH_CHECK((k / 64) % sk == 0 && ((k / 64) / sk) % gps == 0, "K slices / groups a stage");
    TORCH_CHECK(part.is_cuda() && part.scalar_type() == at::kFloat, "part: fp32");
    TORCH_CHECK(sk == 1 || serial || part.numel() >= sk * x.size(0) * n, "part too small");
    TORCH_CHECK(cnt.is_cuda() && cnt.scalar_type() == at::kInt, "cnt: int32");
    TORCH_CHECK(sk == 1 || serial || cnt.numel() >= (n + 63) / 64, "counters too small");
    c10::cuda::CUDAGuard guard(x.device());
    q4_stream_cuda(x, xs, w, s, b, out, part, cnt, n, k, sk, gps, stages, ctas, pdl, serial);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("q4_stream", &q4_stream); }
