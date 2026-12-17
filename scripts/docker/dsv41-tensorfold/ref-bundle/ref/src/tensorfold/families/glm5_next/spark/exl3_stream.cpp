// patches/0440: bindings of exl3_stream.cu (persistent streaming EXL3 expert kernels for decode windows,
// GLM53_TF_DEC_EXPERTS=1).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void exl3_stream_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                             const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&,
                             const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int64_t, int64_t, double, bool, int64_t);
void exl3_stream_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

void gateup(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, at::Tensor Z,
            const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor xd, at::Tensor cnt,
            int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt, int64_t stages, int64_t ctas,
            double limit, bool pdl, int64_t probe) {
    check(XG, at::kHalf, "XG");
    check(XU, at::kHalf, "XU");
    check(TG, at::kInt, "TG");
    check(TU, at::kInt, "TU");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(Z, at::kFloat, "Z");
    check(svh_g, at::kHalf, "svh_g");
    check(svh_u, at::kHalf, "svh_u");
    check(suh_d, at::kHalf, "suh_d");
    check(xd, at::kHalf, "xd");
    check(cnt, at::kInt, "cnt");
    TORCH_CHECK(Z.numel() >= 2 * SK * P * N, "Z too small");
    TORCH_CHECK(cnt.numel() >= ((members.size(1) + 15) / 16) * uids.size(0) * (N / 128), "counters too small");
    TORCH_CHECK(XG.size(1) == K && XU.size(1) == K && xd.size(1) == N, "row widths");
    c10::cuda::CUDAGuard guard(XG.device());
    exl3_stream_gateup_cuda(XG, XU, TG, TU, uids, ucount, members, Z, svh_g, svh_u, suh_d, xd, cnt, K, N, P, SK, slots,
                            nt, stages, ctas, limit, pdl, probe);
}

void down(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
          const at::Tensor& members, at::Tensor Z, const at::Tensor& svh_d, at::Tensor y, at::Tensor cnt, int64_t K,
          int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt, int64_t stages, int64_t ctas, bool pdl,
          int64_t probe) {
    check(XD, at::kHalf, "XD");
    check(TD, at::kInt, "TD");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(Z, at::kFloat, "Z");
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    check(cnt, at::kInt, "cnt");
    TORCH_CHECK(Z.numel() >= SK * P * N, "Z too small");
    TORCH_CHECK(cnt.numel() >= ((members.size(1) + 15) / 16) * uids.size(0) * (N / 128), "counters too small");
    TORCH_CHECK(XD.size(1) == K && y.size(1) == N, "row widths");
    c10::cuda::CUDAGuard guard(XD.device());
    exl3_stream_down_cuda(XD, TD, uids, ucount, members, Z, svh_d, y, cnt, K, N, P, SK, slots, nt, stages, ctas, pdl,
                          probe);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gateup", &gateup);
    m.def("down", &down);
}
