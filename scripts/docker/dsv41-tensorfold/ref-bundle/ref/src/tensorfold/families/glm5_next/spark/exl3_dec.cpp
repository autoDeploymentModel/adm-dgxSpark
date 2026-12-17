// patches/0130: bindings of exl3_dec.cu (the decode-window EXL3 expert kernels, GLM53_TF_DECODE_KERNELS=v2).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void exl3_dec_rot_in_cuda(const at::Tensor&, int64_t, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, bool);
void exl3_dec_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t,
                          int64_t, int64_t, int64_t, double, bool);
void exl3_dec_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t,
                        int64_t, int64_t, bool);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

void rot_in(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0,
            const at::Tensor& suh1, at::Tensor out0, at::Tensor out1, int64_t rows, int64_t K, int64_t slots,
            bool pdl) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "x: bf16 CUDA");
    check(pick, at::kInt, "pick");
    check(suh0, at::kHalf, "suh0");
    check(suh1, at::kHalf, "suh1");
    check(out0, at::kHalf, "out0");
    check(out1, at::kHalf, "out1");
    TORCH_CHECK(K % 128 == 0, "K must be a multiple of 128");
    c10::cuda::CUDAGuard guard(x.device());
    exl3_dec_rot_in_cuda(x, x_stride, pick, suh0, suh1, out0, out1, rows, K, slots, pdl);
}

void gateup(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, at::Tensor Z,
            const at::Tensor& svh_g, const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor xd, at::Tensor cnt,
            int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt, double limit, bool pdl) {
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
    TORCH_CHECK(cnt.numel() >= uids.size(0) * (N / 128), "counters too small");
    c10::cuda::CUDAGuard guard(XG.device());
    exl3_dec_gateup_cuda(XG, XU, TG, TU, uids, ucount, members, Z, svh_g, svh_u, suh_d, xd, cnt, K, N, P, SK, slots,
                         nt, limit, pdl);
}

void down(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
          const at::Tensor& members, at::Tensor Z, const at::Tensor& svh_d, at::Tensor y, at::Tensor cnt, int64_t K,
          int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt, bool pdl) {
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
    TORCH_CHECK(cnt.numel() >= uids.size(0) * (N / 128), "counters too small");
    c10::cuda::CUDAGuard guard(XD.device());
    exl3_dec_down_cuda(XD, TD, uids, ucount, members, Z, svh_d, y, cnt, K, N, P, SK, slots, nt, pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rot_in", &rot_in);
    m.def("gateup", &gateup);
    m.def("down", &down);
}
