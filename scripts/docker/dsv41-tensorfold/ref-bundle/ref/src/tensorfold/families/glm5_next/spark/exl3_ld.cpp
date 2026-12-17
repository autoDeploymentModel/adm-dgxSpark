// patches/0580: bindings of exl3_ld.cu (exl3.cu's grouped kernel with a deeper load path, the same bits;
// GLM53_TF_DEC_EXPERT_LOADS=1).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void exl3_ld_grouped_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t,
                          int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

// exl3.cpp's ``grouped`` (the same arguments, the same Z) plus the load path: ld 0 = ld.global.nc.v4 + staging,
// 1 = 32-bit ld.global.nc, 2 = cp.async ring; pd = k steps in flight a warp; probe 0 (real) / 1-3 (timing only);
// pdl: launch as a programmatic dependent (the prologue overlaps the previous kernel; sm_90+).
void grouped(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
             const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, at::Tensor Z, int64_t mats,
             int64_t K, int64_t N, int64_t P, int64_t SK, int64_t slots, int64_t nt, int64_t ld, int64_t pd,
             int64_t probe, bool pdl) {
    const int64_t E = T0.size(0);
    check(X0, at::kHalf, "X0");
    check(X1, at::kHalf, "X1");
    check(T0, at::kInt, "T0");
    check(T1, at::kInt, "T1");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(Z, at::kFloat, "Z");
    TORCH_CHECK(Z.numel() >= mats * SK * P * N, "Z too small");
    TORCH_CHECK(T0.data_ptr() != nullptr && reinterpret_cast<uintptr_t>(T0.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(T1.data_ptr()) % 16 == 0, "trellis words must be 16-byte aligned");
    c10::cuda::CUDAGuard guard(X0.device());
    exl3_ld_grouped_cuda(X0, X1, T0, T1, uids, ucount, members, Z, mats, K, N, P, SK, slots, nt, ld, pd, probe, E, pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped", &grouped);
}
