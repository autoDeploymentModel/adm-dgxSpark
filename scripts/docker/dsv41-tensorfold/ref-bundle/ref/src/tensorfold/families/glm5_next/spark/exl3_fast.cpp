// patches/0080: bindings of exl3_fast.cu (the fast-prefill EXL3 expert kernels).
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void exl3_fast_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, double);
void exl3_fast_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t);
// patches/0170: the fat variants and the one-matrix input rotation
void exl3_fat_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, double, bool,
                          int64_t, bool);
void exl3_fat_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, bool);
// patches/0260: the once variants (two work items a CTA sharing their trellis decode; fat's bits)
void exl3_once_gateup_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                           const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, double, bool,
                           bool, bool, int64_t);
void exl3_once_down_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, bool, bool,
                         int64_t);
void exl3_rot_in1_cuda(const at::Tensor&, int64_t, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t,
                       int64_t, int64_t);

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t && x.is_contiguous(), name,
                ": expected a contiguous CUDA tensor of the right dtype");
}

void gateup(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
            const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const at::Tensor& svh_g,
            const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor xd, int64_t K, int64_t N, int64_t slots,
            double limit) {
    check(XG, at::kHalf, "XG");
    check(XU, at::kHalf, "XU");
    check(TG, at::kInt, "TG");
    check(TU, at::kInt, "TU");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_g, at::kHalf, "svh_g");
    check(svh_u, at::kHalf, "svh_u");
    check(suh_d, at::kHalf, "suh_d");
    check(xd, at::kHalf, "xd");
    TORCH_CHECK(XG.size(-1) == K && XU.size(-1) == K && xd.size(-1) == N, "gateup: X [P, K], Xd [P, N]");
    TORCH_CHECK(TG.size(1) * 16 == K && TG.size(2) * 16 == N && TG.sizes() == TU.sizes(), "gateup: trellis shapes");
    TORCH_CHECK(svh_g.size(-1) == N && svh_u.size(-1) == N && suh_d.size(-1) == N, "gateup: scales [E, N]");
    c10::cuda::CUDAGuard guard(XG.device());
    exl3_fast_gateup_cuda(XG, XU, TG, TU, uids, ucount, members, svh_g, svh_u, suh_d, xd, K, N, slots, limit);
}

void down(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
          const at::Tensor& members, const at::Tensor& svh_d, at::Tensor y, int64_t K, int64_t N, int64_t slots) {
    check(XD, at::kHalf, "XD");
    check(TD, at::kInt, "TD");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    TORCH_CHECK(XD.size(-1) == K && y.size(-1) == N, "down: Xd [P, K], Y [P, N]");
    TORCH_CHECK(TD.size(1) * 16 == K && TD.size(2) * 16 == N, "down: trellis shape");
    TORCH_CHECK(svh_d.size(-1) == N, "down: scales [E, N]");
    c10::cuda::CUDAGuard guard(XD.device());
    exl3_fast_down_cuda(XD, TD, uids, ucount, members, svh_d, y, K, N, slots);
}

// patches/0170: ``gateup``'s contract; ``shared_x``: both matrices multiply XG (XU is not read); stages 3 | 4
void gateup_fat(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const at::Tensor& svh_g,
                const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor xd, int64_t K, int64_t N, int64_t slots,
                double limit, bool shared_x, int64_t stages, bool ticket) {
    check(XG, at::kHalf, "XG");
    if (!shared_x) check(XU, at::kHalf, "XU");
    check(TG, at::kInt, "TG");
    check(TU, at::kInt, "TU");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_g, at::kHalf, "svh_g");
    check(svh_u, at::kHalf, "svh_u");
    check(suh_d, at::kHalf, "suh_d");
    check(xd, at::kHalf, "xd");
    TORCH_CHECK(XG.size(-1) == K && (shared_x || XU.size(-1) == K) && xd.size(-1) == N, "gateup_fat: X [P, K], Xd [P, N]");
    TORCH_CHECK(TG.size(1) * 16 == K && TG.size(2) * 16 == N && TG.sizes() == TU.sizes(), "gateup_fat: trellis shapes");
    TORCH_CHECK(svh_g.size(-1) == N && svh_u.size(-1) == N && suh_d.size(-1) == N, "gateup_fat: scales [E, N]");
    c10::cuda::CUDAGuard guard(XG.device());
    exl3_fat_gateup_cuda(XG, XU, TG, TU, uids, ucount, members, svh_g, svh_u, suh_d, xd, K, N, slots, limit, shared_x,
                         stages, ticket);
}

void down_fat(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
              const at::Tensor& members, const at::Tensor& svh_d, at::Tensor y, int64_t K, int64_t N, int64_t slots,
              int64_t stages, bool ticket) {
    check(XD, at::kHalf, "XD");
    check(TD, at::kInt, "TD");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    TORCH_CHECK(XD.size(-1) == K && y.size(-1) == N, "down_fat: Xd [P, K], Y [P, N]");
    TORCH_CHECK(TD.size(1) * 16 == K && TD.size(2) * 16 == N, "down_fat: trellis shape");
    TORCH_CHECK(svh_d.size(-1) == N, "down_fat: scales [E, N]");
    c10::cuda::CUDAGuard guard(XD.device());
    exl3_fat_down_cuda(XD, TD, uids, ucount, members, svh_d, y, K, N, slots, stages, ticket);
}

// patches/0260: ``gateup_fat``'s contract without the stage count; ``pair``: two passes of an expert share a decode;
// ``probe`` (timing only; outputs are garbage): 1 = no trellis decode, 2 = no mma
void gateup_once(const at::Tensor& XG, const at::Tensor& XU, const at::Tensor& TG, const at::Tensor& TU,
                 const at::Tensor& uids, const at::Tensor& ucount, const at::Tensor& members, const at::Tensor& svh_g,
                 const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor xd, int64_t K, int64_t N, int64_t slots,
                 double limit, bool shared_x, bool ticket, bool pair, int64_t probe) {
    check(XG, at::kHalf, "XG");
    if (!shared_x) check(XU, at::kHalf, "XU");
    check(TG, at::kInt, "TG");
    check(TU, at::kInt, "TU");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_g, at::kHalf, "svh_g");
    check(svh_u, at::kHalf, "svh_u");
    check(suh_d, at::kHalf, "suh_d");
    check(xd, at::kHalf, "xd");
    TORCH_CHECK(XG.size(-1) == K && (shared_x || XU.size(-1) == K) && xd.size(-1) == N, "gateup_once: X [P, K], Xd [P, N]");
    TORCH_CHECK(TG.size(1) * 16 == K && TG.size(2) * 16 == N && TG.sizes() == TU.sizes(), "gateup_once: trellis shapes");
    TORCH_CHECK(svh_g.size(-1) == N && svh_u.size(-1) == N && suh_d.size(-1) == N, "gateup_once: scales [E, N]");
    c10::cuda::CUDAGuard guard(XG.device());
    exl3_once_gateup_cuda(XG, XU, TG, TU, uids, ucount, members, svh_g, svh_u, suh_d, xd, K, N, slots, limit, shared_x,
                          ticket, pair, probe);
}

void down_once(const at::Tensor& XD, const at::Tensor& TD, const at::Tensor& uids, const at::Tensor& ucount,
               const at::Tensor& members, const at::Tensor& svh_d, at::Tensor y, int64_t K, int64_t N, int64_t slots,
               bool ticket, bool pair, int64_t probe) {
    check(XD, at::kHalf, "XD");
    check(TD, at::kInt, "TD");
    check(uids, at::kInt, "uids");
    check(ucount, at::kInt, "ucount");
    check(members, at::kInt, "members");
    check(svh_d, at::kHalf, "svh_d");
    check(y, at::kFloat, "y");
    TORCH_CHECK(XD.size(-1) == K && y.size(-1) == N, "down_once: Xd [P, K], Y [P, N]");
    TORCH_CHECK(TD.size(1) * 16 == K && TD.size(2) * 16 == N, "down_once: trellis shape");
    TORCH_CHECK(svh_d.size(-1) == N, "down_once: scales [E, N]");
    c10::cuda::CUDAGuard guard(XD.device());
    exl3_once_down_cuda(XD, TD, uids, ucount, members, svh_d, y, K, N, slots, ticket, pair, probe);
}

// exl3.cu ``rot_in``'s first output only (x bf16 [rows, >= K] with row stride x_stride; out0 [rows * slots, K] fp16)
void rot_in1(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0, at::Tensor out0,
             int64_t rows, int64_t K, int64_t slots) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16, "rot_in1: x bf16");
    check(pick, at::kInt, "pick");
    check(suh0, at::kHalf, "suh0");
    check(out0, at::kHalf, "out0");
    TORCH_CHECK(out0.size(-1) == K && out0.size(0) >= rows * slots, "rot_in1: out0 [rows * slots, K]");
    c10::cuda::CUDAGuard guard(x.device());
    exl3_rot_in1_cuda(x, x_stride, pick, suh0, out0, rows, K, slots);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gateup", &gateup);
    m.def("down", &down);
    m.def("gateup_fat", &gateup_fat);        // patches/0170
    m.def("down_fat", &down_fat);
    m.def("rot_in1", &rot_in1);
    m.def("gateup_once", &gateup_once,       // patches/0260
          py::arg("XG"), py::arg("XU"), py::arg("TG"), py::arg("TU"), py::arg("uids"), py::arg("ucount"),
          py::arg("members"), py::arg("svh_g"), py::arg("svh_u"), py::arg("suh_d"), py::arg("xd"), py::arg("K"),
          py::arg("N"), py::arg("slots"), py::arg("limit"), py::arg("shared_x"), py::arg("ticket"), py::arg("pair"),
          py::arg("probe") = 0);
    m.def("down_once", &down_once, py::arg("XD"), py::arg("TD"), py::arg("uids"), py::arg("ucount"),
          py::arg("members"), py::arg("svh_d"), py::arg("y"), py::arg("K"), py::arg("N"), py::arg("slots"),
          py::arg("ticket"), py::arg("pair"), py::arg("probe") = 0);
}
