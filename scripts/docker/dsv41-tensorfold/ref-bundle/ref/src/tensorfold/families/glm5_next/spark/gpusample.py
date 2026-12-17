"""patches/0450: the keyed sampler (``exact_sampling.choose_rows``), the greedy pick and the drafts' probability
(``decode._probability``) on the GPU, with the host's bits.

The host draws a token from a row's gathered candidates (every rank's top k + MARGIN values and token ids) with
numpy in float64:

    order candidates by (value desc, id asc); keep the first k (top_k, else all);
    scaled = float64(value) / max(T, 1e-6)
    top_p cut: probs = exp(scaled - max); probs /= probs.sum(); keep = #(cumsum(probs) < top_p) + 1
    token  = argmax (first) of  scaled - log(-log(u(seed, position, id)))   over the kept candidates

and greedy is the first candidate of the order. ``_choose_kernel`` computes the same float64 operations in the same
order, so the token is the same, bit for bit:

- ``u``: splitmix64 on uint64 (wrapping), ``(x >> 11) * 2^-53 + 2^-54`` (the product is exact, one rounded add).
- ``log`` and ``exp``: numpy calls libm for float64 on aarch64 (glibc 2.39 in the image, Ubuntu 24.04). ``_log`` /
  ``_exp`` are that build's instruction sequences (``__log`` / ``__exp``, GLIBC_2.29 symbols, disassembled from
  Ubuntu's arm64 libm.so.6 2.39-0ubuntu8.9): the same table lookups, the same fused multiply-adds (``fmadd`` /
  ``fmsub``, where GCC contracted glibc's C) and the same separate multiplies and adds elsewhere, with glibc's own
  tables (``_LOG_*``, ``_EXP_*``, read from that binary and equal to e_log_data.c / e_exp_data.c). Every operation is
  an IEEE-754 double operation with round-to-nearest, so the GPU gives the same bits. The kernels are compiled with
  ``enable_fp_fusion=False`` (no contraction the host does not do).
- ``probs.sum()``: numpy's pairwise summation (8 accumulators from the first 8 elements, strided adds, the ((0+1) +
  (2+3)) + ((4+5) + (6+7)) combine, the rest added in order; fewer than 8: in order from -0.0), over the candidates
  in their order. ``cumsum``: in order. Division: IEEE.
- The order: a candidate's rank is the number of candidates before it in (value desc, id asc); ids are distinct
  (the ranks hold disjoint vocabulary halves), so ranks are a permutation. float32 compares (-0.0 == 0.0), as numpy's.
- ``argmax``: the lowest rank among the maximal scores (numpy's first maximum).

Limits (``fits``): at most 128 candidates kept a row (top_k, or every gathered candidate when top_k is 0) and 256
gathered (world x (top_k + MARGIN)); a row outside them is drawn on the host (the caller's fallback). ``_log`` reads
the uniforms (2^-54 .. 1: 1 - 2^-54 rounds to 1.0) and their -log (0, or 1.1e-16 .. 37.5): positive normal numbers
and zero (-inf, as glibc). ``_exp`` covers every input (-inf .. 0 here; overflow, underflow and subnormal results as
glibc's ``specialcase``).

Tests: tests/test_gpu_sampler_interpreter.py (the kernel in Triton's interpreter against ``choose_rows``, the greedy
lexsort and ``_probability``, and ``_log`` / ``_exp`` against numpy, bit for bit), tests/test_gpu_round_compile.py
(sm_121 PTX: ``fma.rn.f64`` / ``div.rn.f64`` only where written, no contraction), tests/libm_a64.py (the port against
the aarch64 libm itself, run in unicorn).
"""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
import torch
import triton
import triton.language as tl


MAX_KEEP = 128           # candidates a row may keep (numpy's pairwise sum has one level up to 128)
MAX_GATHERED = 256       # candidates a row may gather (world x k)
GOLDEN = 0x9E3779B97F4A7C15
POS_MUL = 0xD1B54A32D192ED03

# glibc 2.39 __log_data (aarch64 libm.so.6 2.39-0ubuntu8.9, == e_log_data.c): ln2hi, ln2lo, poly[5] (A), poly1[11]
# (B); then tab[128] = (invc, logc)
_LOG_HEAD = (
    0x3fe62e42fefa3800, 0x3d2ef35793c76730, 0xbfe0000000000001, 0x3fd555555551305b,
    0xbfcfffffffeb4590, 0x3fc999b324f10111, 0xbfc55575e506c89f, 0xbfe0000000000000,
    0x3fd5555555555577, 0xbfcffffffffffdcb, 0x3fc999999995dd0c, 0xbfc55555556745a7,
    0x3fc24924a344de30, 0xbfbfffffa4423d65, 0x3fbc7184282ad6ca, 0xbfb999eb43b068ff,
    0x3fb78182f7afd085, 0xbfb5521375d145cd,
)
_LOG_TAB = (
    0x3ff734f0c3e0de9f, 0xbfd7cc7f79e69000, 0x3ff713786a2ce91f, 0xbfd76feec20d0000,
    0x3ff6f26008fab5a0, 0xbfd713e31351e000, 0x3ff6d1a61f138c7d, 0xbfd6b85b38287800,
    0x3ff6b1490bc5b4d1, 0xbfd65d5590807800, 0x3ff69147332f0cba, 0xbfd602d076180000,
    0x3ff6719f18224223, 0xbfd5a8ca86909000, 0x3ff6524f99a51ed9, 0xbfd54f4356035000,
    0x3ff63356aa8f24c4, 0xbfd4f637c36b4000, 0x3ff614b36b9ddc14, 0xbfd49da7fda85000,
    0x3ff5f66452c65c4c, 0xbfd445923989a800, 0x3ff5d867b5912c4f, 0xbfd3edf439b0b800,
    0x3ff5babccb5b90de, 0xbfd396ce448f7000, 0x3ff59d61f2d91a78, 0xbfd3401e17bda000,
    0x3ff5805612465687, 0xbfd2e9e2ef468000, 0x3ff56397cee76bd3, 0xbfd2941b3830e000,
    0x3ff54725e2a77f93, 0xbfd23ec58cda8800, 0x3ff52aff42064583, 0xbfd1e9e129279000,
    0x3ff50f22dbb2bddf, 0xbfd1956d2b48f800, 0x3ff4f38f4734ded7, 0xbfd141679ab9f800,
    0x3ff4d843cfde2840, 0xbfd0edd094ef9800, 0x3ff4bd3ec078a3c8, 0xbfd09aa518db1000,
    0x3ff4a27fc3e0258a, 0xbfd047e65263b800, 0x3ff4880524d48434, 0xbfcfeb224586f000,
    0x3ff46dce1b192d0b, 0xbfcf474a7517b000, 0x3ff453d9d3391854, 0xbfcea4443d103000,
    0x3ff43a2744b4845a, 0xbfce020d44e9b000, 0x3ff420b54115f8fb, 0xbfcd60a22977f000,
    0x3ff40782da3ef4b1, 0xbfccc00104959000, 0x3ff3ee8f5d57fe8f, 0xbfcc202956891000,
    0x3ff3d5d9a00b4ce9, 0xbfcb81178d811000, 0x3ff3bd60c010c12b, 0xbfcae2c9ccd3d000,
    0x3ff3a5242b75dab8, 0xbfca45402e129000, 0x3ff38d22cd9fd002, 0xbfc9a877681df000,
    0x3ff3755bc5847a1c, 0xbfc90c6d69483000, 0x3ff35dce49ad36e2, 0xbfc87120a645c000,
    0x3ff34679984dd440, 0xbfc7d68fb4143000, 0x3ff32f5cceffcb24, 0xbfc73cb83c627000,
    0x3ff3187775a10d49, 0xbfc6a39a9b376000, 0x3ff301c8373e3990, 0xbfc60b3154b7a000,
    0x3ff2eb4ebb95f841, 0xbfc5737d76243000, 0x3ff2d50a0219a9d1, 0xbfc4dc7b8fc23000,
    0x3ff2bef9a8b7fd2a, 0xbfc4462c51d20000, 0x3ff2a91c7a0c1bab, 0xbfc3b08abc830000,
    0x3ff293726014b530, 0xbfc31b996b490000, 0x3ff27dfa5757a1f5, 0xbfc2875490a44000,
    0x3ff268b39b1d3bbf, 0xbfc1f3b9f879a000, 0x3ff2539d838ff5bd, 0xbfc160c8252ca000,
    0x3ff23eb7aac9083b, 0xbfc0ce7f57f72000, 0x3ff22a012ba940b6, 0xbfc03cdc49fea000,
    0x3ff2157996cc4132, 0xbfbf57bdbc4b8000, 0x3ff201201dd2fc9b, 0xbfbe370896404000,
    0x3ff1ecf4494d480b, 0xbfbd17983ef94000, 0x3ff1d8f5528f6569, 0xbfbbf9674ed8a000,
    0x3ff1c52311577e7c, 0xbfbadc79202f6000, 0x3ff1b17c74cb26e9, 0xbfb9c0c3e7288000,
    0x3ff19e010c2c1ab6, 0xbfb8a646b372c000, 0x3ff18ab07bb670bd, 0xbfb78d01b3ac0000,
    0x3ff1778a25efbcb6, 0xbfb674f145380000, 0x3ff1648d354c31da, 0xbfb55e0e6d878000,
    0x3ff151b990275fdd, 0xbfb4485cdea1e000, 0x3ff13f0ea432d24c, 0xbfb333d94d6aa000,
    0x3ff12c8b7210f9da, 0xbfb22079f8c56000, 0x3ff11a3028ecb531, 0xbfb10e4698622000,
    0x3ff107fbda8434af, 0xbfaffa6c6ad20000, 0x3ff0f5ee0f4e6bb3, 0xbfadda8d4a774000,
    0x3ff0e4065d2a9fce, 0xbfabbcece4850000, 0x3ff0d244632ca521, 0xbfa9a1894012c000,
    0x3ff0c0a77ce2981a, 0xbfa788583302c000, 0x3ff0af2f83c636d1, 0xbfa5715e67d68000,
    0x3ff09ddb98a01339, 0xbfa35c8a49658000, 0x3ff08cabaf52e7df, 0xbfa149e364154000,
    0x3ff07b9f2f4e28fb, 0xbf9e72c082eb8000, 0x3ff06ab58c358f19, 0xbf9a55f152528000,
    0x3ff059eea5ecf92c, 0xbf963d62cf818000, 0x3ff04949cdd12c90, 0xbf9228fb8caa0000,
    0x3ff038c6c6f0ada9, 0xbf8c317b20f90000, 0x3ff02865137932a9, 0xbf8419355daa0000,
    0x3ff0182427ea7348, 0xbf781203c2ec0000, 0x3ff008040614b195, 0xbf60040979240000,
    0x3fefe01ff726fa1a, 0x3f6feff384900000, 0x3fefa11cc261ea74, 0x3f87dc41353d0000,
    0x3fef6310b081992e, 0x3f93cea3c4c28000, 0x3fef25f63ceeadcd, 0x3f9b9fc114890000,
    0x3feee9c8039113e7, 0x3fa1b0d8ce110000, 0x3feeae8078cbb1ab, 0x3fa58a5bd001c000,
    0x3fee741aa29d0c9b, 0x3fa95c8340d88000, 0x3fee3a91830a99b5, 0x3fad276aef578000,
    0x3fee01e009609a56, 0x3fb07598e598c000, 0x3fedca01e577bb98, 0x3fb253f5e30d2000,
    0x3fed92f20b7c9103, 0x3fb42edd8b380000, 0x3fed5cac66fb5cce, 0x3fb606598757c000,
    0x3fed272caa5ede9d, 0x3fb7da76356a0000, 0x3fecf26e3e6b2ccd, 0x3fb9ab434e1c6000,
    0x3fecbe6da2a77902, 0x3fbb78c7bb0d6000, 0x3fec8b266d37086d, 0x3fbd431332e72000,
    0x3fec5894bd5d5804, 0x3fbf0a3171de6000, 0x3fec26b533bb9f8c, 0x3fc067152b914000,
    0x3febf583eeece73f, 0x3fc147858292b000, 0x3febc4fd75db96c1, 0x3fc2266ecdca3000,
    0x3feb951e0c864a28, 0x3fc303d7a6c55000, 0x3feb65e2c5ef3e2c, 0x3fc3dfc33c331000,
    0x3feb374867c9888b, 0x3fc4ba366b7a8000, 0x3feb094b211d304a, 0x3fc5933928d1f000,
    0x3feadbe885f2ef7e, 0x3fc66acd2418f000, 0x3feaaf1d31603da2, 0x3fc740f8ec669000,
    0x3fea82e63fd358a7, 0x3fc815c0f51af000, 0x3fea5740ef09738b, 0x3fc8e92954f68000,
    0x3fea2c2a90ab4b27, 0x3fc9bb3602f84000, 0x3fea01a01393f2d1, 0x3fca8bed1c2c0000,
    0x3fe9d79f24db3c1b, 0x3fcb5b515c01d000, 0x3fe9ae2505c7b190, 0x3fcc2967ccbcc000,
    0x3fe9852ef297ce2f, 0x3fccf635d5486000, 0x3fe95cbaeea44b75, 0x3fcdc1bd3446c000,
    0x3fe934c69de74838, 0x3fce8c01b8cfe000, 0x3fe90d4f2f6752e6, 0x3fcf5509c0179000,
    0x3fe8e6528effd79d, 0x3fd00e6c121fb800, 0x3fe8bfce9fcc007c, 0x3fd071b80e93d000,
    0x3fe899c0dabec30e, 0x3fd0d46b9e867000, 0x3fe87427aa2317fb, 0x3fd13687334bd000,
    0x3fe84f00acb39a08, 0x3fd1980d67234800, 0x3fe82a49e8653e55, 0x3fd1f8ffe0cc8000,
    0x3fe8060195f40260, 0x3fd2595fd7636800, 0x3fe7e22563e0a329, 0x3fd2b9300914a800,
    0x3fe7beb377dcb5ad, 0x3fd3187210436000, 0x3fe79baa679725c2, 0x3fd377266dec1800,
    0x3fe77907f2170657, 0x3fd3d54ffbaf3000, 0x3fe756cadbd6130c, 0x3fd432eee32fe000,
)
# glibc 2.39 __exp_data (the same binary, == e_exp_data.c): invln2N, shift, negln2hiN, negln2loN, poly[4] (C2..C5);
# then tab[256]
_EXP_HEAD = (
    0x40671547652b82fe, 0x4338000000000000, 0xbf762e42fefa0000, 0xbd0cf79abc9e3b3a,
    0x3fdffffffffffdbd, 0x3fc555555555543c, 0x3fa55555cf172b91, 0x3f81111167a4d017,
)
_EXP_TAB = (
    0x0000000000000000, 0x3ff0000000000000, 0x3c9b3b4f1a88bf6e, 0x3feff63da9fb3335,
    0xbc7160139cd8dc5d, 0x3fefec9a3e778061, 0xbc905e7a108766d1, 0x3fefe315e86e7f85,
    0x3c8cd2523567f613, 0x3fefd9b0d3158574, 0xbc8bce8023f98efa, 0x3fefd06b29ddf6de,
    0x3c60f74e61e6c861, 0x3fefc74518759bc8, 0x3c90a3e45b33d399, 0x3fefbe3ecac6f383,
    0x3c979aa65d837b6d, 0x3fefb5586cf9890f, 0x3c8eb51a92fdeffc, 0x3fefac922b7247f7,
    0x3c3ebe3d702f9cd1, 0x3fefa3ec32d3d1a2, 0xbc6a033489906e0b, 0x3fef9b66affed31b,
    0xbc9556522a2fbd0e, 0x3fef9301d0125b51, 0xbc5080ef8c4eea55, 0x3fef8abdc06c31cc,
    0xbc91c923b9d5f416, 0x3fef829aaea92de0, 0x3c80d3e3e95c55af, 0x3fef7a98c8a58e51,
    0xbc801b15eaa59348, 0x3fef72b83c7d517b, 0xbc8f1ff055de323d, 0x3fef6af9388c8dea,
    0x3c8b898c3f1353bf, 0x3fef635beb6fcb75, 0xbc96d99c7611eb26, 0x3fef5be084045cd4,
    0x3c9aecf73e3a2f60, 0x3fef54873168b9aa, 0xbc8fe782cb86389d, 0x3fef4d5022fcd91d,
    0x3c8a6f4144a6c38d, 0x3fef463b88628cd6, 0x3c807a05b0e4047d, 0x3fef3f49917ddc96,
    0x3c968efde3a8a894, 0x3fef387a6e756238, 0x3c875e18f274487d, 0x3fef31ce4fb2a63f,
    0x3c80472b981fe7f2, 0x3fef2b4565e27cdd, 0xbc96b87b3f71085e, 0x3fef24dfe1f56381,
    0x3c82f7e16d09ab31, 0x3fef1e9df51fdee1, 0xbc3d219b1a6fbffa, 0x3fef187fd0dad990,
    0x3c8b3782720c0ab4, 0x3fef1285a6e4030b, 0x3c6e149289cecb8f, 0x3fef0cafa93e2f56,
    0x3c834d754db0abb6, 0x3fef06fe0a31b715, 0x3c864201e2ac744c, 0x3fef0170fc4cd831,
    0x3c8fdd395dd3f84a, 0x3feefc08b26416ff, 0xbc86a3803b8e5b04, 0x3feef6c55f929ff1,
    0xbc924aedcc4b5068, 0x3feef1a7373aa9cb, 0xbc9907f81b512d8e, 0x3feeecae6d05d866,
    0xbc71d1e83e9436d2, 0x3feee7db34e59ff7, 0xbc991919b3ce1b15, 0x3feee32dc313a8e5,
    0x3c859f48a72a4c6d, 0x3feedea64c123422, 0xbc9312607a28698a, 0x3feeda4504ac801c,
    0xbc58a78f4817895b, 0x3feed60a21f72e2a, 0xbc7c2c9b67499a1b, 0x3feed1f5d950a897,
    0x3c4363ed60c2ac11, 0x3feece086061892d, 0x3c9666093b0664ef, 0x3feeca41ed1d0057,
    0x3c6ecce1daa10379, 0x3feec6a2b5c13cd0, 0x3c93ff8e3f0f1230, 0x3feec32af0d7d3de,
    0x3c7690cebb7aafb0, 0x3feebfdad5362a27, 0x3c931dbdeb54e077, 0x3feebcb299fddd0d,
    0xbc8f94340071a38e, 0x3feeb9b2769d2ca7, 0xbc87deccdc93a349, 0x3feeb6daa2cf6642,
    0xbc78dec6bd0f385f, 0x3feeb42b569d4f82, 0xbc861246ec7b5cf6, 0x3feeb1a4ca5d920f,
    0x3c93350518fdd78e, 0x3feeaf4736b527da, 0x3c7b98b72f8a9b05, 0x3feead12d497c7fd,
    0x3c9063e1e21c5409, 0x3feeab07dd485429, 0x3c34c7855019c6ea, 0x3feea9268a5946b7,
    0x3c9432e62b64c035, 0x3feea76f15ad2148, 0xbc8ce44a6199769f, 0x3feea5e1b976dc09,
    0xbc8c33c53bef4da8, 0x3feea47eb03a5585, 0xbc845378892be9ae, 0x3feea34634ccc320,
    0xbc93cedd78565858, 0x3feea23882552225, 0x3c5710aa807e1964, 0x3feea155d44ca973,
    0xbc93b3efbf5e2228, 0x3feea09e667f3bcd, 0xbc6a12ad8734b982, 0x3feea012750bdabf,
    0xbc6367efb86da9ee, 0x3fee9fb23c651a2f, 0xbc80dc3d54e08851, 0x3fee9f7df9519484,
    0xbc781f647e5a3ecf, 0x3fee9f75e8ec5f74, 0xbc86ee4ac08b7db0, 0x3fee9f9a48a58174,
    0xbc8619321e55e68a, 0x3fee9feb564267c9, 0x3c909ccb5e09d4d3, 0x3feea0694fde5d3f,
    0xbc7b32dcb94da51d, 0x3feea11473eb0187, 0x3c94ecfd5467c06b, 0x3feea1ed0130c132,
    0x3c65ebe1abd66c55, 0x3feea2f336cf4e62, 0xbc88a1c52fb3cf42, 0x3feea427543e1a12,
    0xbc9369b6f13b3734, 0x3feea589994cce13, 0xbc805e843a19ff1e, 0x3feea71a4623c7ad,
    0xbc94d450d872576e, 0x3feea8d99b4492ed, 0x3c90ad675b0e8a00, 0x3feeaac7d98a6699,
    0x3c8db72fc1f0eab4, 0x3feeace5422aa0db, 0xbc65b6609cc5e7ff, 0x3feeaf3216b5448c,
    0x3c7bf68359f35f44, 0x3feeb1ae99157736, 0xbc93091fa71e3d83, 0x3feeb45b0b91ffc6,
    0xbc5da9b88b6c1e29, 0x3feeb737b0cdc5e5, 0xbc6c23f97c90b959, 0x3feeba44cbc8520f,
    0xbc92434322f4f9aa, 0x3feebd829fde4e50, 0xbc85ca6cd7668e4b, 0x3feec0f170ca07ba,
    0x3c71affc2b91ce27, 0x3feec49182a3f090, 0x3c6dd235e10a73bb, 0x3feec86319e32323,
    0xbc87c50422622263, 0x3feecc667b5de565, 0x3c8b1c86e3e231d5, 0x3feed09bec4a2d33,
    0xbc91bbd1d3bcbb15, 0x3feed503b23e255d, 0x3c90cc319cee31d2, 0x3feed99e1330b358,
    0x3c8469846e735ab3, 0x3feede6b5579fdbf, 0xbc82dfcd978e9db4, 0x3feee36bbfd3f37a,
    0x3c8c1a7792cb3387, 0x3feee89f995ad3ad, 0xbc907b8f4ad1d9fa, 0x3feeee07298db666,
    0xbc55c3d956dcaeba, 0x3feef3a2b84f15fb, 0xbc90a40e3da6f640, 0x3feef9728de5593a,
    0xbc68d6f438ad9334, 0x3feeff76f2fb5e47, 0xbc91eee26b588a35, 0x3fef05b030a1064a,
    0x3c74ffd70a5fddcd, 0x3fef0c1e904bc1d2, 0xbc91bdfbfa9298ac, 0x3fef12c25bd71e09,
    0x3c736eae30af0cb3, 0x3fef199bdd85529c, 0x3c8ee3325c9ffd94, 0x3fef20ab5fffd07a,
    0x3c84e08fd10959ac, 0x3fef27f12e57d14b, 0x3c63cdaf384e1a67, 0x3fef2f6d9406e7b5,
    0x3c676b2c6c921968, 0x3fef3720dcef9069, 0xbc808a1883ccb5d2, 0x3fef3f0b555dc3fa,
    0xbc8fad5d3ffffa6f, 0x3fef472d4a07897c, 0xbc900dae3875a949, 0x3fef4f87080d89f2,
    0x3c74a385a63d07a7, 0x3fef5818dcfba487, 0xbc82919e2040220f, 0x3fef60e316c98398,
    0x3c8e5a50d5c192ac, 0x3fef69e603db3285, 0x3c843a59ac016b4b, 0x3fef7321f301b460,
    0xbc82d52107b43e1f, 0x3fef7c97337b9b5f, 0xbc892ab93b470dc9, 0x3fef864614f5a129,
    0x3c74b604603a88d3, 0x3fef902ee78b3ff6, 0x3c83c5ec519d7271, 0x3fef9a51fbc74c83,
    0xbc8ff7128fd391f0, 0x3fefa4afa2a490da, 0xbc8dae98e223747d, 0x3fefaf482d8e67f1,
    0x3c8ec3bc41aa2008, 0x3fefba1bee615a27, 0x3c842b94c3a9eb32, 0x3fefc52b376bba97,
    0x3c8a64a931d185ee, 0x3fefd0765b6e4540, 0xbc8e37bae43be3ed, 0x3fefdbfdad9cbe14,
    0x3c77893b4d91cd9d, 0x3fefe7c1819e90d8, 0x3c5305c14160cc89, 0x3feff3c22b8f71f1,
)


def _f64(u: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", u))[0]


def _i64(u: int) -> int:
    return u - (1 << 64) if u >> 63 else u


# CONST (float64): 0 ln2hi, 1 ln2lo, 2..6 A[0..4], 7..17 B[0..10], 18 invln2N, 19 negln2hiN, 20 negln2loN,
# 21..24 C2..C5, 25 2^27, 26 1.0, 27 -1.0, 28 2^1009, 29 2^-1022, 30 2^-53, 31 2^-54. (A float literal in a Triton
# kernel is a float32 constant: every float64 constant comes from this table.)
_CONST = tuple(_f64(u) for u in _LOG_HEAD) + (_f64(_EXP_HEAD[0]),) + tuple(_f64(u) for u in _EXP_HEAD[2:8]) + (
    2.0 ** 27, 1.0, -1.0, 2.0 ** 1009, 2.0 ** -1022, 2.0 ** -53, 2.0 ** -54)


@lru_cache(maxsize=8)
def tables(device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(CONST f64 [32], LOGT f64 [256]: (invc, logc) pairs, EXPT int64 [256]) on ``device``."""

    const = torch.tensor(_CONST, dtype=torch.float64)
    logt = torch.tensor([_f64(u) for u in _LOG_TAB], dtype=torch.float64)
    expt = torch.tensor([_i64(u) for u in _EXP_TAB], dtype=torch.int64)
    return const.to(device), logt.to(device), expt.to(device)


# -- the libm port (float64, elementwise; tensors of any shape) -----------------------------------------------------
@triton.jit
def _c(CONST, i: tl.constexpr):
    return tl.load(CONST + i)


@triton.jit
def _log(x, CONST, LOGT):
    """glibc 2.39 aarch64 ``__log`` for positive normal x and +-0 (-inf): both paths computed, the one glibc takes
    selected."""

    ix = x.to(tl.uint64, bitcast=True)
    near = (ix - 0x3FEE000000000000) <= 0x308FFFFFFFFFF          # 1 - 2^-4 <= x < 1 + 0x1.09p-4
    one = ix == 0x3FF0000000000000
    # -- close to 1 (poly1, B) --
    r = x - _c(CONST, 26)
    d1 = tl.fma(r, _c(CONST, 25), r)
    r2 = r * r
    d4 = tl.fma(_c(CONST, 15), r, _c(CONST, 14))
    rhi = tl.fma(-r, _c(CONST, 25), d1)
    r3 = r * r2
    d4 = tl.fma(_c(CONST, 16), r2, d4)
    d3 = tl.fma(_c(CONST, 12), r, _c(CONST, 11))
    d4 = tl.fma(_c(CONST, 17), r3, d4)
    hh = rhi * rhi
    d3 = tl.fma(_c(CONST, 13), r2, d3)
    hi = tl.fma(hh, _c(CONST, 7), r)
    d2 = tl.fma(_c(CONST, 9), r, _c(CONST, 8))
    d3 = tl.fma(d4, r3, d3)
    rlo = r - rhi
    rs = r + rhi
    d2 = tl.fma(_c(CONST, 10), r2, d2)
    b0rlo = _c(CONST, 7) * rlo
    lo = r - hi
    lo = tl.fma(hh, _c(CONST, 7), lo)
    d2 = tl.fma(d3, r3, d2)
    lo = tl.fma(b0rlo, rs, lo)
    lo = tl.fma(d2, r3, lo)
    y_near = hi + lo
    # -- the table path (poly, A) --
    tmp = ix - 0x3FE6000000000000
    i = ((tmp >> 45) & 127).to(tl.int32)
    k = tmp.to(tl.int64, bitcast=True) >> 52
    iz = ix - (tmp & 0xFFF0000000000000)
    kd = k.to(tl.int32).to(tl.float64)
    invc = tl.load(LOGT + 2 * i)
    logc = tl.load(LOGT + 2 * i + 1)
    z = iz.to(tl.float64, bitcast=True)
    w = tl.fma(_c(CONST, 0), kd, logc)
    r = tl.fma(invc, z, _c(CONST, 27))
    hi = r + w
    p34 = tl.fma(_c(CONST, 6), r, _c(CONST, 5))
    p12 = tl.fma(_c(CONST, 4), r, _c(CONST, 3))
    r2 = r * r
    t = w - hi
    r3 = r * r2
    t = t + r
    p = tl.fma(p34, r2, p12)
    t = tl.fma(_c(CONST, 1), kd, t)
    t = tl.fma(_c(CONST, 2), r2, t)
    t = tl.fma(r3, p, t)
    y_main = t + hi
    y = tl.where(near, y_near, y_main)
    y = tl.where(one, 0.0, y)
    # log(+-0) = -inf (glibc's __math_divzero): -log(u) is -0.0 when u rounds to 1.0 (x >> 11 == 2^53 - 1)
    return tl.where((ix << 1) == 0, float("-inf"), y)


@triton.jit
def _round_away(z):
    """round(z) half away from zero (``frinta`` / ``fcvtas``), as int64; |z| < 2^52."""

    t = z.to(tl.int64)
    f = z - t.to(tl.float64)
    return t + (f >= 0.5).to(tl.int64) - (f <= -0.5).to(tl.int64)


@triton.jit
def _exp(x, CONST, EXPT):
    """glibc 2.39 aarch64 ``__exp`` (every input but NaN payloads), branch-free."""

    ix = x.to(tl.uint64, bitcast=True)
    abstop = ((ix >> 52) & 0x7FF).to(tl.int32)
    tiny = abstop < 0x3C9
    huge = abstop >= 0x409
    special = abstop == 0x408
    xc = tl.where(huge | tiny, 0.0, x)
    z = xc * _c(CONST, 18)
    ki = _round_away(z)
    kd = ki.to(tl.float64)
    d0 = tl.fma(_c(CONST, 19), kd, xc)
    r = tl.fma(_c(CONST, 20), kd, d0)
    idx = 2 * (ki & 127)
    tail = tl.load(EXPT + idx).to(tl.float64, bitcast=True)
    tbits = tl.load(EXPT + idx + 1).to(tl.uint64, bitcast=True)
    p23 = tl.fma(_c(CONST, 22), r, _c(CONST, 21))
    p45 = tl.fma(_c(CONST, 24), r, _c(CONST, 23))
    r2 = r * r
    d1 = r + tail
    sbits = tbits + (ki.to(tl.uint64, bitcast=True) << 45)
    r4 = r2 * r2
    d1 = tl.fma(p23, r2, d1)
    tmp = tl.fma(r4, p45, d1)
    s = sbits.to(tl.float64, bitcast=True)
    y_main = tl.fma(tmp, s, s)
    # specialcase, k > 0 (overflowing scale)
    sp = (sbits - 0x3F10000000000000).to(tl.float64, bitcast=True)
    y_pos = tl.fma(tmp, sp, sp) * _c(CONST, 28)                      # * 2^1009
    # specialcase, k < 0 (subnormal range)
    sn = (sbits + 0x3FE0000000000000).to(tl.float64, bitcast=True)
    st = tmp * sn
    yn = sn + st
    one = _c(CONST, 26)
    hi = yn + one
    a = sn - yn
    b = one - hi
    lo = a + st
    a = b + yn
    lo = a + lo
    ysub = (lo + hi) - one
    ysub = tl.where(ysub == 0.0, 0.0, ysub)
    yn = tl.where(yn < one, ysub, yn)
    y_neg = yn * _c(CONST, 29)                                        # * 2^-1022
    neg_k = (ki & 0x80000000) != 0
    y_sp = tl.where(neg_k, y_neg, y_pos)
    y = tl.where(special, y_sp, y_main)
    # the inputs glibc answers before the reduction
    y = tl.where(tiny, one + x, y)
    isinf_neg = ix == 0xFFF0000000000000
    nanin = abstop == 0x7FF
    sign = (ix >> 63) != 0
    y_huge = tl.where(nanin, one + x, tl.where(sign, 0.0, float("inf")))
    y_huge = tl.where(isinf_neg, 0.0, y_huge)
    return tl.where(huge, y_huge, y)


# -- the keyed uniform ------------------------------------------------------------------------------------------------
@triton.jit
def _mix(x):
    x = x ^ (x >> 30)
    x = x * 0xBF58476D1CE4E5B9
    x = x ^ (x >> 27)
    x = x * 0x94D049BB133111EB
    return x ^ (x >> 31)


@triton.jit
def _uniform(seed, pos, ids, CONST):
    """``exact_sampling.uniform``: (0, 1) doubles from splitmix64 of (seed, position, token id)."""

    x = _mix(seed.to(tl.int64).to(tl.uint64, bitcast=True) + 0x9E3779B97F4A7C15)
    x = _mix(x ^ (pos.to(tl.int64).to(tl.uint64, bitcast=True) * 0xD1B54A32D192ED03))
    x = _mix(x ^ ids.to(tl.int64).to(tl.uint64, bitcast=True))
    return (x >> 11).to(tl.float64) * _c(CONST, 30) + _c(CONST, 31)


@triton.jit
def _pw_sum(S, n, div):
    """numpy's pairwise sum of S[0:n] / div (n <= 128; ``div`` 1.0: the elements as they are)."""

    res = tl.load(S) * 0.0 - 0.0                     # -0.0 (float64)
    if n < 8:
        for i in range(0, n):
            res = res + tl.load(S + i) / div
    else:
        r0 = tl.load(S + 0) / div
        r1 = tl.load(S + 1) / div
        r2 = tl.load(S + 2) / div
        r3 = tl.load(S + 3) / div
        r4 = tl.load(S + 4) / div
        r5 = tl.load(S + 5) / div
        r6 = tl.load(S + 6) / div
        r7 = tl.load(S + 7) / div
        n8 = n - n % 8
        for i in range(8, n8, 8):
            r0 = r0 + tl.load(S + i + 0) / div
            r1 = r1 + tl.load(S + i + 1) / div
            r2 = r2 + tl.load(S + i + 2) / div
            r3 = r3 + tl.load(S + i + 3) / div
            r4 = r4 + tl.load(S + i + 4) / div
            r5 = r5 + tl.load(S + i + 5) / div
            r6 = r6 + tl.load(S + i + 6) / div
            r7 = r7 + tl.load(S + i + 7) / div
        res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        for i in range(n8, n):
            res = res + tl.load(S + i) / div
    return res


@triton.jit
def _below(S, n, div, top):
    """#(cumsum(S[0:n] / div) < top), the cumulative sum in order (numpy's ``cumsum``)."""

    cs = tl.load(S) * 0.0
    cnt = n * 0
    for i in range(0, n):
        cs = cs + tl.load(S + i) / div
        cnt += (cs < top).to(cnt.dtype)
    return cnt


# -- the draw ---------------------------------------------------------------------------------------------------------
@triton.jit
def _choose_kernel(G, GI, P, INT, FLT, TOK, PROB, SCR, CONST, LOGT, EXPT,
                   WORLD: tl.constexpr, BLOCK: tl.constexpr, CH: tl.constexpr, WANT: tl.constexpr):
    """One row: its WORLD x k gathered candidates (rank r's values at G[r * P + off .. + k], ids as int32 bits right
    after) -> TOK[row] (and PROB[row] with WANT). INT[row] = (off, k, seed, position, kept for the draw, mode: bit 0
    sampled / bit 1 probability, kept for the probability, -), FLT[row] = (max(T, 1e-6), top_p, T or 1, top_p or 1)."""

    row = tl.program_id(0)
    ib = INT + row * 8
    off = tl.load(ib + 0)
    k = tl.load(ib + 1)
    seed = tl.load(ib + 2)
    pos = tl.load(ib + 3)
    kk = tl.load(ib + 4)
    mode = tl.load(ib + 5)
    kkp = tl.load(ib + 6)
    W = WORLD * k
    j = tl.arange(0, BLOCK).to(tl.int64)
    ok = j < W
    rk = j // k
    addr = rk * P + off + (j - rk * k)
    v = tl.load(G + addr, mask=ok, other=float("-inf"))
    ids = tl.load(GI + addr + k, mask=ok, other=0)
    # the order (value desc, id asc) as ranks
    rank = tl.zeros([BLOCK], dtype=tl.int32)
    for c0 in tl.static_range(0, BLOCK, CH):
        i = c0 + tl.arange(0, CH).to(tl.int64)
        oki = i < W
        rki = i // k
        ai = rki * P + off + (i - rki * k)
        vi = tl.load(G + ai, mask=oki, other=float("-inf"))
        di = tl.load(GI + ai + k, mask=oki, other=0)
        before = (vi[None, :] > v[:, None]) | ((vi[None, :] == v[:, None]) & (di[None, :] < ids[:, None]))
        rank += tl.sum((before & oki[None, :]).to(tl.int32), axis=1)
    rank = tl.where(ok, rank, BLOCK + 1)
    tok = tl.sum(tl.where(rank == 0, ids, 0))                   # greedy: the first of the order
    chosen = rank * 0                                            # the chosen candidate's rank (greedy: 0)
    base = SCR + row * (2 * BLOCK)
    if (mode & 1) != 0:
        tm = tl.load(FLT + row * 4 + 0)
        tp = tl.load(FLT + row * 4 + 1)
        keep = rank < kk
        sc = v.to(tl.float64) / tm
        u = _uniform(seed, pos, ids, CONST)
        score = sc - _log(-_log(u, CONST, LOGT), CONST, LOGT)
        n_keep = kk
        if (tp > 0.0) & (tp < 1.0):
            m = tl.max(tl.where(keep, sc, float("-inf")))
            e = _exp(sc - m, CONST, EXPT)
            tl.store(base + rank, e, mask=keep)
            tl.debug_barrier()
            s1 = _pw_sum(base, kk, tl.load(CONST + 26))
            n_keep = _below(base, kk, s1, tp) + 1
            tl.debug_barrier()
        score = tl.where(keep & (rank < n_keep), score, float("-inf"))
        best = tl.max(score)
        rmin = tl.min(tl.where(score == best, rank, BLOCK + 1))
        tok = tl.sum(tl.where(rank == rmin, ids, 0))
        chosen = rank * 0 + rmin
    tl.store(TOK + row, tok)
    if WANT:
        prob = tl.load(CONST + 26) * 0.0
        if (mode & 2) != 0:
            pt = tl.load(FLT + row * 4 + 2)
            pp = tl.load(FLT + row * 4 + 3)
            keepp = rank < kkp
            vv = v.to(tl.float64) / pt
            m2 = tl.max(tl.where(keepp, vv, float("-inf")))
            e2 = _exp(vv - m2, CONST, EXPT)
            b2 = base + BLOCK
            tl.store(b2 + rank, e2, mask=keepp)
            tl.debug_barrier()
            s = _pw_sum(b2, kkp, tl.load(CONST + 26))
            rc = tl.max(chosen)
            if (pp > 0.0) & (pp < 1.0):
                keep2 = tl.minimum(_below(b2, kkp, s, pp) + 1, kkp)
                s2 = _pw_sum(b2, keep2, s)
                hit = tl.load(b2 + tl.minimum(rc, keep2 - 1)) / s / s2
                prob = tl.where(rc < keep2, hit, prob)
            else:
                hit = tl.load(b2 + tl.minimum(rc, kkp - 1)) / s
                prob = tl.where(rc < kkp, hit, prob)
        tl.store(PROB + row, prob)


# -- host side --------------------------------------------------------------------------------------------------------
def kept(sampling: Any, width: int) -> int:
    """The candidates the draw keeps (``choose_rows``' k)."""

    return max(1, min(int(sampling.top_k) if sampling.top_k else width, width))


def fits(k: int, world: int, sampling: Any, want: bool = False) -> bool:
    """Whether a row of ``k`` candidates a rank can be drawn by the kernel (else the host draws it)."""

    width = world * k
    if width > MAX_GATHERED:
        return False
    if sampling is not None and sampling.temperature > 0 and kept(sampling, width) > MAX_KEEP:
        return False
    if want:
        tk = sampling.top_k if sampling is not None and sampling.top_k else width
        if min(int(tk), width) > MAX_KEEP:
            return False
    return True


def row_entry(off: int, k: int, world: int, position: int, sampling: Any, want: bool = False) -> tuple[list, list]:
    """(INT row, FLT row) for one row: the host sampler's parameters, as ``_choose_kernel`` reads them."""

    width = world * k
    greedy = sampling is None or sampling.temperature <= 0
    mode = 0 if greedy else 1
    seed = kk = 0
    tm = tp = 1.0
    if not greedy:
        seed = _i64(int(sampling.seed) & 0xFFFFFFFFFFFFFFFF)
        kk = kept(sampling, width)
        tm = max(float(sampling.temperature), 1e-6)
        tp = float(sampling.top_p)
    kkp, pt, pp = 0, 1.0, 1.0
    if want:
        mode |= 2
        pt = float(sampling.temperature) if sampling is not None and sampling.temperature > 0 else 1.0
        pp = float(sampling.top_p) if sampling is not None else 1.0
        tk = sampling.top_k if sampling is not None and sampling.top_k else width
        kkp = min(int(tk), width)
    return [int(off), int(k), seed, int(position), kk, mode, kkp, 0], [tm, tp, pt, pp]


def block_for(width: int) -> int:
    return max(16, triton.next_power_of_2(int(width)))


def launch(got: torch.Tensor, P: int, world: int, ints: torch.Tensor, flts: torch.Tensor, tok: torch.Tensor,
           prob: torch.Tensor | None, scratch: torch.Tensor, width: int) -> None:
    """``_choose_kernel`` over ``ints.shape[0]`` rows (capturable: every argument a device tensor or a constant).
    ``got``: float32 [world * P] (the all-gather's output); ``width``: the largest world x k of the rows; ``scratch``:
    float64 of at least rows x 2 x ``block_for(width)``."""

    const, logt, expt = tables(str(got.device))
    B = block_for(width)
    n = ints.shape[0]
    want = prob is not None
    _choose_kernel[(n,)](got, got.view(torch.int32), int(P), ints, flts, tok, prob if want else tok, scratch,
                         const, logt, expt, WORLD=int(world), BLOCK=B, CH=min(32, B), WANT=want, num_warps=4,
                         enable_fp_fusion=False)


def choose(got: torch.Tensor, P: int, world: int, rows: Sequence[tuple[int, int, int, Any, bool]],
           want: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rows (off, k, position, sampling, want probability) of ``got`` (see ``launch``) -> (tokens int32 [n], the
    probabilities float64 [n] or None), on ``got``'s device, without a host sync."""

    ints, flts = [], []
    width = 1
    for off, k, position, sampling, w_ in rows:
        a, b = row_entry(off, k, world, position, sampling, w_)
        ints.append(a)
        flts.append(b)
        width = max(width, world * k)
    dev = got.device
    pin = dev.type == "cuda"
    it = torch.tensor(ints, dtype=torch.int64, pin_memory=pin).to(dev, non_blocking=True)
    ft = torch.tensor(flts, dtype=torch.float64, pin_memory=pin).to(dev, non_blocking=True)
    n = len(rows)
    tok = torch.empty((n,), dtype=torch.int32, device=dev)
    prob = torch.empty((n,), dtype=torch.float64, device=dev) if want else None
    scratch = torch.empty((n, 2 * block_for(width)), dtype=torch.float64, device=dev)
    launch(got, P, world, it, ft, tok, prob, scratch, width)
    return tok, prob


# -- elementwise entry points (tests, the load check) ------------------------------------------------------------------
@triton.jit
def _libm_kernel(X, Y, n, CONST, LOGT, EXPT, WHICH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(X + i, mask=m, other=1.0)
    if WHICH == 0:
        y = _log(x, CONST, LOGT)
    elif WHICH == 1:
        y = _exp(x, CONST, EXPT)
    else:
        y = _log(-_log(x, CONST, LOGT), CONST, LOGT)
    tl.store(Y + i, y, mask=m)


def libm(x: torch.Tensor, which: str) -> torch.Tensor:
    """float64 ``log`` / ``exp`` / ``gumbel`` (log(-log(x))) of every element through the kernels' port."""

    const, logt, expt = tables(str(x.device))
    x = x.contiguous().to(torch.float64)
    y = torch.empty_like(x)
    n = x.numel()
    _libm_kernel[(triton.cdiv(n, 256),)](x, y, n, const, logt, expt, WHICH={"log": 0, "exp": 1, "gumbel": 2}[which],
                                         BLOCK=256, num_warps=4, enable_fp_fusion=False)
    return y


def self_check(device, rows: int = 4096, seed: int = 450) -> str | None:
    """The kernels against the host's own numpy on this machine (``GLM53_TF_GPU_ROUND``'s load check): libm on
    uniforms, their -log and exp's range, then draws of random rows. -> None, or what differed."""

    rng = np.random.default_rng(seed)
    u = (rng.integers(0, 1 << 53, size=rows * 8, dtype=np.int64).astype(np.float64) * 2.0 ** -53 + 2.0 ** -54)
    e = -np.abs(rng.standard_normal(rows * 8) * rng.choice([0.01, 1.0, 30.0, 800.0], size=rows * 8))
    checks = (("log", u, np.log(u)), ("log", -np.log(u), np.log(-np.log(u))), ("exp", e, np.exp(e)))
    for which, x, want in checks:
        got = libm(torch.from_numpy(x).to(device), which).cpu().numpy()
        bad = np.nonzero(got.view(np.int64) != want.view(np.int64))[0]
        if len(bad):
            i = int(bad[0])
            return f"{which}({x[i]!r}) = {got[i]!r} on the GPU, {want[i]!r} in numpy ({len(bad)} of {len(x)} differ)"
    from tensorfold.engine.exact_sampling import Sampling, choose_rows

    world, k = 2, 28
    vals = (rng.standard_normal((rows, world * k)) * 3).astype(np.float32)
    vals[:, 1::7] = vals[:, ::7][:, :vals[:, 1::7].shape[1]]         # ties
    ids = np.stack([rng.permutation(1000)[:world * k] for _ in range(rows)]).astype(np.int64)
    got = np.zeros((world, rows * 2 * k), dtype=np.float32)
    for r in range(world):
        seg = np.concatenate([vals[:, r * k:(r + 1) * k], ids[:, r * k:(r + 1) * k].astype(np.int32).view(np.float32)],
                             axis=1)
        got[r] = seg.reshape(-1)
    gt = torch.from_numpy(got.reshape(-1)).to(device)
    s = Sampling(seed=int(rng.integers(1 << 62)), temperature=0.7, top_k=20, top_p=0.9)
    pos = [int(p) for p in rng.integers(0, 1 << 20, size=rows)]
    tok, _ = choose(gt, rows * 2 * k, world, [(r * 2 * k, k, pos[r], s, False) for r in range(rows)])
    host = choose_rows(vals.astype(np.float32), ids, pos, s)
    dev = tok.cpu().tolist()
    if dev != host:
        i = next(i for i, (a, b) in enumerate(zip(dev, host)) if a != b)
        return f"row {i}: the GPU drew {dev[i]}, the host {host[i]}"
    return None
