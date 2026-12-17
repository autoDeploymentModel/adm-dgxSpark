"""The Spark engine's communicator: ``tensorfold.cuda.comm``'s NCCL with this engine's protocol knob."""

from __future__ import annotations

from tensorfold.cuda.comm import NCCL as _NCCL, check, fast_gather, swap  # noqa: F401  (the engine's comm_mod names)


class NCCL(_NCCL):
    """Two ranks on two machines; GLM53_TF_COMM sets NCCL's protocol before NCCL reads its environment (0040)."""

    def __init__(self, rank: int, world: int, master: str, port: int) -> None:
        from .overlap import nccl_env

        nccl_env()
        super().__init__(rank, world, master, port, timeout_s=900, key="tf_glm_nccl_uid")
