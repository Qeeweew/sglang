"""Unified calibration-free QuaRot H32 + signed INT4 G32 W4A8 quantization for Ascend 910B."""

from .config import QUAROT_G32_FORMAT, QuaRotG32Config
from .moe import NPUQuaRotG32MoEMethod
from .ops import QuaRotG32MoEOp, pack_g32_experts, pack_g32_experts_into

__all__ = [
    "QUAROT_G32_FORMAT",
    "QuaRotG32Config",
    "NPUQuaRotG32MoEMethod",
    "QuaRotG32MoEOp",
    "pack_g32_experts",
    "pack_g32_experts_into",
]
