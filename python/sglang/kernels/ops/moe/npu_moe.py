"""Ascend Torch-NPU moe operations."""

from __future__ import annotations

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def moe_gating_top_k(*args, **kwargs):
    return torch_npu.npu_moe_gating_top_k(*args, **kwargs)
