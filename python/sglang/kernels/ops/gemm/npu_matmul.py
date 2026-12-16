"""Ascend Torch-NPU matmul operations."""

from __future__ import annotations

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def quant_matmul(*args, **kwargs):
    return torch_npu.npu_quant_matmul(*args, **kwargs)


def weight_quant_batchmatmul(*args, **kwargs):
    return torch_npu.npu_weight_quant_batchmatmul(*args, **kwargs)


def dual_level_quant_matmul(*args, **kwargs):
    raise NotImplementedError("dual_level_quant_matmul requires Ascend 950")


def transpose_quant_batchmatmul(*args, **kwargs):
    raise NotImplementedError("transpose_quant_batchmatmul requires Ascend 950")
