"""Ascend Torch-NPU quant operations."""

from __future__ import annotations

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def dynamic_quant(x: torch.Tensor, *args, **kwargs):
    return torch_npu.npu_dynamic_quant(x, *args, **kwargs)


def dynamic_mx_quant(x: torch.Tensor, *args, **kwargs):
    return torch_npu.npu_dynamic_mx_quant(x, *args, **kwargs)


def dynamic_block_quant(x: torch.Tensor, *args, **kwargs):
    raise NotImplementedError(
        "dynamic_block_quant is not supported on 910B without sgl_kernel_npu"
    )


def dynamic_dual_level_mx_quant(x: torch.Tensor, *args, **kwargs):
    raise NotImplementedError("dynamic_dual_level_mx_quant requires Ascend 950")
