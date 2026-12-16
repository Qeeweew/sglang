"""Ascend Torch-NPU data_move operations."""

from __future__ import annotations

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


prefetch = None


def format_cast(
    tensor: torch.Tensor,
    acl_format: int,
    *,
    customize_dtype=None,
    input_dtype=None,
) -> torch.Tensor:
    if customize_dtype is not None or input_dtype is not None:
        return torch_npu.npu_format_cast(
            tensor,
            int(acl_format),
            customize_dtype=customize_dtype,
            input_dtype=input_dtype,
        )
    return torch_npu.npu_format_cast(tensor, int(acl_format))
