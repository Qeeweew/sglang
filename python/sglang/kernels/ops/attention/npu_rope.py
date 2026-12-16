"""Ascend Torch-NPU rope operations."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def rotary_mul(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_mode: str = "half",
) -> torch.Tensor:
    return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode=rotary_mode)


def mrope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    mrope_section: Optional[Sequence[int]] = None,
    rotary_mode: str = "half",
    cache_mode: str = "default",
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_mrope(
        positions,
        query,
        key,
        cos_sin_cache,
        head_size,
        mrope_section=list(mrope_section) if mrope_section is not None else None,
        rotary_mode=rotary_mode,
        cache_mode=cache_mode,
    )


def interleave_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    return torch_npu.npu_interleave_rope(x, cos, sin)
