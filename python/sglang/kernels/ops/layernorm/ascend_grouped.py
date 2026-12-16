"""Ascend grouped Gemma RMSNorm."""

from __future__ import annotations

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Bare Ascend C GroupedGemmaRMSNorm for arbitrary (M, H, group_size)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    w_1d = weight.reshape(-1).contiguous()
    out = torch.empty_like(x_2d)
    if x_2d.shape[0] > 0:
        _native_lib().qwen4_grouped_gemma_rmsnorm(
            x_2d, w_1d, out, int(group_size), float(eps)
        )
    return out.reshape(orig_shape)
