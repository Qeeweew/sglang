"""Ascend Torch-NPU sampler operations."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


top_k_top_p = None


def row_argmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=-1)


def div_argmax(
    x: torch.Tensor,
    divisor: torch.Tensor,
    *,
    divisor_min: Optional[float] = None,
    ignore_nan: bool = False,
) -> torch.Tensor:
    d = divisor.clamp_min(divisor_min) if divisor_min is not None else divisor
    q = x / d
    if ignore_nan:
        q = torch.where(torch.isnan(q), torch.full_like(q, float("-inf")), q)
    return torch.argmax(q, dim=-1)


def apply_token_bitmask(logits: torch.Tensor, vocab_mask: torch.Tensor) -> None:
    """Apply packed int32 token bitmask in-place on NPU logits."""
    bitmask = vocab_mask.to(device=logits.device, dtype=torch.int32)
    if bitmask.ndim == 1:
        bitmask = bitmask.unsqueeze(0)
    vocab_size = logits.shape[-1]
    bits = torch.arange(32, device=logits.device, dtype=torch.int32)
    # Unpack [B, ceil(V/32)] -> [B, ceil(V/32)*32] boolean mask
    unpacked = ((bitmask.unsqueeze(-1) >> bits) & 1).ne(0).reshape(bitmask.shape[0], -1)
    valid = unpacked[:, :vocab_size]
    if logits.ndim == 1:
        logits.masked_fill_(~valid[0], float("-inf"))
    else:
        logits.masked_fill_(~valid, float("-inf"))
