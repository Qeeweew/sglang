"""Scratch layout helpers for mixed Ascend C kernels."""

from __future__ import annotations

import torch


def allocate_workspace(device: torch.device, tag: str, min_bytes: int) -> torch.Tensor:
    """Uncached allocation for callers outside the serving runtime."""
    return torch.empty(min_bytes, device=device, dtype=torch.uint8)


def _align_up(nbytes: int, align: int) -> int:
    return ((nbytes + align - 1) // align) * align


def _odd_16k(nbytes: int) -> int:
    blocks = (nbytes + 16383) // 16384
    if blocks % 2 == 0:
        blocks += 1
    return blocks * 16384
