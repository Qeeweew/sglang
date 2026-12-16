"""Q/K and gate views for Ascend GDN."""

from __future__ import annotations

import torch


def _as_row_major_2d(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    if (
        t.dim() == 2
        and t.shape == (rows, cols)
        and t.stride(1) == 1
        and t.stride(0) >= cols
    ):
        return t
    if (
        t.dim() == 3
        and t.shape[0] == 1
        and t.shape[1] == rows
        and t.shape[2] == cols
        and t.stride(2) == 1
        and t.stride(1) >= cols
    ):
        return t[0]
    return t.reshape(rows, cols).contiguous()
