"""PLE table lookup from registered host memory or BF16 device tables."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def gather_ple_bf16(
    table: torch.Tensor,
    ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    vocab_start: int = 0,
    vocab_end: Optional[int] = None,
) -> torch.Tensor:
    """Gather rows from a registered CPU HostBuffer or NPU BF16 table."""
    if ids.dtype not in (torch.int64, torch.int32):
        ids = ids.to(torch.int64)
    ids_c = ids.contiguous()
    dim = table.shape[1]
    if vocab_end is None:
        vocab_end = vocab_start + table.shape[0]
    if out is None:
        out = torch.empty(
            (*ids_c.shape, dim), dtype=torch.bfloat16, device=ids_c.device
        )
    if ids_c.numel() == 0:
        return out
    _native_lib().qwen4_ple_gather_bf16(
        table, ids_c, out, int(vocab_start), int(vocab_end)
    )
    return out


ple_gather_bf16 = gather_ple_bf16
