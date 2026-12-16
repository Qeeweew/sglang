"""Packed FP4 stores and compressed key lookup."""

from __future__ import annotations

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def qsa_gather_compressed_keys(
    compressed: torch.Tensor,
    token_slot_table: torch.Tensor,
    cu_blocks: torch.Tensor,
    total_blocks: int,
    compress_ratio: int,
) -> torch.Tensor:
    """Bare Ascend C AIV run-coalesced compressed-key gather (replaces RepeatInterleave)."""
    comp_c = compressed.contiguous()
    out = comp_c.new_empty((int(total_blocks), *comp_c.shape[1:]))
    if total_blocks <= 0 or token_slot_table.shape[0] <= 0:
        return out
    tbl = _as_i32_contig(token_slot_table)
    cu = _as_i32_contig(cu_blocks)
    _native_lib().qwen4_qsa_gather_compressed_keys(
        comp_c, tbl, cu, out, int(compress_ratio)
    )
    return out


def qsa_fp4_store(keys, values, slots, k_cache, v_cache, offsets):
    """Store projected K/V at the supplied physical slots."""
    _native_lib().qwen4_qsa_fp4_store(keys, values, slots, k_cache, v_cache, offsets)
