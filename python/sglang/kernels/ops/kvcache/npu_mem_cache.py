"""Ascend Torch-NPU mem_cache operations."""

from __future__ import annotations

from typing import Optional

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def scatter_nd_update_(
    dst: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
    impl: Optional[str] = None,
) -> torch.Tensor:
    del impl
    return torch.ops.npu.npu_scatter_nd_update_(dst, indices, updates)


def reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: Optional[torch.Tensor] = None,
    *,
    slot_indices: Optional[torch.Tensor] = None,
) -> None:
    slots = slot_indices if slot_indices is not None else slot_mapping
    if slots is None:
        raise ValueError("reshape_and_cache requires slot_mapping or slot_indices")
    torch_npu._npu_reshape_and_cache(key, value, key_cache, value_cache, slots)


def cache_loc_update(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    start_offset: torch.Tensor,
    end_offset: torch.Tensor,
    out_cache_loc: torch.Tensor,
) -> torch.Tensor:
    """Graph-safe gather of per-request cache slots into flat out_cache_loc."""
    bs = req_pool_indices.shape[0]
    total = out_cache_loc.shape[0]
    if bs == 0 or total == 0:
        return out_cache_loc
    device = out_cache_loc.device
    pool_len = req_to_token.shape[1]
    lengths = (end_offset - start_offset).to(torch.int64)
    cu_end = torch.cumsum(lengths, dim=0)
    cu_start = cu_end - lengths
    out_pos = torch.arange(total, device=device, dtype=torch.int64)
    req_idx = torch.searchsorted(cu_end, out_pos, right=True).clamp(max=bs - 1)
    local_off = out_pos - cu_start.index_select(0, req_idx)
    req_row = req_pool_indices.to(torch.int64).index_select(0, req_idx)
    col = (start_offset.to(torch.int64).index_select(0, req_idx) + local_off).clamp(
        0, pool_len - 1
    )
    flat_idx = req_row * pool_len + col
    gathered = req_to_token.reshape(-1).index_select(0, flat_idx)
    valid = out_pos < cu_end[-1]
    gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
    out_cache_loc.copy_(gathered.to(out_cache_loc.dtype))
    return out_cache_loc
