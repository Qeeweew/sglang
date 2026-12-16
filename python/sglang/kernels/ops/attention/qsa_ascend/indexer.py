"""Ascend QSA logits and packed or paged TopK."""

from __future__ import annotations

from threading import local
from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib
from sglang.kernels.jit.ascend.runtime.scratch import (
    _odd_16k,
    allocate_workspace,
)

from .metadata import _as_i32_contig, qsa_expand_blocks_to_physical

_selected = local()


def _relative_indices(
    values: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Convert packed TopK output to relative indices with rank/finite masking."""
    from sglang.kernels.arch.ascend import dsv41_enabled as enabled

    rows, k = values.shape
    if not (
        enabled()
        and 64 <= k <= 4096
        and k % 64 == 0
        and values.dtype == torch.float32
        and indices.dtype == torch.int64
        and lengths.dtype == starts.dtype == torch.int32
        and lengths.shape == starts.shape == (rows,)
        and values.device == indices.device == lengths.device == starts.device
        and all(t.is_contiguous() for t in (values, indices, lengths, starts))
    ):
        return None

    import torch_npu

    if any(
        torch_npu.get_npu_format(t) not in (0, 2)
        for t in (values, indices, lengths, starts)
    ):
        return None
    warmed = getattr(_selected, "device", None) == values.device
    if warmed:
        op = _selected.op
    elif torch.npu.is_current_stream_capturing():
        return None
    else:
        op = getattr(_native_lib(), "qwen4_qsa_relative_indices", None)
        if op is None:
            return None
    out = torch.empty_like(values, dtype=torch.int32)
    op(values, indices, lengths, starts, out)
    if not warmed:
        _selected.op = op
        _selected.device = values.device
    return out


def qsa_mqa_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    workspace=allocate_workspace,
) -> torch.Tensor:
    """Bare Ascend C 1C2V packed weight-free MQA indexer (prefill)."""
    q_c = q.contiguous()
    k_c = (k.squeeze(1) if k.ndim == 3 else k).contiguous()
    rs = row_starts.to(torch.int32).contiguous()
    re = row_ends.to(torch.int32).contiguous()
    m, h_q, d = q_c.shape
    n = k_c.shape[0]
    out = torch.empty((m, n), dtype=torch.float32, device=q_c.device)
    if m == 0 or n == 0:
        return out
    q_tile = 16 if h_q <= 4 else (8 if h_q <= 8 else 4)
    m_rows = ((q_tile * h_q + 15) // 16) * 16
    ws_bytes = 64 * _odd_16k(2 * m_rows * 128 * 4)
    ws = workspace(q_c.device, "qsa_mqa", ws_bytes)
    _native_lib().qwen4_qsa_mqa_packed(q_c, k_c, rs, re, out, ws)
    return out


def qsa_mqa_packed_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
    *,
    workspace=allocate_workspace,
) -> Optional[torch.Tensor]:
    """Return sorted row-relative IDs, or None to use the existing packed path."""
    return _packed_topk(q, k, row_starts, row_ends, topk, None, workspace=workspace)


def qsa_mqa_packed_topk_physical(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    *,
    page_size: int,
    row_map: Optional[torch.Tensor] = None,
    workspace=allocate_workspace,
) -> Optional[torch.Tensor]:
    """Compatibility API for callers requesting general, per-token physical slots."""
    if not (4 <= page_size <= 4096 and page_size & (page_size - 1) == 0):
        return None
    ids = qsa_mqa_packed_topk(q, k, row_starts, row_ends, 512, workspace=workspace)
    if ids is None:
        return None
    return qsa_expand_blocks_to_physical(
        ids,
        query_positions,
        sequence_lengths,
        table,
        4,
        2048,
        sequence_ids=sequence_ids,
        row_map=row_map,
        page_size=page_size,
    )


# 512 block bases, an optional tail base and a token count, padded to 32 bytes.
PHYSICAL_BLOCK_STRIDE = 520


def qsa_mqa_packed_topk_physical_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    *,
    page_size: int,
    row_map: Optional[torch.Tensor] = None,
    workspace=allocate_workspace,
) -> Optional[torch.Tensor]:
    """Ordered four-token block bases, optional tail base, -1 pad, live length."""
    if not (
        q.device.type == "npu"
        and q.ndim == 3
        and q.shape[0] > 0
        and k.ndim in (2, 3)
        and table.ndim == 2
        and table.is_contiguous()
        and table.dtype == torch.int32
        and 4 <= page_size <= 4096
        and page_size & (page_size - 1) == 0
        and 0 < table.shape[1] <= page_size * 4096
        and 0 < k.shape[0] <= 4_000_000
        and query_positions.shape == sequence_ids.shape == (q.shape[0],)
        and sequence_lengths.ndim == 1
        and (row_map is None or row_map.shape == sequence_lengths.shape)
        and all(
            t is None
            or (t.device == q.device and t.dtype in (torch.int32, torch.int64))
            for t in (query_positions, sequence_ids, sequence_lengths, row_map, table)
        )
    ):
        return None
    return _packed_topk(
        q,
        k,
        row_starts,
        row_ends,
        512,
        (
            _as_i32_contig(query_positions),
            _as_i32_contig(sequence_ids),
            _as_i32_contig(sequence_lengths),
            None if row_map is None else _as_i32_contig(row_map),
            table,
            page_size,
        ),
        workspace=workspace,
    )


def _packed_topk(
    q, k, row_starts, row_ends, topk, physical, *, workspace=allocate_workspace
):
    k = k.squeeze(1) if k.ndim == 3 else k
    if not (
        topk == 512
        and q.device.type == "npu"
        and q.shape[1:] == (4, 128)
        and k.shape[1:] == (128,)
        and q.dtype == k.dtype == torch.bfloat16
        and row_starts.shape == row_ends.shape == (q.shape[0],)
        and q.device == k.device == row_starts.device == row_ends.device
    ):
        return None
    if physical is None and (not q.shape[0] or not k.shape[0]):
        return q.new_full((q.shape[0], topk), -1, dtype=torch.int32)

    # Keep independent scratch on each stream. JIT entries are thread-local.
    stream = torch.npu.current_stream(q.device).npu_stream
    key = (q.device, stream, physical is not None)
    warmed = getattr(_selected, "packed", {}).get(key)
    if warmed is None:
        if torch.npu.is_current_stream_capturing():
            return None
        name = "qwen4_qsa_mqa_packed_topk"
        if physical is not None:
            name += "_physical_blocks"
        op = getattr(_native_lib(), name, None)
        if op is None:
            return None
        cores = torch.npu.get_device_properties(q.device).cube_core_num
        # Three FP32 score tiles per Cube core, with the same padding as the kernel.
        ws = workspace(
            q.device, f"qsa_packed_topk_{stream}", cores * _odd_16k(3 * 64 * 256 * 4)
        )
    else:
        op, ws = warmed
    width = PHYSICAL_BLOCK_STRIDE if physical is not None else topk
    out = q.new_empty((q.shape[0], width), dtype=torch.int32)
    op(
        q.contiguous(),
        k.contiguous(),
        _as_i32_contig(row_starts),
        _as_i32_contig(row_ends),
        out,
        ws,
        *(physical or ()),
    )
    if warmed is None:
        if not hasattr(_selected, "packed"):
            _selected.packed = {}
        _selected.packed[key] = (op, ws)
    return out


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    rows_per_request: int = 1,
    *,
    workspace=allocate_workspace,
) -> torch.Tensor:
    """Bare Ascend C 1C2V grouped paged weight-free MQA indexer (decode/verify, Graph-safe)."""
    q_c = q.contiguous()
    m, h_q, d = q_c.shape
    if k_cache.ndim == 4:
        page_size = int(k_cache.shape[1])
        k_flat = k_cache.reshape(-1, d).contiguous()
    else:
        page_size = 1
        k_flat = k_cache.reshape(-1, d).contiguous()
    pt = page_table.to(torch.int32).contiguous()
    ctx = context_lens.to(torch.int32).contiguous()
    out = torch.empty((m, int(max_model_len)), dtype=torch.float32, device=q_c.device)
    if m == 0 or max_model_len == 0:
        return out
    max_group_q = 4 if h_q <= 4 else (2 if h_q <= 8 else 1)
    m_rows = ((max_group_q * h_q + 15) // 16) * 16
    k_tile = (512 if d <= 128 else 256) if page_size >= 4 else 128
    ws_bytes = 64 * _odd_16k(2 * m_rows * k_tile * 4)
    ws = workspace(q_c.device, "qsa_mqa", ws_bytes)
    _native_lib().qwen4_qsa_mqa_paged(
        q_c, k_flat, pt, ctx, out, ws, page_size, int(rows_per_request)
    )
    return out


def qsa_mqa_paged_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    topk: int = 512,
    rows_per_request: int = 1,
    *,
    workspace=allocate_workspace,
) -> torch.Tensor:
    """Bare Ascend C 1C2V fused paged MQA indexer + online hardware Top-K (Graph-safe, 1M-ready)."""
    q_c = q.contiguous()
    m, h_q, d = q_c.shape
    topk_i = int(topk)
    out = torch.empty((m, topk_i), dtype=torch.int32, device=q_c.device)
    if m == 0:
        return out
    if max_model_len <= 0:
        out.fill_(-1)
        return out
    if k_cache.ndim == 4:
        page_size = int(k_cache.shape[1])
        k_flat = k_cache.reshape(-1, d).contiguous()
    else:
        page_size = 1
        k_flat = k_cache.reshape(-1, d).contiguous()
    pt = page_table.to(torch.int32).contiguous()
    ctx = context_lens.to(torch.int32).contiguous()
    rpr = int(rows_per_request)
    max_group_q = 4 if h_q <= 4 else (2 if h_q <= 8 else 1)
    m_rows = ((max_group_q * h_q + 15) // 16) * 16
    k_tile = (512 if d <= 128 else 256) if page_size >= 4 else 128
    score_bytes = 64 * _odd_16k(2 * m_rows * k_tile * 4)
    eff_rpr = rpr if (rpr >= 1 and (m % rpr) == 0) else 1
    num_groups = (m // eff_rpr) * ((eff_rpr + max_group_q - 1) // max_group_q)
    max_splits = (64 + num_groups - 1) // num_groups if 0 < num_groups < 64 else 1
    rank_bytes = m * max_splits * topk_i * 8 if max_splits > 1 else 0
    ws = workspace(q_c.device, "qsa_mqa_topk", score_bytes + rank_bytes)
    _native_lib().qwen4_qsa_mqa_paged_topk(
        q_c, k_flat, pt, ctx, out, ws, int(max_model_len), page_size, rpr
    )
    return out
