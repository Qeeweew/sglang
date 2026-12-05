"""Ascend 910B bare Ascend C 1C2V QSA Indexer & Sparse Attention operators."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

# Per-(device_idx, key) reusable L2-hot workspaces (~2-5 MiB), Graph-safe.
_WORKSPACES: Dict[Tuple[int, str], torch.Tensor] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


def _align_up(nbytes: int, align: int) -> int:
    return ((nbytes + align - 1) // align) * align


def _odd_16k(nbytes: int) -> int:
    blocks = (nbytes + 16383) // 16384
    if blocks % 2 == 0:
        blocks += 1
    return blocks * 16384


def _get_workspace(device: torch.device, tag: str, min_bytes: int) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.npu.current_device()
    key = (int(dev_idx), tag)
    buf = _WORKSPACES.get(key)
    if buf is None or buf.numel() < min_bytes:
        # Allocate generous 4 MiB minimum so Graph capture never reallocates
        alloc_bytes = max(min_bytes, 4 * 1024 * 1024)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = buf
    return buf


def qsa_expand_blocks(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    """Bare Ascend C AIV block expansion + causal tail (Graph-safe)."""
    blk = block_indices.to(torch.int32).contiguous()
    qpos = query_positions.to(torch.int32).contiguous()
    seqlens = sequence_lengths.to(torch.int32).contiguous()
    rows = blk.shape[0]
    final_topk = int(token_topk) + int(compress_ratio) - 1
    out = torch.empty((rows, final_topk), dtype=torch.int32, device=blk.device)
    if rows > 0:
        _native_lib().qwen4_qsa_expand_blocks(
            blk, qpos, seqlens, out, int(compress_ratio), int(token_topk)
        )
    return out


def qsa_mqa_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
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
    ws = _get_workspace(q_c.device, "qsa_mqa", ws_bytes)
    _native_lib().qwen4_qsa_mqa_packed(q_c, k_c, rs, re, out, ws)
    return out


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Bare Ascend C 1C2V paged weight-free MQA indexer (decode/verify, Graph-safe)."""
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
    m_rows = ((h_q + 15) // 16) * 16
    ws_bytes = 64 * _odd_16k(2 * m_rows * 128 * 4)
    ws = _get_workspace(q_c.device, "qsa_mqa", ws_bytes)
    _native_lib().qwen4_qsa_mqa_paged(q_c, k_flat, pt, ctx, out, ws, page_size)
    return out


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Bare Ascend C 1C2V Flash-Sparse online-softmax GQA with Split-S (Graph-safe)."""
    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()
    slots = token_slots.to(torch.int32).contiguous()
    m, h_q, d = q_c.shape
    h_kv = k_c.shape[1]
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(d))
    out = torch.empty_like(q_c)
    if m == 0:
        return out
    g = h_q // h_kv
    m_rows = ((g + 15) // 16) * 16
    tile_s = 128 if d <= 256 else 64
    ws_probs_off = _align_up(m_rows * tile_s * 4, 512)
    ws_pv_off = _align_up(ws_probs_off + m_rows * tile_s * 2, 512)
    ws_per_core = _odd_16k(ws_pv_off + m_rows * d * 4)
    # Upper bound covering up to 64 AIC cores plus Split-S partial (O_part, m/l_part) buffers.
    # Split-S only activates when M * H_kv < cube_cores, so total_splits <= cube_cores <= 64.
    split_bytes = 64 * (g * d * 4 + 32 * 4) + 1024
    ws = _get_workspace(q_c.device, "qsa_sparse_attn", 64 * ws_per_core + split_bytes)
    _native_lib().qwen4_qsa_sparse_attn(q_c, k_c, v_c, slots, out, ws, scale)
    return out


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def qsa_fp4_fake_quant_kv(x: torch.Tensor) -> torch.Tensor:
    """Bare Ascend C AIV E4M3FN-block16 + E2M1 FP4 fake quant for compressed KV (Graph-safe)."""
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 16 != 0:
        raise ValueError(
            f"qsa_fp4_fake_quant_kv requires last dim divisible by 16, got shape {tuple(x.shape)}"
        )
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.numel() == 0:
        return out
    d = int(x_c.shape[-1])
    _native_lib().qwen4_qsa_fp4_fake_quant_kv(x_c.view(-1, d), out.view(-1, d))
    return out


def qsa_logical_to_physical(
    logical_indices: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    row_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bare Ascend C AIV logical-to-physical KV slot lookup (Graph-safe)."""
    li = _as_i32_contig(logical_indices)
    sids = _as_i32_contig(sequence_ids)
    slens = _as_i32_contig(sequence_lengths)
    rmap = _as_i32_contig(row_map) if row_map is not None else None
    tbl = _as_i32_contig(table)
    out = torch.empty_like(li)
    if li.numel() == 0:
        return out
    _native_lib().qwen4_qsa_logical_to_physical(li, sids, slens, rmap, tbl, out)
    return out


def qsa_graph_metadata(
    *,
    mode: int,
    bs: int,
    num_rows: int,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    extend_lens: Optional[torch.Tensor],
    extend_len: int,
    num_padding: int,
    metadata,
    req_to_token: torch.Tensor,
    pool,
    seq_offset: int = 0,
) -> None:
    """Bare Ascend C AIV sync-free QSA graph replay metadata builder (decode/verify/draft_extend)."""
    if bs <= 0 or num_rows <= 0:
        return
    indexer = metadata.indexer_metadata
    sl = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
    rp = (
        req_pool_indices
        if req_pool_indices.is_contiguous()
        else req_pool_indices.contiguous()
    )
    el = (
        None
        if extend_lens is None
        else (extend_lens if extend_lens.is_contiguous() else extend_lens.contiguous())
    )
    rtt = req_to_token if req_to_token.is_contiguous() else req_to_token.contiguous()
    _native_lib().qwen4_qsa_graph_metadata(
        sl,
        rp,
        el,
        rtt,
        metadata.sequence_lengths,
        metadata.row_req_pool_indices,
        indexer.graph_prefix_lengths,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        int(bs),
        int(num_rows),
        int(num_padding),
        int(extend_len),
        int(seq_offset),
        int(mode),
        int(indexer.compress_ratio),
        int(pool.qsa_ring_size),
        int(pool.qsa_compressed_page_size * indexer.compress_ratio),
    )
