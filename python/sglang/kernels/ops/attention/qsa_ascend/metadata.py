"""Sequence metadata and indexer projections for Ascend QSA."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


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


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def qsa_logical_to_physical(
    logical_indices: torch.Tensor,
    sequence_ids: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    row_map: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Bare Ascend C AIV UB-cached logical-to-physical KV slot lookup (Graph-safe)."""
    li = _as_i32_contig(logical_indices)
    sids = _as_i32_contig(sequence_ids)
    slens = _as_i32_contig(sequence_lengths)
    rmap = _as_i32_contig(row_map) if row_map is not None else None
    tbl = _as_i32_contig(table)
    out = torch.empty_like(li)
    if li.numel() == 0:
        return out
    _native_lib().qwen4_qsa_logical_to_physical(
        li, sids, slens, rmap, tbl, out, int(page_size)
    )
    return out


def qsa_expand_blocks_to_physical(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    table: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    sequence_ids: Optional[torch.Tensor] = None,
    row_map: Optional[torch.Tensor] = None,
    page_size: int = 1,
) -> torch.Tensor:
    """Bare Ascend C AIV fused block expansion + causal tail + physical slot lookup (Graph-safe)."""
    blk = _as_i32_contig(block_indices)
    qpos = _as_i32_contig(query_positions)
    sids = _as_i32_contig(sequence_ids) if sequence_ids is not None else None
    slens = _as_i32_contig(sequence_lengths)
    rmap = _as_i32_contig(row_map) if row_map is not None else None
    tbl = _as_i32_contig(table)
    rows = blk.shape[0]
    final_topk = int(token_topk) + int(compress_ratio) - 1
    out = torch.empty((rows, final_topk), dtype=torch.int32, device=blk.device)
    if rows > 0:
        _native_lib().qwen4_qsa_expand_blocks_to_physical(
            blk,
            qpos,
            sids,
            slens,
            rmap,
            tbl,
            out,
            int(compress_ratio),
            int(token_topk),
            int(page_size),
        )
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
    active_pages_only: bool = False,
    skip_page_table: bool = False,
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
        bool(active_pages_only),
        bool(skip_page_table),
    )


def qsa_index_q_norm_rope_store(
    qk: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    cache_loc: torch.Tensor,
    key_state_buffer: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    num_q_heads: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
    q_heads_padded: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Bare Ascend C AIV fused QSA index-Q GemmaRMSNorm + MRoPE + raw-K/pos store (Graph-safe)."""
    num_tokens = qk.shape[0]
    head_dim = int(weight.shape[0])
    hq_pad = int(num_q_heads) if q_heads_padded is None else int(q_heads_padded)
    target_dtype = qk.dtype if out_dtype is None else out_dtype
    if target_dtype != torch.bfloat16:
        raise ValueError(
            f"NPU qsa_index_q_norm_rope_store expects bfloat16, got {target_dtype}"
        )
    q_out = torch.empty(
        (num_tokens, hq_pad, head_dim), dtype=torch.bfloat16, device=qk.device
    )
    if num_tokens == 0:
        return q_out
    qk_c = qk if qk.is_contiguous() else qk.contiguous()
    pos = positions.unsqueeze(0) if positions.ndim == 1 else positions
    if pos.dtype != torch.int64:
        pos = pos.to(torch.int64)
    if pos.stride(-1) != 1:
        pos = pos.contiguous()
    cs_c = (
        cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
    )
    am_c = _as_i32_contig(axis_map)
    w_c = (
        weight
        if (weight.dtype == torch.bfloat16 and weight.is_contiguous())
        else weight.to(torch.bfloat16).contiguous()
    )
    loc_c = (
        cache_loc
        if (cache_loc.dtype == torch.int64 and cache_loc.is_contiguous())
        else cache_loc.to(torch.int64).contiguous()
    )
    ks_2d = key_state_buffer.view(key_state_buffer.shape[0], -1)
    if not ks_2d.is_contiguous():
        raise ValueError("key_state_buffer must be contiguous for in-place store")
    if not rope_position_buffer.is_contiguous():
        raise ValueError("rope_position_buffer must be contiguous for in-place store")
    _native_lib().qwen4_qsa_index_q_norm_rope_store(
        qk_c,
        pos,
        cs_c,
        am_c,
        w_c,
        loc_c,
        q_out,
        ks_2d,
        rope_position_buffer,
        int(num_q_heads),
        int(rotary_dim),
        float(eps),
        bool(is_neox_style),
    )
    return q_out


def qsa_index_k_compress_store(
    key_state_buffer: torch.Tensor,
    group_locs: torch.Tensor,
    rope_position_buffer: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    axis_map: torch.Tensor,
    weight: torch.Tensor,
    write_locs: torch.Tensor,
    compressed_k_buffer: torch.Tensor,
    compress_ratio: int,
    rotary_dim: int,
    eps: float,
    is_neox_style: bool,
) -> None:
    """Bare Ascend C AIV fused QSA index-K mean pool + GemmaRMSNorm + MRoPE + store (Graph-safe)."""
    if group_locs.shape[0] == 0:
        return
    ks_c = key_state_buffer.reshape(key_state_buffer.shape[0], -1)
    if ks_c.dtype != torch.bfloat16 or not ks_c.is_contiguous():
        ks_c = ks_c.to(torch.bfloat16).contiguous()
    gl_c = _as_i32_contig(group_locs)
    rp_c = (
        rope_position_buffer
        if (
            rope_position_buffer.dtype == torch.int64
            and rope_position_buffer.is_contiguous()
        )
        else rope_position_buffer.to(torch.int64).contiguous()
    )
    cs_c = (
        cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
    )
    am_c = _as_i32_contig(axis_map)
    w_c = (
        weight
        if (weight.dtype == torch.bfloat16 and weight.is_contiguous())
        else weight.to(torch.bfloat16).contiguous()
    )
    wl_c = _as_i32_contig(write_locs)
    ck_2d = compressed_k_buffer.view(compressed_k_buffer.shape[0], -1)
    if not ck_2d.is_contiguous():
        raise ValueError("compressed_k_buffer must be contiguous for in-place store")
    _native_lib().qwen4_qsa_index_k_compress_store(
        ks_c,
        gl_c,
        rp_c,
        cs_c,
        am_c,
        w_c,
        wl_c,
        ck_2d,
        int(compress_ratio),
        int(rotary_dim),
        float(eps),
        bool(is_neox_style),
    )
