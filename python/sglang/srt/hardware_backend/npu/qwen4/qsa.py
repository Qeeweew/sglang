"""Ascend 910B bare Ascend C 1C2V QSA Indexer & Sparse Attention operators."""

from __future__ import annotations

import math
from threading import local
from typing import Dict, Optional, Tuple

import torch

# Per-(device_idx, key) reusable L2-hot workspaces (~2-5 MiB), Graph-safe.
_WORKSPACES: Dict[Tuple[int, str], torch.Tensor] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


_selected = local()


def _relative_indices(
    values: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    starts: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Convert packed TopK output to relative indices with rank/finite masking."""
    from sglang.srt.hardware_backend.npu.dsv41.policy import enabled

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

    if any(torch_npu.get_npu_format(t) not in (0, 2) for t in (values, indices, lengths, starts)):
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


def qsa_mqa_packed_topk(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> Optional[torch.Tensor]:
    """Return sorted row-relative IDs, or None to use the existing packed path."""
    return _packed_topk(q, k, row_starts, row_ends, topk, None)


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
) -> Optional[torch.Tensor]:
    """Compatibility API for callers requesting general, per-token physical slots."""
    if not (4 <= page_size <= 4096 and page_size & (page_size - 1) == 0):
        return None
    ids = qsa_mqa_packed_topk(q, k, row_starts, row_ends, 512)
    if ids is None:
        return None
    return qsa_expand_blocks_to_physical(
        ids, query_positions, sequence_lengths, table, 4, 2048,
        sequence_ids=sequence_ids, row_map=row_map, page_size=page_size,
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
            t is None or (t.device == q.device and t.dtype in (torch.int32, torch.int64))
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
    )


def _packed_topk(q, k, row_starts, row_ends, topk, physical):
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
        ws = _get_workspace(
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
    ws = _get_workspace(q_c.device, "qsa_mqa", ws_bytes)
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
    ws = _get_workspace(q_c.device, "qsa_mqa_topk", score_bytes + rank_bytes)
    _native_lib().qwen4_qsa_mqa_paged_topk(
        q_c, k_flat, pt, ctx, out, ws, int(max_model_len), page_size, rpr
    )
    return out


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Arbitrary physical token slots, including duplicates and masked holes."""
    return _sparse_attention(q, k_cache, v_cache, token_slots, softmax_scale, output_gate, False)


def qsa_sparse_attention_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    blocks: torch.Tensor,
    softmax_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gather K/V using one physical base per four-token block on the AIV."""
    if blocks.shape != (q.shape[0], PHYSICAL_BLOCK_STRIDE) or blocks.dtype != torch.int32:
        raise ValueError("Expected int32 packed QSA block rows with an aligned length trailer")
    return _sparse_attention(q, k_cache, v_cache, blocks, softmax_scale, output_gate, True)


def _sparse_attention(q, k_cache, v_cache, token_slots, softmax_scale, output_gate, block_rows):
    """Bare Ascend C 1C2V Flash-Sparse online-softmax GQA with Split-S & fused gate (Graph-safe)."""
    packed = k_cache.ndim == 2 and k_cache.dtype == torch.uint8
    if packed and (q.dtype != torch.bfloat16 or q.ndim != 3):
        raise ValueError("QSA FP4 expects BF16 queries [rows, heads, dim]")
    q_c = q.to(torch.float16).contiguous() if packed else q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()
    slots = token_slots.to(torch.int32).contiguous()
    m, h_q, d = q_c.shape
    h_kv = k_c.shape[0] if packed else k_c.shape[1]
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(d))
    out = torch.empty_like(q_c, dtype=q.dtype)
    if m == 0:
        return out
    gate_arg: Optional[torch.Tensor] = None
    if output_gate is not None:
        gate_arg = output_gate
        if gate_arg.dtype != torch.bfloat16:
            gate_arg = gate_arg.to(torch.bfloat16)
        if gate_arg.stride(-1) != 1:
            gate_arg = gate_arg.contiguous()
    g = h_q // h_kv
    m_rows = ((g + 15) // 16) * 16
    tile_s = 256 if d <= 256 else 64
    ws_probs_off = _align_up(m_rows * tile_s * 4, 512)
    ws_pv_off = _align_up(ws_probs_off + m_rows * tile_s * 2, 512)
    ws_k0_off = _align_up(ws_pv_off + m_rows * d * 4, 512)
    ws_k1_off = _align_up(ws_k0_off + tile_s * d * 2, 512)
    ws_v0_off = _align_up(ws_k1_off + tile_s * d * 2, 512)
    ws_v1_off = _align_up(ws_v0_off + tile_s * d * 2, 512)
    ws_ctrl_off = _align_up(ws_v1_off + tile_s * d * 2, 512)
    ws_per_core = _odd_16k(ws_ctrl_off + 512)
    # Upper bound covering up to 64 AIC cores plus Split-S partial (O_part, m/l_part) buffers.
    # Split-S only activates when M * H_kv < cube_cores, so total_splits <= cube_cores <= 64.
    split_bytes = 64 * (g * d * 4 + 32 * 4) + 1024
    name = "qsa_sparse_attn_blocks" if block_rows else "qsa_sparse_attn"
    stream = torch.npu.current_stream(q_c.device).npu_stream
    ws = _get_workspace(q_c.device, f"{name}_{stream}", 64 * ws_per_core + split_bytes)
    op = getattr(_native_lib(), f"qwen4_{name}")
    op(q_c, k_c, v_c, slots, out, ws, scale, gate_arg)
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
        raise ValueError(f"NPU qsa_index_q_norm_rope_store expects bfloat16, got {target_dtype}")
    q_out = torch.empty((num_tokens, hq_pad, head_dim), dtype=torch.bfloat16, device=qk.device)
    if num_tokens == 0:
        return q_out
    qk_c = qk if qk.is_contiguous() else qk.contiguous()
    pos = positions.unsqueeze(0) if positions.ndim == 1 else positions
    if pos.dtype != torch.int64:
        pos = pos.to(torch.int64)
    if pos.stride(-1) != 1:
        pos = pos.contiguous()
    cs_c = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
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
        if (rope_position_buffer.dtype == torch.int64 and rope_position_buffer.is_contiguous())
        else rope_position_buffer.to(torch.int64).contiguous()
    )
    cs_c = cos_sin_cache if cos_sin_cache.is_contiguous() else cos_sin_cache.contiguous()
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
