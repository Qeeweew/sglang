"""Ascend 910B bare Ascend C 1C2V QSA Indexer & Sparse Attention operators."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch

# Per-(device_idx, key) reusable tiny L2-hot workspaces (~1-2 MiB), Graph-safe.
_WORKSPACES: Dict[Tuple[int, str], torch.Tensor] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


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
        # Allocate generous power-of-2 / 2 MiB minimum so Graph capture never reallocates
        alloc_bytes = max(min_bytes, 2 * 1024 * 1024)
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
    q_tile = 4 if h_q <= 4 else (2 if h_q <= 8 else 1)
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
    """Bare Ascend C 1C2V Flash-Sparse online-softmax GQA (zero [M,S,D] HBM, Graph-safe)."""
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
    ws_per_core = _odd_16k(m_rows * 64 * 4 + 512 + m_rows * 64 * 2 + 512 + m_rows * d * 4)
    ws = _get_workspace(q_c.device, "qsa_sparse_attn", 64 * ws_per_core)
    _native_lib().qwen4_qsa_sparse_attn(q_c, k_c, v_c, slots, out, ws, scale)
    return out
