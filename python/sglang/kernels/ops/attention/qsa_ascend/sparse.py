"""Sparse QSA on BF16, FP16 and packed FP4 caches."""

from __future__ import annotations

import math
from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib
from sglang.kernels.jit.ascend.runtime.scratch import (
    _align_up,
    _odd_16k,
    allocate_workspace,
)

from .indexer import PHYSICAL_BLOCK_STRIDE


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
    *,
    workspace=allocate_workspace,
) -> torch.Tensor:
    """Arbitrary physical token slots, including duplicates and masked holes."""
    return _sparse_attention(
        q,
        k_cache,
        v_cache,
        token_slots,
        softmax_scale,
        output_gate,
        False,
        workspace=workspace,
    )


def qsa_sparse_attention_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    blocks: torch.Tensor,
    softmax_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
    *,
    workspace=allocate_workspace,
) -> torch.Tensor:
    """Gather K/V using one physical base per four-token block on the AIV."""
    if (
        blocks.shape != (q.shape[0], PHYSICAL_BLOCK_STRIDE)
        or blocks.dtype != torch.int32
    ):
        raise ValueError(
            "Expected int32 packed QSA block rows with an aligned length trailer"
        )
    return _sparse_attention(
        q,
        k_cache,
        v_cache,
        blocks,
        softmax_scale,
        output_gate,
        True,
        workspace=workspace,
    )


def _sparse_attention(
    q,
    k_cache,
    v_cache,
    token_slots,
    softmax_scale,
    output_gate,
    block_rows,
    *,
    workspace=allocate_workspace,
):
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
    ws = workspace(q_c.device, f"{name}_{stream}", 64 * ws_per_core + split_bytes)
    op = getattr(_native_lib(), f"qwen4_{name}")
    op(q_c, k_c, v_c, slots, out, ws, scale, gate_arg)
    return out
