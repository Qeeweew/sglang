"""Ascend 910B native operators for Qwen4 (PLE, QSA, GDN) without sgl_kernel_npu.

Clean facade re-exporting modular submodules (`ple.py`, `qsa.py`, `gdn.py`) with
thin dispatch guards for non-NPU / non-BF16 reference fallback.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.qwen4.gdn import (
    gdn_causal_conv1d,
    gdn_causal_conv1d_update,
    gdn_chunk_gated_delta_rule,
    gdn_chunk_prefill,
    gdn_conv_state_rollback,
    gdn_copy_slots,
    gdn_fused_decode,
    gdn_fused_gating,
    gdn_gated_rmsnorm,
    gdn_move_intermediate_cache,
    gdn_prepare_chunk_indices,
    gdn_recurrent,
)
from sglang.srt.hardware_backend.npu.qwen4.hc import (
    hc_combine,
    hc_combine_and_norm,
    hc_mix,
)
from sglang.srt.hardware_backend.npu.qwen4.qsa import (
    _relative_indices,
    qsa_expand_blocks_to_physical,
    qsa_fp4_fake_quant_kv,
    qsa_gather_compressed_keys,
    qsa_graph_metadata,
    qsa_index_k_compress_store,
    qsa_index_q_norm_rope_store,
    qsa_logical_to_physical,
)


def ple_short_conv(
    conv_input: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    single_token: bool = False,
) -> torch.Tensor:
    if conv_input.device.type == "npu" and conv_input.dtype == torch.bfloat16:
        from sglang.srt.hardware_backend.npu.qwen4.ple import (
            ple_short_conv as _native_ple_short_conv,
        )

        return _native_ple_short_conv(
            conv_input, weight, dilation, single_token=single_token
        )
    b, c, l_in = conv_input.shape
    k = weight.shape[-1]
    w_len = l_in - (k - 1) * dilation
    w_f = weight.squeeze(1).float()
    if single_token:
        taps = conv_input[:, :, 0 : (k - 1) * dilation + 1 : dilation].float()
        return (taps * w_f.unsqueeze(0)).sum(dim=-1).to(conv_input.dtype)
    acc = conv_input[:, :, :w_len].float() * w_f[:, 0].view(1, c, 1)
    for tap in range(1, k):
        start = tap * dilation
        acc = acc + conv_input[:, :, start : start + w_len].float() * w_f[:, tap].view(
            1, c, 1
        )
    return acc.transpose(1, 2).contiguous().to(conv_input.dtype)


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    from sglang.srt.hardware_backend.npu.qwen4.ple import (
        grouped_gemma_rmsnorm as _native_grouped_norm,
    )

    return _native_grouped_norm(x, weight, group_size, eps)


def qsa_mqa_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> torch.Tensor:
    m, h_q, d = q.shape
    k_2d = k.squeeze(1) if k.ndim == 3 else k
    n = k_2d.shape[0]
    if m == 0 or n == 0:
        return torch.full((m, n), float("-inf"), dtype=torch.float32, device=q.device)
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k_2d.dtype == torch.bfloat16
        and 1 <= h_q <= 16
        and d >= 64
        and d % 64 == 0
    ):
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_mqa_packed as _native_qsa_mqa_packed,
        )

        return _native_qsa_mqa_packed(q, k_2d, row_starts, row_ends)
    scores = torch.matmul(q.float(), k_2d.float().t()) * (1.0 / math.sqrt(d))
    logits = F.relu(scores).sum(dim=1)
    cols = torch.arange(n, device=q.device, dtype=torch.int32).unsqueeze(0)
    valid = (cols >= row_starts.to(torch.int32).unsqueeze(1)) & (
        cols < row_ends.to(torch.int32).unsqueeze(1)
    )
    return torch.where(valid, logits, torch.full_like(logits, float("-inf")))


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    rows_per_request: int = 1,
) -> torch.Tensor:
    m, h_q, d = q.shape
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and 1 <= h_q <= 16
        and d >= 64
        and d % 64 == 0
        and m > 0
        and max_model_len > 0
    ):
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_mqa_paged as _native_qsa_mqa_paged,
        )

        return _native_qsa_mqa_paged(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            rows_per_request=rows_per_request,
        )
    logits = torch.full(
        (m, max_model_len), float("-inf"), dtype=torch.float32, device=q.device
    )
    if m == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits
    page_size = k_cache.shape[1] if k_cache.ndim == 4 else 1
    k_flat = k_cache.reshape(-1, d)
    total_cols = min(max_model_len, page_table.shape[1] * page_size)
    col_idx = torch.arange(total_cols, device=q.device, dtype=torch.int64)
    pages = page_table[:, col_idx // page_size].to(torch.int64).clamp(min=0)
    slots = (pages * page_size + (col_idx % page_size).unsqueeze(0)).clamp(
        0, k_flat.shape[0] - 1
    )
    keys = k_flat.index_select(0, slots.reshape(-1)).view(m, total_cols, d)
    scores = torch.bmm(q.float(), keys.float().transpose(1, 2)) * (1.0 / math.sqrt(d))
    summed = F.relu(scores).sum(dim=1)
    valid = col_idx.unsqueeze(0) < context_lens.to(torch.int64).unsqueeze(1)
    logits[:, :total_cols] = torch.where(
        valid, summed, torch.full_like(summed, float("-inf"))
    )
    return logits


def qsa_mqa_paged_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    topk: int = 512,
    rows_per_request: int = 1,
) -> torch.Tensor:
    m, h_q, d = q.shape
    topk_i = int(topk)
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and 1 <= h_q <= 16
        and d >= 64
        and d % 64 == 0
        and 64 <= topk_i <= 2048
        and topk_i % 64 == 0
    ):
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_mqa_paged_topk as _native_qsa_mqa_paged_topk,
        )

        return _native_qsa_mqa_paged_topk(
            q,
            k_cache,
            page_table,
            context_lens,
            max_model_len,
            topk=topk_i,
            rows_per_request=rows_per_request,
        )
    logits = qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        context_lens,
        max_model_len,
        rows_per_request=rows_per_request,
    )
    return qsa_topk(logits, context_lens, topk_i, starts=None, premasked=True)


def qsa_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    starts: Optional[torch.Tensor] = None,
    premasked: bool = False,
) -> torch.Tensor:
    """Graph-safe Top-K over ``[starts[r], starts[r] + lengths[r])`` returning relative int32 indices.

    When ``premasked=True`` (e.g. logits produced by native ``qsa_mqa_packed`` / ``qsa_mqa_paged``
    which already fill all out-of-range positions with ``-inf``), skips the expensive ``[M, N]``
    masking pass and masks only the ``[M, k_eff]`` selected indices.
    """
    rows, cols = logits.shape
    device = logits.device
    if rows == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=device)
    if cols == 0:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    k_eff = min(topk, cols)
    if premasked:
        scores = logits if logits.dtype == torch.float32 else logits.float()
        vals, abs_idx = torch.topk(scores, k_eff, dim=-1, largest=True, sorted=True)
        if (
            starts is not None
            and k_eff == topk
            and logits.device.type == "npu"
            and logits.dtype == torch.float32
            and logits.is_contiguous()
        ):
            relative = _relative_indices(vals, abs_idx, lengths, starts)
            if relative is not None:
                return relative
        lengths_i32 = lengths if lengths.dtype == torch.int32 else lengths.to(torch.int32)
        if starts is None:
            rel_idx = abs_idx.to(torch.int32)
        else:
            starts_i32 = starts if starts.dtype == torch.int32 else starts.to(torch.int32)
            rel_idx = abs_idx.to(torch.int32) - starts_i32.unsqueeze(1)
        rank = torch.arange(k_eff, device=device, dtype=torch.int32).unsqueeze(0)
        valid_out = (rank < lengths_i32.unsqueeze(1)) & torch.isfinite(vals)
        rel_idx = torch.where(valid_out, rel_idx, -1)
    else:
        lengths_i64 = lengths.to(torch.int64)
        col_idx = torch.arange(cols, device=device, dtype=torch.int64).unsqueeze(0)
        if starts is None:
            starts_i64 = None
            valid = col_idx < lengths_i64.unsqueeze(1)
        else:
            starts_i64 = starts.to(torch.int64)
            valid = (col_idx >= starts_i64.unsqueeze(1)) & (
                col_idx < (starts_i64 + lengths_i64).unsqueeze(1)
            )
        masked = torch.where(
            valid, logits.float(), torch.full_like(logits, float("-inf"), dtype=torch.float32)
        )
        _, abs_idx = torch.topk(masked, k_eff, dim=-1, largest=True, sorted=True)
        rel_idx = (
            abs_idx.to(torch.int32)
            if starts_i64 is None
            else (abs_idx - starts_i64.unsqueeze(1)).to(torch.int32)
        )
        rank = torch.arange(k_eff, device=device, dtype=torch.int64).unsqueeze(0)
        rel_idx = torch.where(rank < lengths_i64.unsqueeze(1), rel_idx, -1)
    if k_eff < topk:
        pad = torch.full((rows, topk - k_eff), -1, dtype=torch.int32, device=device)
        rel_idx = torch.cat([rel_idx, pad], dim=1)
    return rel_idx


def qsa_expand_blocks(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    if block_indices.device.type == "npu":
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_expand_blocks as _native_qsa_expand_blocks,
        )

        return _native_qsa_expand_blocks(
            block_indices, query_positions, sequence_lengths, compress_ratio, token_topk
        )
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    return torch_expand_qsa_block_indices(
        block_indices, query_positions, sequence_lengths, compress_ratio, token_topk
    )


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    m, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    if m == 0:
        return torch.empty_like(q)
    g = h_q // h_kv
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and 1 <= g <= 16
        and d >= 64
        and d % 64 == 0
    ):
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_sparse_attention as _native_qsa_sparse_attention,
        )

        return _native_qsa_sparse_attention(
            q,
            k_cache,
            v_cache,
            token_slots,
            softmax_scale=softmax_scale,
            output_gate=output_gate,
        )
    s = token_slots.shape[1]
    scale = softmax_scale if softmax_scale is not None else (d**-0.5)
    valid = token_slots >= 0
    safe_slots = torch.where(
        valid, token_slots.to(torch.int64), torch.zeros_like(token_slots, dtype=torch.int64)
    )
    k_sel = k_cache.index_select(0, safe_slots.reshape(-1)).view(m, s, h_kv, d)
    v_sel = v_cache.index_select(0, safe_slots.reshape(-1)).view(m, s, h_kv, d)
    q_g = q.view(m, h_kv, g, d).float()
    scores = torch.matmul(q_g, k_sel.permute(0, 2, 3, 1).float()) * scale
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    out = torch.matmul(probs, v_sel.permute(0, 2, 1, 3).float()).reshape(m, h_q, d)
    if output_gate is not None:
        gate_3d = output_gate.reshape(m, h_q, d) if output_gate.ndim == 2 else output_gate
        out = out * torch.sigmoid(gate_3d.float())
    return out.to(q.dtype)


__all__ = [
    "ple_short_conv",
    "grouped_gemma_rmsnorm",
    "qsa_mqa_packed",
    "qsa_mqa_paged",
    "qsa_mqa_paged_topk",
    "qsa_topk",
    "qsa_expand_blocks",
    "qsa_expand_blocks_to_physical",
    "qsa_sparse_attention",
    "qsa_fp4_fake_quant_kv",
    "qsa_gather_compressed_keys",
    "qsa_graph_metadata",
    "qsa_index_k_compress_store",
    "qsa_index_q_norm_rope_store",
    "qsa_logical_to_physical",
    "hc_combine",
    "hc_combine_and_norm",
    "hc_mix",
    "gdn_prepare_chunk_indices",
    "gdn_fused_gating",
    "gdn_gated_rmsnorm",
    "gdn_causal_conv1d",
    "gdn_causal_conv1d_update",
    "gdn_recurrent",
    "gdn_fused_decode",
    "gdn_chunk_prefill",
    "gdn_chunk_gated_delta_rule",
    "gdn_move_intermediate_cache",
    "gdn_copy_slots",
    "gdn_conv_state_rollback",
]
