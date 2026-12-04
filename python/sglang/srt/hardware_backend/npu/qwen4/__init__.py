"""Ascend 910B native operators for Qwen4 (PLE, QSA, GDN, HC) without sgl_kernel_npu.

Each operator dispatches to bare Ascend C kernels (built into ``libdsv41_kernels.so``
via DeepJIT) when registered, and keeps an exact graph-safe reference implementation
for verification and fallback.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# PLE Dilated Short Convolution (k=4, dilation=3, C=8192)
# ---------------------------------------------------------------------------
def ple_short_conv(
    conv_input: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    single_token: bool = False,
) -> torch.Tensor:
    """Graph-safe dilated depthwise 1D convolution on 910B.

    Args:
        conv_input: ``[B, C, L_in]`` where ``L_in = (K - 1) * dilation + W``.
        weight: ``[C, 1, K]`` depthwise kernel weights.
        dilation: stride between taps (3 for Qwen4 PLE).
        single_token: when True (decode, W=1) return ``[B, C]``; else ``[B, W, C]``.
    """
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
    if w_len <= 0:
        raise ValueError(f"invalid conv_input length {l_in} for k={k}, d={dilation}")

    # Weight shape [1, C, K] in FP32 for exact accumulation across taps.
    w_f = weight.squeeze(1).float()  # [C, K]
    if single_token:
        # Select taps [0, d, 2d, ..., (K-1)d] along dim=-1 -> [B, C, K]
        taps = conv_input[:, :, 0 : (k - 1) * dilation + 1 : dilation].float()
        out = (taps * w_f.unsqueeze(0)).sum(dim=-1)
        return out.to(conv_input.dtype)

    # General W >= 1 (e.g. MTP verify W=4): gather K strided slices of length W.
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
    """Bare Ascend C GroupedGemmaRMSNorm on Ascend 910B."""
    from sglang.srt.hardware_backend.npu.qwen4.ple import (
        grouped_gemma_rmsnorm as _native_grouped_norm,
    )

    return _native_grouped_norm(x, weight, group_size, eps)


# ---------------------------------------------------------------------------
# QSA Indexer & Sparse Attention (bare Ascend C dispatch + exact reference)
# ---------------------------------------------------------------------------
def qsa_mqa_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
) -> torch.Tensor:
    """Weight-free QSA prefill MQA: sum_h(relu(q @ k^T)) / sqrt(D) with [start, end) mask.

    Args:
        q: ``[M, H_q, D]``
        k: ``[N, 1, D]`` or ``[N, D]``
        row_starts: ``[M]`` int32
        row_ends: ``[M]`` int32
    Returns:
        ``[M, N]`` float32 logits with ``-inf`` outside ``[row_starts, row_ends)``.
    """
    m, h_q, d = q.shape
    k_2d = k.squeeze(1) if k.ndim == 3 else k  # [N, D]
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
    scale = 1.0 / math.sqrt(d)
    # [M, H_q, D] @ [D, N] -> [M, H_q, N]
    scores = torch.matmul(q.float(), k_2d.float().t()) * scale
    logits = F.relu(scores).sum(dim=1)  # [M, N]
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
) -> torch.Tensor:
    """Weight-free QSA paged decode/verify MQA.

    Args:
        q: ``[M, H_q, D]``
        k_cache: ``[num_pages, page_size, 1, D]`` or ``[total_slots, 1, D]``
        page_table: ``[M, max_pages]`` int32 page indices
        context_lens: ``[M]`` int32 valid compressed block counts
        max_model_len: output width in compressed blocks
    Returns:
        ``[M, max_model_len]`` float32 logits with ``-inf`` past ``context_lens``.
    """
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

        return _native_qsa_mqa_paged(q, k_cache, page_table, context_lens, max_model_len)
    logits = torch.full(
        (m, max_model_len), float("-inf"), dtype=torch.float32, device=q.device
    )
    if m == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits
    if k_cache.ndim == 4:
        num_pages, page_size = k_cache.shape[0], k_cache.shape[1]
        k_flat = k_cache.reshape(num_pages * page_size, d)
    else:
        page_size = 1
        k_flat = k_cache.reshape(-1, d)

    # Number of positions covered by page_table, capped to max_model_len
    total_cols = min(max_model_len, page_table.shape[1] * page_size)
    col_idx = torch.arange(total_cols, device=q.device, dtype=torch.int64)
    p_idx = col_idx // page_size
    p_off = col_idx % page_size
    pages = page_table[:, p_idx].to(torch.int64).clamp(min=0)
    slots = (pages * page_size + p_off.unsqueeze(0)).clamp(0, k_flat.shape[0] - 1)
    # Gather [M, total_cols, D]
    keys = k_flat.index_select(0, slots.reshape(-1)).view(m, total_cols, d)
    scale = 1.0 / math.sqrt(d)
    # [M, H_q, D] @ [M, D, total_cols] -> [M, H_q, total_cols]
    scores = torch.bmm(q.float(), keys.float().transpose(1, 2)) * scale
    summed = F.relu(scores).sum(dim=1)  # [M, total_cols]
    valid = col_idx.unsqueeze(0) < context_lens.to(torch.int64).unsqueeze(1)
    logits[:, :total_cols] = torch.where(
        valid, summed, torch.full_like(summed, float("-inf"))
    )
    return logits


def qsa_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    starts: torch.Tensor,
) -> torch.Tensor:
    """Graph-safe Top-K over ``[starts[r], starts[r] + lengths[r])`` returning relative int32 indices."""
    rows, cols = logits.shape
    device = logits.device
    if rows == 0:
        return torch.empty((0, topk), dtype=torch.int32, device=device)
    if cols == 0:
        return torch.full((rows, topk), -1, dtype=torch.int32, device=device)

    starts_i64 = starts.to(torch.int64)
    lengths_i64 = lengths.to(torch.int64)
    col_idx = torch.arange(cols, device=device, dtype=torch.int64).unsqueeze(0)
    valid = (col_idx >= starts_i64.unsqueeze(1)) & (
        col_idx < (starts_i64 + lengths_i64).unsqueeze(1)
    )
    masked = torch.where(valid, logits.float(), torch.full_like(logits, float("-inf"), dtype=torch.float32))
    k_eff = min(topk, cols)
    _, abs_idx = torch.topk(masked, k_eff, dim=-1, largest=True, sorted=False)
    rel_idx = (abs_idx - starts_i64.unsqueeze(1)).to(torch.int32)
    rank = torch.arange(k_eff, device=device, dtype=torch.int64).unsqueeze(0)
    in_len = rank < lengths_i64.unsqueeze(1)
    rel_idx = torch.where(in_len, rel_idx, torch.full_like(rel_idx, -1))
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
    """Graph-safe expansion of compressed block indices + causal tail."""
    if block_indices.device.type == "npu":
        from sglang.srt.hardware_backend.npu.qwen4.qsa import (
            qsa_expand_blocks as _native_qsa_expand_blocks,
        )

        return _native_qsa_expand_blocks(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio,
            token_topk,
        )
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    return torch_expand_qsa_block_indices(
        block_indices,
        query_positions,
        sequence_lengths,
        compress_ratio,
        token_topk,
    )


def qsa_sparse_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    token_slots: torch.Tensor,
    softmax_scale: Optional[float] = None,
) -> torch.Tensor:
    """Graph-safe sparse GQA over physical token slots ``[M, S]``."""
    m, h_q, d = q.shape
    h_kv = k_cache.shape[1]
    s = token_slots.shape[1]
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
            q, k_cache, v_cache, token_slots, softmax_scale=softmax_scale
        )
    scale = softmax_scale if softmax_scale is not None else (d ** -0.5)
    valid = token_slots >= 0  # [M, S]
    safe_slots = torch.where(valid, token_slots.to(torch.int64), torch.zeros_like(token_slots, dtype=torch.int64))
    flat_slots = safe_slots.reshape(-1)
    # [M, S, H_kv, D]
    k_sel = k_cache.index_select(0, flat_slots).view(m, s, h_kv, d)
    v_sel = v_cache.index_select(0, flat_slots).view(m, s, h_kv, d)
    repeats = h_q // h_kv
    if repeats > 1:
        # [M, H_kv, G, D]
        q_g = q.view(m, h_kv, repeats, d).float()
        k_g = k_sel.permute(0, 2, 3, 1).float()  # [M, H_kv, D, S]
        scores = torch.matmul(q_g, k_g) * scale  # [M, H_kv, G, S]
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        v_g = v_sel.permute(0, 2, 1, 3).float()  # [M, H_kv, S, D]
        out = torch.matmul(probs, v_g).reshape(m, h_q, d)
    else:
        q_g = q.unsqueeze(2).float()  # [M, H, 1, D]
        k_g = k_sel.permute(0, 2, 3, 1).float()
        scores = torch.matmul(q_g, k_g) * scale
        scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
        probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        v_g = v_sel.permute(0, 2, 1, 3).float()
        out = torch.matmul(probs, v_g).squeeze(2)
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# GDN (Gated DeltaNet) Operations (bare Ascend C dispatch + exact reference)
# ---------------------------------------------------------------------------
def gdn_prepare_chunk_indices(
    cu_seqlens: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Compute [NT, 2] (seq_idx, chunk_idx_in_seq) pairs for packed sequences."""
    seqlens = torch.diff(cu_seqlens)
    num_chunks = (seqlens + chunk_size - 1) // chunk_size
    total = int(num_chunks.sum().item())
    if total == 0:
        return torch.empty((0, 2), dtype=torch.int32, device=cu_seqlens.device)
    seq_ids = torch.repeat_interleave(
        torch.arange(seqlens.shape[0], device=cu_seqlens.device, dtype=torch.int32),
        num_chunks.to(torch.int64),
    )
    chunk_starts = torch.cumsum(num_chunks, dim=0) - num_chunks
    chunk_ids = (
        torch.arange(total, device=cu_seqlens.device, dtype=torch.int32)
        - torch.repeat_interleave(chunk_starts.to(torch.int32), num_chunks.to(torch.int64))
    )
    return torch.stack([seq_ids, chunk_ids], dim=-1)


def gdn_l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.ndim >= 2
        and x.shape[-1] in (64, 128, 192, 256)
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_l2norm_fwd as _native_gdn_l2norm,
        )

        return _native_gdn_l2norm(x, eps=eps)
    x_f = x.float()
    return (x_f * torch.rsqrt((x_f * x_f).sum(dim=-1, keepdim=True) + eps)).to(x.dtype)


def gdn_fused_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    apply_sigmoid: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute decay ``g = -exp(A_log) * softplus(a + dt_bias)`` and ``beta``."""
    if (
        a.device.type == "npu"
        and a.dtype in (torch.bfloat16, torch.float32)
        and b.dtype in (torch.bfloat16, torch.float32)
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and A_log.ndim == 1
        and 1 <= A_log.shape[0] <= 256
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_fused_gating as _native_gdn_fused_gating,
        )

        return _native_gdn_fused_gating(
            A_log, a, b, dt_bias, apply_sigmoid=apply_sigmoid
        )
    g = -torch.exp(A_log.float()) * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float()) if apply_sigmoid else b.float()
    return g, beta


def gdn_causal_conv1d(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    *,
    conv_states: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    activation_mode: int = 1,
    pad_slot_id: int = -1,
    run_mode: int = 0,
) -> torch.Tensor:
    """Graph-safe causal_conv1d matching AscendGDNAttnBackend's [pool, W, C] state layout.

    Args:
        x: ``[T, C]`` input activations.
        weight_t: ``[K, C]`` transposed depthwise conv weights.
        conv_states: ``[num_slots, state_w, C]`` where ``state_w >= K - 1``
            (and ``state_w = (K - 1) + (draft_tokens - 1)`` under MTP verify).
        run_mode: 0 = prefill (varlen), 1 = decode / MTP verify.
    """
    t_total, c = x.shape
    k = weight_t.shape[0]
    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and weight_t.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and (bias is None or bias.dtype == torch.bfloat16)
        and cache_indices is not None
        and 1 <= k <= 8
        and (k - 1) <= conv_states.shape[1] <= 16
        and (
            run_mode == 0
            or (
                cache_indices.shape[0] > 0
                and t_total % cache_indices.shape[0] == 0
                and (t_total // cache_indices.shape[0]) <= 16
            )
        )
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_causal_conv1d as _native_gdn_causal_conv1d,
        )

        return _native_gdn_causal_conv1d(
            x,
            weight_t,
            conv_states=conv_states,
            bias=bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation_mode=activation_mode,
            pad_slot_id=pad_slot_id,
            run_mode=run_mode,
        )
    w_state = k - 1
    w_f = weight_t.float()  # [K, C]
    b_f = bias.float() if bias is not None else None
    orig_dtype = x.dtype

    if run_mode == 1:
        # Decode (tokens_per_seq=1) or MTP verify (tokens_per_seq=draft_token_num)
        bs = cache_indices.shape[0]
        tokens_per_seq = t_total // max(bs, 1)
        x_3d = x.view(bs, tokens_per_seq, c)
        valid_slot = cache_indices != pad_slot_id
        safe_idx = torch.where(
            valid_slot, cache_indices.to(torch.int64), torch.zeros_like(cache_indices, dtype=torch.int64)
        )
        # Current state tail is the last w_state rows of conv_states[slot]
        prev = conv_states.index_select(0, safe_idx)[:, -w_state:, :]  # [B, K-1, C]
        full = torch.cat([prev, x_3d], dim=1)  # [B, K-1+W, C]
        full_f = full.float()

        acc = full_f[:, :tokens_per_seq, :] * w_f[0].view(1, 1, c)
        for tap in range(1, k):
            acc = acc + full_f[:, tap : tap + tokens_per_seq, :] * w_f[tap].view(1, 1, c)
        if b_f is not None:
            acc = acc + b_f.view(1, 1, c)
        if activation_mode == 1:
            acc = F.silu(acc)

        # Update conv_states in place: store last state_w rows of full
        state_len = conv_states.shape[1]
        if full.shape[1] >= state_len:
            new_state = full[:, -state_len:, :].to(conv_states.dtype)
        else:
            pad_len = state_len - full.shape[1]
            old_head = conv_states.index_select(0, safe_idx)[:, -state_len : -w_state, :]
            new_state = torch.cat([old_head[:, -pad_len:, :], full], dim=1).to(conv_states.dtype)
        # Avoid modifying slot 0 for pad_slot_id rows
        cur_state = conv_states.index_select(0, safe_idx)
        merged_state = torch.where(valid_slot[:, None, None], new_state, cur_state)
        conv_states.index_copy_(0, safe_idx, merged_state)
        return acc.reshape(t_total, c).to(orig_dtype)

    # run_mode == 0: varlen prefill with query_start_loc
    qsl = query_start_loc.detach().cpu().tolist()
    bs = len(qsl) - 1
    out = torch.empty_like(x)
    idx_cpu = cache_indices.detach().cpu().tolist()
    has_init_cpu = (
        has_initial_state.detach().cpu().tolist()
        if has_initial_state is not None
        else [False] * bs
    )
    for i in range(bs):
        s, e = int(qsl[i]), int(qsl[i + 1])
        length = e - s
        if length <= 0:
            continue
        slot = int(idx_cpu[i])
        seq_x = x[s:e]  # [L, C]
        if slot != pad_slot_id and has_init_cpu[i]:
            init = conv_states[slot, -w_state:, :].to(x.dtype)
        else:
            init = seq_x.new_zeros((w_state, c))
        full = torch.cat([init, seq_x], dim=0)  # [L + K - 1, C]
        # Depthwise conv1d via native F.conv1d ([1, C, L+K-1] * [C, 1, K])
        y = F.conv1d(
            full.transpose(0, 1).unsqueeze(0).float(),
            w_f.transpose(0, 1).unsqueeze(1),
            bias=b_f,
            groups=c,
        ).squeeze(0).transpose(0, 1)
        if activation_mode == 1:
            y = F.silu(y)
        out[s:e] = y.to(orig_dtype)
        if slot != pad_slot_id:
            conv_states[slot, -w_state:, :] = full[-w_state:, :].to(conv_states.dtype)
    return out


def gdn_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    actual_seq_lengths: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    chunk_state: Optional[torch.Tensor] = None,
    g: torch.Tensor,
    chunk_size: int = 64,
    use_qk_l2norm_in_kernel: bool = False,
    head_first: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """WY-chunked Gated DeltaNet prefill (bare Ascend C 1C2V dispatch + exact reference)."""
    del head_first, kwargs
    q_3d = q.squeeze(0) if q.ndim == 4 else q
    k_3d = k.squeeze(0) if k.ndim == 4 else k
    v_3d = v.squeeze(0) if v.ndim == 4 else v
    t_total, h_qk, d_k = q_3d.shape
    h_v, d_v = v_3d.shape[1], v_3d.shape[2]
    if scale is None:
        scale = d_k**-0.5
    if cu_seqlens is None:
        assert actual_seq_lengths is not None
        qsl = torch.zeros(
            actual_seq_lengths.shape[0] + 1, dtype=torch.int32, device=q_3d.device
        )
        qsl[1:] = torch.cumsum(actual_seq_lengths.to(torch.int32), dim=0)
    else:
        qsl = cu_seqlens.to(torch.int32)

    if (
        q_3d.device.type == "npu"
        and q_3d.dtype == torch.bfloat16
        and k_3d.dtype == torch.bfloat16
        and v_3d.dtype == torch.bfloat16
        and d_k == 128
        and d_v == 128
        and h_v % h_qk == 0
        and chunk_size == 64
        and (
            initial_state is None
            or initial_state.dtype in (torch.float32, torch.bfloat16)
        )
        and (
            chunk_state is None
            or chunk_state.dtype in (torch.float32, torch.bfloat16)
        )
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_chunk_prefill as _native_gdn_chunk_prefill,
        )

        out, final_states = _native_gdn_chunk_prefill(
            q_3d,
            k_3d,
            v_3d,
            g=g.squeeze(0) if g.ndim == 3 else g,
            beta=beta.squeeze(0) if beta.ndim == 3 else beta,
            initial_state=initial_state,
            cu_seqlens=qsl,
            scale=float(scale),
            chunk_state=chunk_state,
            do_qk_l2norm=bool(use_qk_l2norm_in_kernel),
        )
        return (out.unsqueeze(0) if q.ndim == 4 else out), final_states

    if use_qk_l2norm_in_kernel:
        q_3d = gdn_l2norm_fwd(q_3d)
        k_3d = gdn_l2norm_fwd(k_3d)
    repeats = h_v // h_qk
    lens = (
        actual_seq_lengths.detach().cpu().tolist()
        if actual_seq_lengths is not None
        else torch.diff(qsl).detach().cpu().tolist()
    )
    bs = len(lens)
    orig_dtype = q_3d.dtype
    q, k, v = q_3d, k_3d, v_3d
    g = g.squeeze(0) if g.ndim == 3 else g
    beta = beta.squeeze(0) if beta.ndim == 3 else beta

    out = torch.empty((t_total, h_v, d_v), dtype=orig_dtype, device=q.device)
    final_states = torch.zeros(
        (bs, h_v, d_v, d_k),
        dtype=initial_state.dtype if initial_state is not None else torch.float32,
        device=q.device,
    )

    offset = 0
    chunk_cursor = 0
    for b_idx, seq_len in enumerate(lens):
        seq_len = int(seq_len)
        state = (
            initial_state[b_idx].float().clone()
            if initial_state is not None
            else torch.zeros((h_v, d_v, d_k), dtype=torch.float32, device=q.device)
        )
        if seq_len <= 0:
            final_states[b_idx] = state.to(final_states.dtype)
            continue

        q_seq = q[offset : offset + seq_len].float()
        k_seq = k[offset : offset + seq_len].float()
        if repeats > 1:
            q_seq = q_seq.repeat_interleave(repeats, dim=1)
            k_seq = k_seq.repeat_interleave(repeats, dim=1)
        v_seq = v[offset : offset + seq_len].float()
        g_seq = g[offset : offset + seq_len].float()
        beta_seq = beta[offset : offset + seq_len].float()

        # Process in chunks of chunk_size using WY formulation
        for c_start in range(0, seq_len, chunk_size):
            c_end = min(c_start + chunk_size, seq_len)
            c_len = c_end - c_start
            if chunk_state is not None and chunk_cursor < chunk_state.shape[0]:
                chunk_state[chunk_cursor].copy_(state.to(chunk_state.dtype))
            chunk_cursor += 1

            # [H_v, C, D]
            qc = q_seq[c_start:c_end].transpose(0, 1) * scale
            kc = k_seq[c_start:c_end].transpose(0, 1)
            vc = v_seq[c_start:c_end].transpose(0, 1)
            gc = g_seq[c_start:c_end].transpose(0, 1)  # [H_v, C]
            bc = beta_seq[c_start:c_end].transpose(0, 1)  # [H_v, C]

            g_cum = torch.cumsum(gc, dim=-1)  # [H_v, C]
            # Strictly lower triangular decay matrix L[i, j] = exp(g_cum[i] - g_cum[j]) for i > j
            diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [H_v, C, C]
            tril_strict = torch.tril(
                torch.ones((c_len, c_len), dtype=torch.bool, device=q.device), diagonal=-1
            )
            tril_incl = torch.tril(
                torch.ones((c_len, c_len), dtype=torch.bool, device=q.device), diagonal=0
            )
            # K @ K^T scaled by beta[i] * exp(g_cum[i] - g_cum[j])
            kkt = torch.matmul(kc, kc.transpose(-1, -2))  # [H_v, C, C]
            decay_strict = torch.exp(diff.masked_fill(~tril_strict, float("-inf")))
            A = (kkt * decay_strict) * bc.unsqueeze(-1)  # strictly lower triangular
            eye = torch.eye(c_len, dtype=torch.float32, device=q.device).unsqueeze(0)
            # Solve (I + A) X = rhs via forward substitution / triangular solve
            L = eye + A
            k_scaled = kc * (bc * torch.exp(g_cum)).unsqueeze(-1)
            v_scaled = vc * bc.unsqueeze(-1)
            W = torch.linalg.solve_triangular(L, k_scaled, upper=False, unitriangular=True)
            U = torch.linalg.solve_triangular(L, v_scaled, upper=False, unitriangular=True)

            # Effective value after subtracting state contribution: U_new = U - W @ S^T
            # state is [H_v, D_v, D_k], so state.transpose(-1, -2) is [H_v, D_k, D_v]
            u_new = U - torch.matmul(W, state.transpose(-1, -2))  # [H_v, C, D_v]

            # Attention output within chunk + from initial state
            decay_incl = torch.exp(diff.masked_fill(~tril_incl, float("-inf")))
            attn = torch.matmul(qc, kc.transpose(-1, -2)) * decay_incl  # [H_v, C, C]
            o_intra = torch.matmul(attn, u_new)  # [H_v, C, D_v]
            q_decay = qc * torch.exp(g_cum).unsqueeze(-1)  # [H_v, C, D_k]
            o_inter = torch.matmul(q_decay, state.transpose(-1, -2))  # [H_v, C, D_v]
            out[offset + c_start : offset + c_end] = (o_inter + o_intra).transpose(0, 1).to(
                orig_dtype
            )

            # Update state: S = S * exp(g_last) + (u_new^T @ (k * exp(g_last - g_cum)))
            g_last = g_cum[:, -1:]  # [H_v, 1]
            k_end = kc * torch.exp(g_last - g_cum).unsqueeze(-1)  # [H_v, C, D_k]
            state = state * torch.exp(g_last).unsqueeze(-1) + torch.matmul(
                u_new.transpose(-1, -2), k_end
            )

        final_states[b_idx] = state.to(final_states.dtype)
        offset += seq_len

    return out, final_states


def gdn_recurrent_gated_delta_rule(
    mix_qkv: torch.Tensor,
    recurrent_state: torch.Tensor,
    *,
    beta: torch.Tensor,
    scale: float,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    nk: int,
    nv: int,
    intermediate_state: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    g: torch.Tensor,
) -> torch.Tensor:
    """Graph-safe recurrent GDN for MTP verify (multi-step with intermediate state capture).

    Args:
        mix_qkv: ``[B, W, 2*nk*dk + nv*dv]``
        recurrent_state: ``[num_slots, nv, dv, dk]``
        beta: ``[B, W, nv]`` (pre-sigmoid raw b, since AscendGDNAttnBackend uses without_sigmoid)
        g: ``[B, W, nv]`` float32 log-decay
        intermediate_state: ``[B*W, nv, dv, dk]`` (or ``[B, W, nv, dv, dk]``)
    """
    del actual_seq_lengths, num_accepted_tokens
    bs, seq_w, total_dim = mix_qkv.shape
    dk = recurrent_state.shape[-1]
    dv = recurrent_state.shape[-2]
    if (
        mix_qkv.device.type == "npu"
        and mix_qkv.dtype == torch.bfloat16
        and dk == 128
        and dv == 128
        and nv % nk == 0
        and cache_indices is not None
        and recurrent_state.dtype in (torch.float32, torch.bfloat16)
        and (
            intermediate_state is None
            or intermediate_state.dtype == recurrent_state.dtype
        )
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_recurrent_verify as _native_gdn_recurrent_verify,
        )

        return _native_gdn_recurrent_verify(
            mix_qkv,
            recurrent_state,
            beta=beta,
            scale=scale,
            ssm_state_indices=ssm_state_indices,
            nk=nk,
            nv=nv,
            intermediate_state=intermediate_state,
            cache_indices=cache_indices,
            g=g,
        )
    q_dim = nk * dk
    v_dim = nv * dv
    repeats = nv // nk
    orig_dtype = mix_qkv.dtype

    q, k, v = torch.split(mix_qkv, [q_dim, q_dim, v_dim], dim=-1)
    q = gdn_l2norm_fwd(q.view(bs, seq_w, nk, dk)).float() * scale
    k = gdn_l2norm_fwd(k.view(bs, seq_w, nk, dk)).float()
    if repeats > 1:
        q = q.repeat_interleave(repeats, dim=2)
        k = k.repeat_interleave(repeats, dim=2)
    v = v.view(bs, seq_w, nv, dv).float()
    beta_sig = torch.sigmoid(beta.float())
    g_exp = torch.exp(g.float())

    slot_idx = cache_indices.to(torch.int64).clamp(min=0)
    state = recurrent_state.index_select(0, slot_idx).float()  # [B, nv, dv, dk]
    outputs = []
    inter_view = (
        intermediate_state.view(-1, nv, dv, dk) if intermediate_state is not None else None
    )
    ssm_flat = ssm_state_indices.reshape(bs, seq_w).to(torch.int64)

    for step in range(seq_w):
        qt = q[:, step]  # [B, nv, dk]
        kt = k[:, step]  # [B, nv, dk]
        vt = v[:, step]  # [B, nv, dv]
        bt = beta_sig[:, step].unsqueeze(-1)  # [B, nv, 1]
        gt = g_exp[:, step].unsqueeze(-1).unsqueeze(-1)  # [B, nv, 1, 1]

        state = state * gt
        # kv_mem = S @ k -> [B, nv, dv]
        kv_mem = torch.matmul(state, kt.unsqueeze(-1)).squeeze(-1)
        delta = (vt - kv_mem) * bt  # [B, nv, dv]
        state = state + delta.unsqueeze(-1) * kt.unsqueeze(-2)
        ot = torch.matmul(state, qt.unsqueeze(-1)).squeeze(-1)  # [B, nv, dv]
        outputs.append(ot)

        if inter_view is not None:
            inter_view.index_copy_(0, ssm_flat[:, step], state.to(inter_view.dtype))

    if inter_view is None:
        recurrent_state.index_copy_(0, slot_idx, state.to(recurrent_state.dtype))
    return torch.stack(outputs, dim=1).to(orig_dtype)


def gdn_fused_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_source: Optional[torch.Tensor] = None,
    inplace_final_state: bool = True,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    disable_state_update: bool = False,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    cache_steps: Optional[int] = None,
    **kwargs,
):
    """Graph-safe single-token GDN decode matching fused_sigmoid_gating_delta_rule_update.

    Returns ``out`` tensor matching ``v.shape`` (single tensor, matching TritonGDNKernel).
    """
    del cu_seqlens, num_accepted_tokens, cache_steps, kwargs
    state_pool = (
        initial_state_source if initial_state_source is not None else initial_state
    )
    state_idx = (
        initial_state_indices
        if initial_state_indices is not None
        else ssm_state_indices
    )
    assert state_pool is not None
    orig_shape = v.shape
    orig_dtype = q.dtype

    # Fast bare Ascend C Split-V decode path (single fused launch!).
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and q.shape[-1] == 128
        and v.shape[-1] == 128
        and v.shape[-2] % q.shape[-2] == 0
        and a is not None
        and b is not None
        and A_log is not None
        and dt_bias is not None
        and state_idx is not None
        and inplace_final_state
        and not disable_state_update
        and intermediate_states_buffer is None
        and state_pool.dtype in (torch.float32, torch.bfloat16)
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_recurrent_decode as _native_gdn_recurrent_decode,
        )

        return _native_gdn_recurrent_decode(
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            state_pool,
            state_idx,
            scale=scale,
            use_qk_l2norm=use_qk_l2norm_in_kernel,
        )

    q_3d = q.reshape(-1, q.shape[-2], q.shape[-1])
    k_3d = k.reshape(-1, k.shape[-2], k.shape[-1])
    v_3d = v.reshape(-1, v.shape[-2], v.shape[-1])
    bs, nk, dk = q_3d.shape
    nv, dv = v_3d.shape[1], v_3d.shape[2]
    repeats = nv // nk
    if scale is None:
        scale = dk**-0.5

    if g is None or beta is None:
        assert a is not None and b is not None and A_log is not None and dt_bias is not None
        g, beta = gdn_fused_gating(
            A_log, a.reshape(bs, nv), b.reshape(bs, nv), dt_bias, apply_sigmoid=True
        )
    else:
        g = g.reshape(bs, nv).float()
        beta = beta.reshape(bs, nv).float()

    if use_qk_l2norm_in_kernel:
        q_f = gdn_l2norm_fwd(q_3d).float() * scale
        k_f = gdn_l2norm_fwd(k_3d).float()
    else:
        q_f = q_3d.float() * scale
        k_f = k_3d.float()
    if repeats > 1:
        q_f = q_f.repeat_interleave(repeats, dim=1)
        k_f = k_f.repeat_interleave(repeats, dim=1)
    v_f = v_3d.float()

    if state_idx is not None:
        idx = state_idx.reshape(-1).to(torch.int64)
        valid = idx >= 0
        safe_idx = torch.where(valid, idx, torch.zeros_like(idx))
        state = state_pool.index_select(0, safe_idx).float()  # [B, nv, dv, dk]
    else:
        valid = None
        safe_idx = None
        state = state_pool.float()

    gt = torch.exp(g).unsqueeze(-1).unsqueeze(-1)  # [B, nv, 1, 1]
    bt = beta.unsqueeze(-1)  # [B, nv, 1]

    state = state * gt
    kv_mem = torch.matmul(state, k_f.unsqueeze(-1)).squeeze(-1)  # [B, nv, dv]
    delta = (v_f - kv_mem) * bt
    state = state + delta.unsqueeze(-1) * k_f.unsqueeze(-2)
    out = torch.matmul(state, q_f.unsqueeze(-1)).squeeze(-1)  # [B, nv, dv]

    if inplace_final_state and not disable_state_update and safe_idx is not None:
        cur = state_pool.index_select(0, safe_idx)
        updated = torch.where(
            valid[:, None, None, None], state.to(state_pool.dtype), cur
        )
        state_pool.index_copy_(0, safe_idx, updated)

    return out.to(orig_dtype).reshape(orig_shape)


def gdn_move_intermediate_cache(
    ssm_states: torch.Tensor,
    intermediate_state_cache: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor,
    step_indices: torch.Tensor,
    h_block_size: int = 1,
) -> None:
    """Graph-safe gather-scatter from [L, N, W, H, Dv, Dk] -> [L, pool, H, Dv, Dk]."""
    del h_block_size
    if dst_indices.numel() == 0:
        return
    if (
        ssm_states.device.type == "npu"
        and ssm_states.is_contiguous()
        and intermediate_state_cache.is_contiguous()
        and ssm_states.dtype == intermediate_state_cache.dtype
        and ssm_states.ndim == 5
        and intermediate_state_cache.ndim == 6
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_move_intermediate_cache as _native_move_inter,
        )

        _native_move_inter(
            ssm_states,
            intermediate_state_cache,
            dst_indices,
            src_indices,
            step_indices,
        )
        return
    valid = (step_indices >= 0) & (dst_indices >= 0)
    safe_dst = torch.where(valid, dst_indices.to(torch.int64), torch.zeros_like(dst_indices, dtype=torch.int64))
    safe_src = src_indices.to(torch.int64)
    safe_step = torch.where(valid, step_indices.to(torch.int64), torch.zeros_like(step_indices, dtype=torch.int64))
    gathered = intermediate_state_cache[:, safe_src, safe_step]  # [L, N, H, Dv, Dk]
    existing = ssm_states[:, safe_dst]
    merged = torch.where(
        valid.view(1, -1, 1, 1, 1), gathered.to(ssm_states.dtype), existing
    )
    ssm_states[:, safe_dst] = merged


def gdn_conv_state_rollback(
    conv_states: torch.Tensor,
    slot_indices: torch.Tensor,
    last_steps: torch.Tensor,
    draft_token_num: int,
) -> None:
    """Graph-safe rollback of GDN conv state window [L, pool, W_ext, C] after MTP verify."""
    if slot_indices.numel() == 0:
        return
    if (
        conv_states.device.type == "npu"
        and conv_states.is_contiguous()
        and conv_states.ndim == 4
    ):
        from sglang.srt.hardware_backend.npu.qwen4.gdn import (
            gdn_conv_state_rollback as _native_conv_rollback,
        )

        _native_conv_rollback(conv_states, slot_indices, last_steps, draft_token_num)
        return
    w_ext = conv_states.shape[2]
    w_state = w_ext - (draft_token_num - 1)
    if w_state <= 0:
        return
    valid = (last_steps >= 0) & (slot_indices >= 0)
    safe_slots = torch.where(
        valid, slot_indices.to(torch.int64), torch.zeros_like(slot_indices, dtype=torch.int64)
    )
    # Clamped start col per request: [N, w_state]
    starts = torch.where(
        valid,
        last_steps.to(torch.int64).clamp(0, draft_token_num - 1),
        torch.full_like(last_steps, w_ext - w_state, dtype=torch.int64),
    )
    cols = starts.unsqueeze(1) + torch.arange(
        w_state, device=conv_states.device, dtype=torch.int64
    ).unsqueeze(0)  # [N, w_state]
    # Selected rows: [L, N, w_ext, C]
    sel = conv_states[:, safe_slots]
    gather_idx = cols.view(1, -1, w_state, 1).expand(sel.shape[0], -1, -1, sel.shape[3])
    rolled = torch.gather(sel, dim=2, index=gather_idx)  # [L, N, w_state, C]
    cur_tail = sel[:, :, -w_state:, :]
    new_tail = torch.where(valid.view(1, -1, 1, 1), rolled, cur_tail)
    conv_states[:, safe_slots, -w_state:, :] = new_tail
