"""Ascend 910B bare Ascend C GDN (Gated DeltaNet) operators for Qwen4."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

# Per-(device_idx, tag) reusable L2-hot workspaces (Graph-safe).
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
        alloc_bytes = max(min_bytes, 8 * 1024 * 1024)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = buf
    return buf


def gdn_split_qkvzba(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    num_heads_qk: int,
    num_heads_v: int,
    head_qk: int,
    head_v: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bare Ascend C AIV fused split of contiguous [q|k|v|z] and [b|a]."""
    qkvz_c = mixed_qkvz.contiguous()
    ba_c = mixed_ba.contiguous()
    rows = qkvz_c.shape[0]
    qkv_dim = num_heads_qk * head_qk * 2 + num_heads_v * head_v
    mixed_qkv = torch.empty((rows, qkv_dim), dtype=qkvz_c.dtype, device=qkvz_c.device)
    z = torch.empty(
        (rows, num_heads_v, head_v), dtype=qkvz_c.dtype, device=qkvz_c.device
    )
    b = torch.empty((rows, num_heads_v), dtype=ba_c.dtype, device=ba_c.device)
    a = torch.empty((rows, num_heads_v), dtype=ba_c.dtype, device=ba_c.device)
    if rows > 0:
        _native_lib().qwen4_gdn_split_qkvzba(qkvz_c, ba_c, mixed_qkv, z, b, a)
    return mixed_qkv, z, b, a


def gdn_gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    *,
    group_size: Optional[int] = None,
    activation: str = "swish",
    norm_before_gate: bool = True,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bare Ascend C AIV fused RMSNorm + optional sigmoid/swish gate."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    w_1d = weight.reshape(-1).contiguous()
    g = orig_shape[-1] if (group_size is None or group_size <= 0) else int(group_size)
    if z is None:
        act_mode = 0
        z_2d = None
    elif activation in ("swish", "silu"):
        act_mode = 1
        z_2d = z.reshape(x_2d.shape).contiguous()
    elif activation == "sigmoid":
        act_mode = 2
        z_2d = z.reshape(x_2d.shape).contiguous()
    else:
        raise ValueError(f"Unsupported activation for gdn_gated_rmsnorm: {activation}")

    if out is not None and out.is_contiguous() and out.shape == orig_shape:
        out_2d = out.reshape(x_2d.shape)
    else:
        out_2d = torch.empty_like(x_2d)

    if x_2d.shape[0] > 0:
        _native_lib().qwen4_gdn_gated_rmsnorm(
            x_2d, w_1d, z_2d, out_2d, g, act_mode, bool(norm_before_gate), float(eps)
        )
    res = out_2d.reshape(orig_shape)
    if out is not None and out.data_ptr() != res.data_ptr():
        out.copy_(res)
        return out
    return res


def gdn_fused_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    apply_sigmoid: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bare Ascend C AIV branchless FP32 softplus decay & optional sigmoid(b)."""
    orig_shape = a.shape
    hv = A_log.shape[0]
    a_log_c = A_log.to(torch.float32).contiguous()
    a_2d = a.reshape(-1, hv).contiguous()
    b_2d = b.reshape(-1, hv).contiguous()
    if a_2d.dtype != b_2d.dtype:
        a_2d = a_2d.float()
        b_2d = b_2d.float()
    dt_c = dt_bias.contiguous()
    rows = a_2d.shape[0]
    g_out = torch.empty((rows, hv), dtype=torch.float32, device=a.device)
    beta_out = torch.empty((rows, hv), dtype=torch.float32, device=a.device)
    if rows > 0:
        _native_lib().qwen4_gdn_fused_gating(
            a_log_c, a_2d, b_2d, dt_c, g_out, beta_out, bool(apply_sigmoid)
        )
    return g_out.reshape(orig_shape), beta_out.reshape(orig_shape)


def gdn_l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Bare Ascend C AIV batched L2 normalization along dim=-1."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.numel() > 0:
        _native_lib().qwen4_gdn_l2norm(x_c, out, float(eps))
    return out


def gdn_causal_conv1d(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    *,
    conv_states: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: torch.Tensor,
    has_initial_state: Optional[torch.Tensor] = None,
    activation_mode: int = 1,
    pad_slot_id: int = -1,
    run_mode: int = 0,
) -> torch.Tensor:
    """Bare Ascend C AIV causal_conv1d (run_mode=1 decode/verify & run_mode=0 varlen prefill)."""
    x_c = x.contiguous()
    w_c = weight_t.contiguous()
    b_c = bias.contiguous() if bias is not None else None
    qsl_c = (
        query_start_loc.to(torch.int32).contiguous()
        if query_start_loc is not None
        else None
    )
    idx_c = cache_indices.to(torch.int32).contiguous()
    init_c = (
        has_initial_state.to(torch.uint8).contiguous()
        if has_initial_state is not None
        else None
    )
    out = torch.empty_like(x_c)
    if x_c.shape[0] > 0 and idx_c.shape[0] > 0:
        _native_lib().qwen4_gdn_causal_conv1d(
            x_c,
            w_c,
            b_c,
            conv_states,
            qsl_c,
            idx_c,
            init_c,
            out,
            int(activation_mode),
            int(pad_slot_id),
            int(run_mode),
        )
    return out


def gdn_recurrent_verify(
    mix_qkv: torch.Tensor,
    recurrent_state: torch.Tensor,
    *,
    beta: torch.Tensor,
    scale: float,
    ssm_state_indices: torch.Tensor,
    nk: int,
    nv: int,
    intermediate_state: Optional[torch.Tensor] = None,
    cache_indices: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C Split-V Bank-1 resident recurrent GDN for MTP verify."""
    mix_c = mix_qkv.contiguous()
    bs, seq_w, _ = mix_c.shape
    dv = recurrent_state.shape[-2]
    g_c = g.to(torch.float32).reshape(bs, seq_w, nv).contiguous()
    beta_c = beta.to(torch.bfloat16).reshape(bs, seq_w, nv).contiguous()
    idx_c = cache_indices.to(torch.int32).reshape(bs).contiguous()
    ssm_idx_c = ssm_state_indices.to(torch.int32).reshape(bs, seq_w).contiguous()
    inter_c = (
        intermediate_state.view(-1, nv, dv, recurrent_state.shape[-1])
        if intermediate_state is not None
        else None
    )
    out = torch.empty((bs, seq_w, nv, dv), dtype=mix_c.dtype, device=mix_c.device)
    if bs > 0 and seq_w > 0:
        _native_lib().qwen4_gdn_recurrent_verify(
            mix_c,
            g_c,
            beta_c,
            recurrent_state,
            idx_c,
            inter_c,
            ssm_idx_c,
            out,
            int(nk),
            int(nv),
            float(scale),
        )
    return out


def gdn_recurrent_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    """Bare Ascend C Split-V fused gating + L2Norm + recurrent GDN single-token decode."""
    orig_shape = v.shape
    q_3d = q.reshape(-1, q.shape[-2], q.shape[-1]).contiguous()
    k_3d = k.reshape(-1, k.shape[-2], k.shape[-1]).contiguous()
    v_3d = v.reshape(-1, v.shape[-2], v.shape[-1]).contiguous()
    bs, _, dk = q_3d.shape
    hv, dv = v_3d.shape[1], v_3d.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(dk)
    a_2d = a.reshape(bs, hv).to(torch.bfloat16).contiguous()
    b_2d = b.reshape(bs, hv).to(torch.bfloat16).contiguous()
    a_log_c = A_log.to(torch.float32).contiguous()
    dt_c = dt_bias.contiguous()
    idx_c = cache_indices.to(torch.int32).reshape(bs).contiguous()
    out = torch.empty((bs, hv, dv), dtype=v_3d.dtype, device=v_3d.device)
    if bs > 0:
        _native_lib().qwen4_gdn_recurrent_decode(
            q_3d,
            k_3d,
            v_3d,
            a_2d,
            b_2d,
            a_log_c,
            dt_c,
            ssm_states,
            idx_c,
            out,
            float(scale),
            bool(use_qk_l2norm),
        )
    return out.reshape(orig_shape)


def gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    scale: float,
    chunk_state: Optional[torch.Tensor] = None,
    do_qk_l2norm: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bare Ascend C 1C2V Mixed Cube+Vector WY-chunked GDN prefill (C=64, D=128)."""
    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    T, _, _ = q_c.shape
    hv = v_c.shape[1]
    g_c = g.to(torch.float32).reshape(T, hv).contiguous()
    beta_c = beta.to(torch.float32).reshape(T, hv).contiguous()
    qsl_c = cu_seqlens.to(torch.int32).contiguous()
    bs = qsl_c.shape[0] - 1
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    init_c = initial_state.contiguous() if initial_state is not None else None
    final_state = torch.empty((bs, hv, 128, 128), dtype=state_dtype, device=q_c.device)
    out = torch.empty((T, hv, 128), dtype=q_c.dtype, device=q_c.device)

    chunk_offsets = None
    if chunk_state is not None:
        seqlens = qsl_c[1:] - qsl_c[:-1]
        num_chunks = (seqlens + 63) // 64
        chunk_offsets = (
            torch.cumsum(num_chunks, dim=0) - num_chunks
        ).to(torch.int32).contiguous()

    if bs > 0:
        ws_per_core = _odd_16k(256 * 1024)  # 272 KiB per AIC core
        ws = _get_workspace(q_c.device, "gdn_chunk_prefill", 32 * ws_per_core)
        _native_lib().qwen4_gdn_chunk_prefill(
            q_c,
            k_c,
            v_c,
            g_c,
            beta_c,
            init_c,
            final_state,
            chunk_state,
            qsl_c,
            chunk_offsets,
            out,
            ws,
            float(scale),
            bool(do_qk_l2norm),
        )
    return out, final_state


def gdn_move_intermediate_cache(
    ssm_states: torch.Tensor,
    intermediate_state_cache: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor,
    step_indices: torch.Tensor,
) -> None:
    """Bare Ascend C AIV fused multi-layer MTP intermediate state commit."""
    if dst_indices.numel() == 0:
        return
    _native_lib().qwen4_gdn_move_intermediate_cache(
        ssm_states,
        intermediate_state_cache,
        dst_indices.to(torch.int64).contiguous(),
        src_indices.to(torch.int64).contiguous(),
        step_indices.to(torch.int64).contiguous(),
    )


def gdn_conv_state_rollback(
    conv_states: torch.Tensor,
    slot_indices: torch.Tensor,
    last_steps: torch.Tensor,
    draft_token_num: int,
) -> None:
    """Bare Ascend C AIV fused multi-layer MTP conv state rollback."""
    if slot_indices.numel() == 0:
        return
    _native_lib().qwen4_gdn_conv_state_rollback(
        conv_states,
        slot_indices.to(torch.int64).contiguous(),
        last_steps.to(torch.int64).contiguous(),
        int(draft_token_num),
    )
