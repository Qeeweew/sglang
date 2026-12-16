"""Ascend PLE short convolution and state updates."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def ple_short_conv(
    conv_input: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    single_token: bool = False,
) -> torch.Tensor:
    """Bare Ascend C dilated depthwise conv1d for Qwen4 PLE (graph-safe)."""
    x = conv_input.contiguous()
    B, C, L_in = x.shape
    K = weight.shape[-1]
    W = L_in - (K - 1) * dilation
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    w = w.reshape(C, K).contiguous()
    if single_token:
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
    else:
        out = torch.empty((B, W, C), dtype=x.dtype, device=x.device)
    if B > 0 and W > 0 and C > 0:
        _native_lib().qwen4_ple_short_conv(x, w, out, int(dilation))
    return out


def ple_short_conv_decode_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    dilation: int,
    *,
    residual: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fully fused bare Ascend C PLE short-conv decode (graph-safe, slot-0 skip).

    Performs state load, dilated depthwise conv1d, optional SiLU, optional
    residual add, and in-place main + track state shift in one launch.
    """
    x_c = x.contiguous()
    B, C = x_c.shape
    out = torch.empty((B, C), dtype=x_c.dtype, device=x_c.device)
    if B == 0:
        return out
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous() if residual is not None else None
    s_idx = state_indices.contiguous()
    t_idx = track_indices.contiguous() if track_indices is not None else None
    _native_lib().qwen4_ple_short_conv_decode_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        t_idx,
        out,
        int(dilation),
        bool(apply_silu),
    )
    return out


def ple_short_conv_verify_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    valid_tokens: torch.Tensor,
    width: int,
    dilation: int,
    *,
    intermediate_cache: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fully fused bare Ascend C PLE short-conv verify (graph-safe).

    Computes W-step dilated conv1d + SiLU + residual masked by valid_tokens and
    populates intermediate_cache step windows in one launch.
    """
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.shape[0] == 0:
        return out
    C = x_c.shape[1]
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous()
    s_idx = state_indices.contiguous()
    valid_c = valid_tokens.contiguous()
    inter_idx = (
        intermediate_state_indices.contiguous()
        if intermediate_state_indices is not None
        else None
    )
    _native_lib().qwen4_ple_short_conv_verify_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        valid_c,
        intermediate_cache,
        inter_idx,
        out,
        int(width),
        int(dilation),
    )
    return out


def ple_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C decode state movement: build [selected state, x] & shift."""
    x_c = x.contiguous()
    s_idx = state_indices.contiguous()
    B, C = x_c.shape
    state_len = state.shape[2]
    conv_input = torch.empty((B, C, state_len + 1), dtype=x_c.dtype, device=x_c.device)
    if B > 0:
        _native_lib().qwen4_ple_short_conv_state(state, s_idx, x_c, conv_input)
    return conv_input


def ple_short_conv_varlen_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    dilation: int,
    *,
    residual: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    track_offsets: Optional[torch.Tensor] = None,
    apply_silu: bool = False,
) -> torch.Tensor:
    """Bare Ascend C packed-varlen PLE short-conv + state/track writeback."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.shape[0] == 0 or state_indices.shape[0] == 0:
        return out
    C = x_c.shape[1]
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous() if residual is not None else None
    valid_c = valid_tokens.contiguous() if valid_tokens is not None else None
    s_idx = state_indices.contiguous()
    qsl = query_start_loc.contiguous()
    tr_idx = track_indices.contiguous() if track_indices is not None else None
    tr_off = track_offsets.contiguous() if track_offsets is not None else None
    _native_lib().qwen4_ple_short_conv_varlen_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        qsl,
        valid_c,
        tr_idx,
        tr_off,
        out,
        int(dilation),
        bool(apply_silu),
    )
    return out
