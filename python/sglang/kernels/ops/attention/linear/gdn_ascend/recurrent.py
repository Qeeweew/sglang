"""Ascend GDN recurrent decode and multi-token verification."""

from __future__ import annotations

import math
from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib

from .common import _as_row_major_2d


def gdn_recurrent(
    q_or_mix: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    hk: int,
    hv: int,
    dk: int = 128,
    dv: int = 128,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    intermediate_state: Optional[torch.Tensor] = None,
    inter_indices: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified GDN recurrent kernel for BOTH decode (W=1) and MTP verify (W=draft_len).

    Always fuses A_log/dt_bias gating and optional Q/K L2Norm; supports both packed
    ``mixed_qkv`` ([B*W, 2*hk*dk+hv*dv]) and separate ``(q, k, v)`` tensors.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(dk)
    packed = k is None and v is None
    if packed:
        mix_w = 2 * hk * dk + hv * dv
        if (
            q_or_mix.dim() == 2
            and q_or_mix.shape[1] == mix_w
            and q_or_mix.stride(1) == 1
            and q_or_mix.stride(0) >= mix_w
        ):
            q_in = q_or_mix
        else:
            q_in = q_or_mix.reshape(-1, mix_w).contiguous()
        k_in, v_in = None, None
        total_tokens = q_in.shape[0]
    else:
        assert k is not None and v is not None
        q_in = q_or_mix.reshape(-1, hk, dk).contiguous()
        k_in = k.reshape(-1, hk, dk).contiguous()
        v_in = v.reshape(-1, hv, dv).contiguous()
        total_tokens = q_in.shape[0]

    a_in = _as_row_major_2d(a, total_tokens, hv)
    b_in = _as_row_major_2d(b, total_tokens, hv)
    if a_in.dtype != b_in.dtype:
        a_in = a_in.float()
        b_in = b_in.float()
    a_log_in = A_log.float().contiguous()
    dt_in = dt_bias.contiguous()
    if dt_in.dtype not in (torch.bfloat16, torch.float32):
        dt_in = dt_in.float()
    c_idx = cache_indices.to(torch.int32).contiguous()
    i_idx = (
        inter_indices.to(torch.int32).contiguous()
        if inter_indices is not None
        else None
    )

    out_buf = (
        out.reshape(total_tokens, hv, dv)
        if out is not None
        else torch.empty(
            (total_tokens, hv, dv), dtype=torch.bfloat16, device=q_in.device
        )
    )
    if total_tokens > 0 and c_idx.shape[0] > 0:
        _native_lib().qwen4_gdn_recurrent(
            q_in,
            k_in,
            v_in,
            a_in,
            b_in,
            a_log_in,
            dt_in,
            ssm_states,
            c_idx,
            intermediate_state,
            i_idx,
            out_buf,
            int(hk),
            int(hv),
            int(dk),
            int(dv),
            float(scale),
            bool(use_qk_l2norm),
        )
    return out_buf


# Compatibility adapters matching TritonGDNKernel / FLA signatures when called outside AscendGDNAttnBackend.
def gdn_fused_decode(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    intermediate_state: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    del cu_seqlens, kwargs
    orig_shape = v.shape
    hv, dv = orig_shape[-2], orig_shape[-1]
    hk, dk = k.shape[-2], k.shape[-1]
    out = gdn_recurrent(
        q,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        k=k,
        v=v,
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        intermediate_state=intermediate_state,
        inter_indices=intermediate_state_indices,
    )
    return out.reshape(orig_shape)
