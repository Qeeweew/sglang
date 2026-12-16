"""Ascend GDN gated RMSNorm."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def gdn_gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: Optional[torch.Tensor],
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    activation: str = "swish",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Gated RMSNorm matching Qwen4/Qwen3.5 RMSNormGated (zero-copy strided z)."""
    orig_shape = x.shape
    H = orig_shape[-1]
    G = H if group_size is None else int(group_size)
    act_mode = 0 if z is None else (2 if activation == "sigmoid" else 1)

    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and (z is None or z.dtype == torch.bfloat16)
        and G % 64 == 0
        and G <= 512
        and H % G == 0
    ):
        w1d = weight if weight.is_contiguous() else weight.contiguous()
        x2d = x.reshape(-1, H)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        direct_out = (
            out is not None
            and out.is_contiguous()
            and out.shape == orig_shape
            and out.dtype == x.dtype
            and out.device == x.device
        )

        # Zero-copy 3D token-strided z [T, nv, dv] paired with 2D [T*nv, dv] or 3D [T, nv, dv] x.
        if (
            z is not None
            and z.dim() == 3
            and z.shape[2] == G
            and H == G
            and w1d.numel() == G
            and z.shape[0] * z.shape[1] == x2d.shape[0]
            and z.stride(2) == 1
            and z.stride(1) == G
            and z.stride(0) >= z.shape[1] * G
        ):
            T_tok, nv_tok = z.shape[0], z.shape[1]
            H_eff = nv_tok * G
            x_eff = x2d.view(T_tok, H_eff)
            z_eff = z.as_strided((T_tok, H_eff), (z.stride(0), 1), z.storage_offset())
            out_eff = (
                out.view(T_tok, H_eff)
                if direct_out
                else torch.empty((T_tok, H_eff), dtype=x.dtype, device=x.device)
            )
            if T_tok > 0 and nv_tok > 0:
                _native_lib().qwen4_gdn_gated_rmsnorm(
                    x_eff,
                    w1d,
                    z_eff,
                    out_eff,
                    G,
                    act_mode,
                    bool(norm_before_gate),
                    float(eps),
                )
            if out is not None:
                if not direct_out:
                    out.copy_(out_eff.reshape(orig_shape))
                return out
            return out_eff.reshape(orig_shape)

        if z is None:
            z2d = None
        elif (
            z.dim() == 2
            and z.shape == x2d.shape
            and z.stride(1) == 1
            and z.stride(0) >= H
        ):
            z2d = z
        else:
            z2d = z.reshape(-1, H).contiguous()
        out2d = out.reshape(-1, H) if direct_out else torch.empty_like(x2d)
        if x2d.shape[0] > 0:
            _native_lib().qwen4_gdn_gated_rmsnorm(
                x2d, w1d, z2d, out2d, G, act_mode, bool(norm_before_gate), float(eps)
            )
        if out is not None:
            if not direct_out:
                out.copy_(out2d.reshape(orig_shape))
            return out
        return out2d.reshape(orig_shape)

    # Generic fallback for non-BF16 or unusual group sizes
    xf = x.float()
    wf = weight.float()
    zf = (
        z.reshape(orig_shape).float()
        if (z is not None and z.shape != orig_shape)
        else (z.float() if z is not None else None)
    )
    if zf is not None and not norm_before_gate:
        gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
        xf = xf * gate
    xf_g = xf.reshape(*orig_shape[:-1], H // G, G)
    inv_rms = torch.rsqrt(xf_g.pow(2).mean(dim=-1, keepdim=True) + eps)
    yf = (xf_g * inv_rms).reshape(orig_shape)
    yf = yf * (
        wf.view(*([1] * (len(orig_shape) - 1)), G) if wf.numel() == G and H != G else wf
    )
    if zf is not None and norm_before_gate:
        gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
        yf = yf * gate
    res = yf.to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res
