"""Ascend Torch-NPU norm operations."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_rms_norm(x, weight, eps)


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch_npu.npu_add_rms_norm(x, residual, weight, eps)


def gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_gemma_rms_norm(x, weight, eps)


def l1_norm(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    x_f = x.float()
    denom = x_f.sum(dim=-1, keepdim=True).clamp_min(eps)
    return (x_f / denom).to(x.dtype)


def l2norm_fwd(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x_f = x.float()
    rstd = torch.rsqrt((x_f * x_f).sum(dim=-1, keepdim=True) + eps)
    return (x_f * rstd).to(x.dtype)


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_dtype = x.dtype
    orig_shape = x.shape
    x_g = x.reshape(-1, orig_shape[-1] // group_size, group_size)
    w_g = weight.reshape(orig_shape[-1] // group_size, group_size)
    if x_g.shape[1] == 1:
        out = torch_npu.npu_gemma_rms_norm(
            x_g.reshape(-1, group_size), w_g.reshape(group_size), eps
        )[0]
        return out.reshape(orig_shape)
    x_f = x_g.float()
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (x_f * rstd) * (1.0 + w_g.float().unsqueeze(0))
    return out.to(orig_dtype).reshape(orig_shape)


def split_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    sin: torch.Tensor,
    cos: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float = 1e-6,
    q_weight: Optional[torch.Tensor] = None,
    k_weight: Optional[torch.Tensor] = None,
    q_bias: Optional[torch.Tensor] = None,
    k_bias: Optional[torch.Tensor] = None,
    is_neox_style: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens = qkv.shape[0]
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(num_tokens, -1, head_dim)
    k = k.reshape(num_tokens, -1, head_dim)
    if q_weight is not None:
        q = torch_npu.npu_rms_norm(q, q_weight, eps)[0]
        if q_bias is not None:
            q = q + q_bias
    if k_weight is not None:
        k = torch_npu.npu_rms_norm(k, k_weight, eps)[0]
        if k_bias is not None:
            k = k + k_bias
    rotary_mode = "half" if is_neox_style else "interleave"
    cos_ = cos.reshape(num_tokens, 1, -1) if cos.ndim == 2 else cos
    sin_ = sin.reshape(num_tokens, 1, -1) if sin.ndim == 2 else sin
    q = torch_npu.npu_rotary_mul(q, cos_, sin_, rotary_mode=rotary_mode)
    k = torch_npu.npu_rotary_mul(k, cos_, sin_, rotary_mode=rotary_mode)
    return (
        q.reshape(num_tokens, q_size),
        k.reshape(num_tokens, kv_size),
        v.contiguous(),
    )


def layer_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    eps: float,
    z: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = False,
    activation: str = "swish",
    **kwargs,
):
    """Gated RMSNorm / LayerNorm (bare Ascend C fast path + exact fallback)."""
    del kwargs
    orig_dtype = x.dtype
    n_dim = x.shape[-1]
    g_dim = n_dim if (group_size is None or group_size <= 0) else int(group_size)
    if (
        is_rms_norm
        and bias is None
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and (z is None or z.dtype == torch.bfloat16)
        and n_dim % g_dim == 0
        and g_dim in (64, 128, 192, 256)
        and weight.numel() in (g_dim, n_dim)
        and activation in ("swish", "silu", "sigmoid")
    ):
        from sglang.kernels.ops.layernorm.ascend_gated import (
            gdn_gated_rmsnorm as _native_gdn_gated_rmsnorm,
        )

        y = _native_gdn_gated_rmsnorm(
            x,
            weight,
            z=z,
            group_size=g_dim,
            activation=activation,
            norm_before_gate=norm_before_gate,
            eps=eps,
            out=out,
        )
        return y, None, None
    x_f = x.float()
    if z is not None:
        z_f = z.float()
        if z_f.ndim == 3 and x_f.ndim == 2:
            z_f = z_f.reshape(x_f.shape)
        if activation in ("swish", "silu"):
            gate = torch.nn.functional.silu(z_f)
        elif activation == "sigmoid":
            gate = torch.sigmoid(z_f)
        else:
            raise ValueError(f"Unsupported activation: {activation}")
    else:
        gate = None

    if gate is not None and not norm_before_gate:
        x_f = x_f * gate

    N = x_f.shape[-1]
    g = N if (group_size is None or group_size <= 0) else group_size
    num_groups = N // g
    x_g = x_f.reshape(-1, num_groups, g)
    if is_rms_norm:
        mean = None
        var = x_g.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = x_g * rstd
    else:
        mean = x_g.mean(dim=-1, keepdim=True)
        xc = x_g - mean
        var = xc.pow(2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = xc * rstd
    y = y.reshape(x_f.shape) * weight.float()
    if bias is not None:
        y = y + bias.float()
    if gate is not None and norm_before_gate:
        y = y * gate
    y = y.to(orig_dtype)
    if out is not None:
        out.copy_(y)
        y = out
    return (
        y,
        None if mean is None else mean.squeeze(-1),
        rstd.squeeze(-1),
    )
