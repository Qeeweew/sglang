"""Ascend 910B bare Ascend C sampling operators (no sgl_kernel_npu)."""

from __future__ import annotations

from typing import Union

import torch


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library

    load_library()
    return torch.ops.dsv41


def npu_top_p_renorm_probs(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
) -> torch.Tensor:
    """Exact top-p probability renormalization on 910B AIV without full-vocab sort."""
    probs_f = probs.float().contiguous()
    if probs_f.ndim != 2:
        raise ValueError(f"npu_top_p_renorm_probs expects 2D [M, V], got {tuple(probs_f.shape)}")
    m, v = probs_f.shape
    if m == 0 or v == 0:
        return probs_f.clone()
    if isinstance(top_p, torch.Tensor):
        top_p_t = top_p.to(device=probs_f.device, dtype=torch.float32).reshape(-1)
        if top_p_t.numel() == 1 and m > 1:
            top_p_t = top_p_t.expand(m).contiguous()
        else:
            top_p_t = top_p_t.contiguous()
    else:
        top_p_t = torch.full((m,), float(top_p), device=probs_f.device, dtype=torch.float32)
    out = torch.empty_like(probs_f)
    _native_lib().qwen4_top_p_renorm_probs(probs_f, top_p_t, out)
    return out


def npu_sample_from_probs(
    probs: torch.Tensor,
    uniform: torch.Tensor,
) -> torch.Tensor:
    """Exact inverse-CDF multinomial sampling on 910B AIV (zero [bs, V] cumsum alloc)."""
    probs_f = probs.float().contiguous()
    if probs_f.ndim != 2:
        raise ValueError(f"npu_sample_from_probs expects 2D [bs, V], got {tuple(probs_f.shape)}")
    bs, v = probs_f.shape
    out = torch.empty((bs,), dtype=torch.int32, device=probs_f.device)
    if bs == 0 or v == 0:
        return out
    u_t = uniform.to(device=probs_f.device, dtype=torch.float32).reshape(bs).contiguous()
    _native_lib().qwen4_sample_from_probs(probs_f, u_t, out)
    return out


__all__ = ["npu_sample_from_probs", "npu_top_p_renorm_probs"]
