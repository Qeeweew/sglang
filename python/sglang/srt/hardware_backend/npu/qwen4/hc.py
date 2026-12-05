"""Ascend 910B bare Ascend C HyperConnection operators for Qwen4 (no sgl_kernel_npu)."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F

# Per-(device_idx, key) reusable L2-hot workspaces (~6 MiB), Graph-safe.
_WORKSPACES: Dict[Tuple[int, str], torch.Tensor] = {}

_HC_MIX_FUSED_MAX_M = 64
_HC_MIX_UP_LARGE_MIN_M = 257
_HC_COMBINE_1C2V_MIN_M = 65


def _hc_combine_1c2v_supported(hc_count: int, hidden_size: int) -> bool:
    if not (1 <= hc_count <= 8 and 64 <= hidden_size <= 2560 and hidden_size % 64 == 0):
        return False
    k = hc_count * hidden_size
    if k > 12800:
        return False
    k_bf = ((k * 2 + 511) // 512) * 512
    d_bf = ((hidden_size * 2 + 511) // 512) * 512
    pair_b = 2 if hc_count >= 2 else 1
    pair_bf = ((pair_b * hidden_size * 2 + 511) // 512) * 512
    d_f32 = ((hidden_size * 4 + 511) // 512) * 512
    gate_b = 2048
    vb0_b = max(d_f32, gate_b)
    if (((2 * k_bf + 2 * d_bf + 511) // 512) * 512) + gate_b > 65536:
        return False
    va_end = 65536 + d_f32 + (d_f32 if pair_b == 2 else 0)
    nw_f = ((va_end + 255) // 256) * 256
    if (nw_f & 511) != 256:
        nw_f += 256
    k_f32 = ((k * 4 + 511) // 512) * 512
    if nw_f + k_f32 > 131072:
        nw_bf = ((nw_f + d_f32 + 511) // 512) * 512
        if nw_bf + k_bf > 131072:
            return False
    bo_f = 131072 + 256
    vb0 = ((bo_f + d_f32 + 511) // 512) * 512
    vb1 = ((vb0 + vb0_b + 511) // 512) * 512
    st = ((vb1 + (d_f32 if pair_b == 2 else 0) + 511) // 512) * 512
    on = ((st + 768 + 255) // 256) * 256
    if (on & 511) != 256:
        on += 256
    tw = ((on + 256 + 255) // 256) * 256
    if (tw & 511) != 256:
        tw += 256
    r0 = ((tw + 256 + 511) // 512) * 512
    n0 = ((r0 + pair_bf + 511) // 512) * 512
    n1 = ((n0 + pair_bf + 511) // 512) * 512
    return (n1 + pair_bf) <= 196352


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
        # Allocate generous 9 MiB minimum so Graph capture never reallocates across M.
        alloc_bytes = max(min_bytes, 9 * 1024 * 1024)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        _WORKSPACES[key] = buf
    return buf


def hc_combine(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Bare Ascend C HyperConnection combine (without fused RMSNorm)."""
    bo = block_output.contiguous()
    hi = hyper_input.contiguous()
    hn = hyper_input_normed.contiguous()
    iw = inject_weight.contiguous()
    out_residual = torch.empty_like(hi)
    m = bo.shape[0]
    hc = int(hc_count)
    d = int(hidden_size)
    if m > 0:
        if m >= _HC_COMBINE_1C2V_MIN_M and _hc_combine_1c2v_supported(hc, d):
            ws = _get_workspace(bo.device, "hc_combine", 64 * _odd_16k(2 * 64 * 16 * 4))
            _native_lib().qwen4_hc_combine_norm_1c2v(
                bo, hi, hn, iw, None, out_residual, None, ws, hc, d, 0.0
            )
        else:
            _native_lib().qwen4_hc_combine_norm(
                bo, hi, hn, iw, None, out_residual, None, hc, d, 0.0
            )
    return out_residual


def hc_combine_and_norm(
    block_output: torch.Tensor,
    hyper_input: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bare Ascend C fused HyperConnection combine + GroupedGemmaRMSNorm.

    Normalizes the exact BF16-rounded combined residual to match standalone
    ``combine`` followed by ``GroupedGemmaRMSNorm``.
    """
    bo = block_output.contiguous()
    hi = hyper_input.contiguous()
    hn = hyper_input_normed.contiguous()
    iw = inject_weight.contiguous()
    nw = norm_weight.contiguous()
    out_residual = torch.empty_like(hi)
    out_normed = torch.empty_like(hi)
    m = bo.shape[0]
    hc = int(hc_count)
    d = int(hidden_size)
    if m > 0:
        if m >= _HC_COMBINE_1C2V_MIN_M and _hc_combine_1c2v_supported(hc, d):
            ws = _get_workspace(bo.device, "hc_combine", 64 * _odd_16k(2 * 64 * 16 * 4))
            _native_lib().qwen4_hc_combine_norm_1c2v(
                bo, hi, hn, iw, nw, out_residual, out_normed, ws, hc, d, float(eps)
            )
        else:
            _native_lib().qwen4_hc_combine_norm(
                bo, hi, hn, iw, nw, out_residual, out_normed, hc, d, float(eps)
            )
    return out_residual, out_normed


def hc_mix_silu_div(down_out: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Bare Ascend C AIV elementwise silu(down_out / hc_count)."""
    x = down_out.contiguous()
    out = torch.empty_like(x)
    if x.numel() > 0:
        _native_lib().qwen4_hc_mix_silu_div(x, out, int(hc_count))
    return out


def hc_mix_epilogue(
    up_out: torch.Tensor,
    hyper_input_normed: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Bare Ascend C AIV mean_hc(sigmoid(up_out) * hyper_input_normed)."""
    u = up_out.contiguous()
    hn = hyper_input_normed.contiguous()
    out = torch.empty((u.shape[0], int(hidden_size)), dtype=u.dtype, device=u.device)
    if u.shape[0] > 0:
        _native_lib().qwen4_hc_mix_epilogue(u, hn, out, int(hc_count), int(hidden_size))
    return out


def hc_mix(
    hyper_input_normed: torch.Tensor,
    weight_down: torch.Tensor,
    weight_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Bare Ascend C HyperConnection mix (2-stage 1C2V for M <= 64, AIV epilogue for large M)."""
    hn = hyper_input_normed.contiguous()
    wd = weight_down.contiguous()
    wu = weight_up.contiguous()
    m = hn.shape[0]
    hc = int(hc_count)
    d = int(hidden_size)
    r = wd.shape[0]

    if m == 0:
        return torch.empty((0, d), dtype=hn.dtype, device=hn.device)

    use_1c2v = (
        m <= _HC_MIX_FUSED_MAX_M
        and 1 <= hc <= 8
        and 64 <= d <= 4096
        and d % 64 == 0
        and hc * d <= 65535
        and 16 <= r <= 512
        and r % 16 == 0
    )
    if use_1c2v:
        dtile = 128 if (d >= 128 and d % 128 == 0) else 64
        batch_b = min(hc, 4)
        ws_z = _odd_16k(64 * 512 * 2)
        ws_per_core = _odd_16k(max(2 * 64 * 16 * 4, 2 * batch_b * 64 * dtile * 4))
        ws = _get_workspace(hn.device, "hc_mix", ws_z + 32 * ws_per_core)
        out = torch.empty((m, d), dtype=hn.dtype, device=hn.device)
        _native_lib().qwen4_hc_mix_fused(hn, wd, wu, out, ws, hc, d)
        return out

    down_out = F.linear(hn, wd).contiguous()
    z = torch.empty_like(down_out)
    lib = _native_lib()
    lib.qwen4_hc_mix_silu_div(down_out, z, hc)
    use_up_large = (
        m >= _HC_MIX_UP_LARGE_MIN_M
        and 1 <= hc <= 8
        and 256 <= d <= 4096
        and d % 256 == 0
        and 16 <= r <= 512
        and r % 16 == 0
    )
    if use_up_large:
        pair_b = 2 if hc >= 2 else 1
        ws_per_core = _odd_16k(2 * pair_b * 64 * 256 * 4)
        ws = _get_workspace(hn.device, "hc_mix", 32 * ws_per_core)
        out = torch.empty((m, d), dtype=hn.dtype, device=hn.device)
        lib.qwen4_hc_mix_up_large(z, wu, hn, out, ws, hc, d)
        return out
    up_out = F.linear(z, wu).contiguous()
    out = torch.empty((m, d), dtype=hn.dtype, device=hn.device)
    lib.qwen4_hc_mix_epilogue(up_out, hn, out, hc, d)
    return out


__all__ = [
    "hc_combine",
    "hc_combine_and_norm",
    "hc_mix",
    "hc_mix_silu_div",
    "hc_mix_epilogue",
]
