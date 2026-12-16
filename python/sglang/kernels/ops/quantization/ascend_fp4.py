"""FP4 round-trip for QSA."""

from __future__ import annotations

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def qsa_fp4_fake_quant_kv(x: torch.Tensor) -> torch.Tensor:
    """Bare Ascend C AIV E4M3FN-block16 + E2M1 FP4 fake quant for compressed KV (Graph-safe)."""
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 16 != 0:
        raise ValueError(
            f"qsa_fp4_fake_quant_kv requires last dim divisible by 16, got shape {tuple(x.shape)}"
        )
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.numel() == 0:
        return out
    d = int(x_c.shape[-1])
    _native_lib().qwen4_qsa_fp4_fake_quant_kv(x_c.view(-1, d), out.view(-1, d))
    return out
