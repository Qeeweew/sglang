"""Qwen4 runtime selection and portable fallbacks."""

from __future__ import annotations

import torch


def ple_short_conv(
    conv_input: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    single_token: bool = False,
) -> torch.Tensor:
    if conv_input.device.type == "npu" and conv_input.dtype == torch.bfloat16:
        from sglang.kernels.ops.mamba.ascend_short_conv import (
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
    from sglang.kernels.ops.layernorm.ascend_grouped import (
        grouped_gemma_rmsnorm as _native_grouped_norm,
    )

    return _native_grouped_norm(x, weight, group_size, eps)
