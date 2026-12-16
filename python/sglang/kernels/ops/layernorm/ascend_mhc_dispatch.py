"""Lightweight 910B specialization guards shared by mHC calls."""

from functools import cache, wraps

import torch

from sglang.kernels.arch.ascend import dsv41_enabled as enabled


@cache
def operator():
    from sglang.kernels.ops.layernorm.ascend_mhc import MHC

    return MHC()


def adapt_head_collapse(original_head_collapse):
    if not enabled():
        return original_head_collapse

    @wraps(original_head_collapse)
    def head_collapse(x_flat, pre, hc, out_dtype):
        if (
            enabled()
            and x_flat.device.type == "npu"
            and (hc == 4)
            and (x_flat.ndim == 2)
            and (x_flat.shape[1] == 20480)
        ):
            if out_dtype != torch.bfloat16:
                raise ValueError("V4.1/910B mHC head output must be BF16")
            return operator().collapse(x_flat.contiguous(), pre.contiguous())
        return original_head_collapse(x_flat, pre, hc, out_dtype)

    return head_collapse


def adapt_broadcast(original_broadcast):
    if not enabled():
        return original_broadcast

    @wraps(original_broadcast)
    def broadcast(x, hc_mult):
        if (
            enabled()
            and x.device.type == "npu"
            and (hc_mult == 4)
            and (x.shape[-1] == 5120)
        ):
            return x.unsqueeze(1).expand(-1, hc_mult, -1).contiguous()
        return original_broadcast(x, hc_mult)

    return broadcast
