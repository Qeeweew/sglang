"""Streaming BF16 vocabulary projection for the opt-in Qwen4 NPU path."""

from threading import local
from typing import Optional

import torch
import torch_npu

_ready = local()


def try_lm_head(x: torch.Tensor, weight: torch.Tensor) -> Optional[torch.Tensor]:
    if not (
        x.device.type == "npu"
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and 0 < x.size(0) <= 64
        and 0 < x.size(1) <= 2048
        and x.size(1) % 512 == 0
        and weight.size(1) == x.size(1)
        and weight.size(0) <= 0x7FFFFFFF
        and weight.size(0) % 16 == 0
        # The bypass path is for streaming weights. Preserve L2 reuse when
        # the full projection fits the 910B3's 192 MiB cache.
        and weight.nbytes > 192 * 1024 * 1024
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.storage_offset() % 16 == weight.storage_offset() % 16 == 0
        and torch_npu.get_npu_format(x) in (0, 2)
        and torch_npu.get_npu_format(weight) in (0, 2)
        and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
    ):
        return None
    # The same JIT entry handles all row counts, including the MTP draft.
    # Keep a cold capture on the existing MatMul implementation.
    key = (x.device, x.size(1))
    warm = getattr(_ready, "key", None) == key
    if warm:
        op = _ready.op
    elif torch.npu.is_current_stream_capturing():
        return None
    else:
        from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
            load_library,
        )

        op = getattr(load_library(), "qwen4_lm_head", None)
        if op is None:
            return None

    out = x.new_empty((x.size(0), weight.size(0)))
    op(x, weight, out)
    if not warm:
        _ready.op = op
        _ready.key = key
    return out
