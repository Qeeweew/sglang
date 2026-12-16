"""Block-Hadamard transform and per-token INT8 quantization on Ascend 910B."""

import torch


def h32_quant(x, interleaved, *, count=None, hadamard_size=32):
    from sglang.kernels.jit.ascend.runtime.native import (
        load_library,
    )

    rows, width = x.shape
    codes = x.new_empty((rows, width), dtype=torch.int8)
    scale = x.new_empty(rows, dtype=torch.float32)
    load_library().h32_quant(
        x.contiguous(), codes, scale, interleaved, count, int(hadamard_size)
    )
    return codes, scale
