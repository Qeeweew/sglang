"""Block-Hadamard transform and per-token INT8 quantization on Ascend 910B."""

import torch


def h32_quant(x, interleaved, *, count=None, hadamard_size=32):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    rows, width = x.shape
    codes = x.new_empty((rows, width), dtype=torch.int8)
    scale = x.new_empty(rows, dtype=torch.float32)
    load_library().h32_quant(
        x.contiguous(), codes, scale, interleaved, count, int(hadamard_size)
    )
    return codes, scale


def swiglu_h32_quant(
    gate_up, limit=0.0, *, count=None, interleaved=True, hadamard_size=32
):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    rows, packed = gate_up.shape
    if packed % 2:
        raise ValueError(f"packed gate_up width must be even, got {packed}")
    width = packed // 2
    codes = gate_up.new_empty((rows, width), dtype=torch.int8)
    scale = gate_up.new_empty(rows, dtype=torch.float32)
    load_library().swiglu_h32_quant(
        gate_up.contiguous(),
        codes,
        scale,
        float(limit),
        count,
        bool(interleaved),
        int(hadamard_size),
    )
    return codes, scale
