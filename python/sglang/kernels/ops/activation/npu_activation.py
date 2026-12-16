"""Ascend Torch-NPU activation operations."""

from __future__ import annotations

from threading import local
from typing import Tuple

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None

_shared_gate = local()
_shared_projection = local()


def swiglu(x: torch.Tensor) -> torch.Tensor:
    return torch_npu.npu_swiglu(x)


def geglu(
    x: torch.Tensor,
    dim: int = -1,
    approximate: int = 1,
    activate_left: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch_npu.npu_geglu(
        x, dim=dim, approximate=approximate, activate_left=activate_left
    )


def fast_gelu(x: torch.Tensor) -> torch.Tensor:
    return torch_npu.fast_gelu(x)


def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(gate)


def shared_gate_linear(x: torch.Tensor, layer: torch.nn.Linear) -> torch.Tensor:
    # Keep the entire dot in one Cube row fractal. Multi-fractal
    # MatMul may split K and round differently on the same inputs.
    # The two padded operands must fit completely in L0A and L0B.
    if not (
        type(layer) is torch.nn.Linear
        and layer.bias is None
        and "forward" not in vars(layer)
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and x.device.type == "npu"
        and not torch.is_autocast_enabled("npu")
        and x.ndim == 2
        and 0 < x.size(0) <= 16
        and 0 < x.size(1) <= 2048
        and x.size(1) % 16 == 0
        and layer.weight.shape == (1, x.size(1))
        and x.dtype == layer.weight.dtype == torch.bfloat16
        and x.device == layer.weight.device
        and x.is_contiguous()
        and layer.weight.is_contiguous()
        and x.storage_offset() % 16 == layer.weight.storage_offset() % 16 == 0
        and torch_npu.get_npu_format(x) in (0, 2)
        and torch_npu.get_npu_format(layer.weight) in (0, 2)
        and not (
            torch.is_grad_enabled() and (x.requires_grad or layer.weight.requires_grad)
        )
    ):
        return layer(x)
    if getattr(_shared_projection, "device", None) == x.device:
        return _shared_projection.op(x, layer.weight)
    # A cold capture must never trigger library loading or compilation.
    if not torch.npu.is_current_stream_capturing():
        from sglang.kernels.jit.ascend.runtime.native import (
            load_library,
        )

        op = getattr(load_library(), "qwen4_shared_gate_linear", None)
        if op is not None:
            out = op(x, layer.weight)
            _shared_projection.op = op
            _shared_projection.device = x.device
            return out
    return layer(x)


def fused_sigmoid_mul_broadcast(
    x: torch.Tensor, gate: torch.Tensor, *, qwen4_910b: bool = False
) -> torch.Tensor:
    if (
        qwen4_910b
        and x.device.type == "npu"
        and gate.device == x.device
        and x.dtype == gate.dtype == torch.bfloat16
        and x.ndim == 2
        and gate.shape == (x.size(0), 1)
        and x.numel()
        and x.is_contiguous()
        and gate.is_contiguous()
        and not (torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad))
    ):
        if getattr(_shared_gate, "device", None) == x.device:
            return _shared_gate.op(x, gate)
        # The normal warmup prepares a single shape-independent entry.
        # Never load a library or start a cold JIT during capture.
        if not torch.npu.is_current_stream_capturing():
            from sglang.kernels.jit.ascend.runtime.native import (
                load_library,
            )

            op = getattr(load_library(), "qwen4_shared_expert_gate", None)
            if op is not None:
                out = op(x, gate)
                _shared_gate.op = op
                _shared_gate.device = x.device
                return out
    return x * torch.sigmoid(gate)
