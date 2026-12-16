"""Ascend gate reductions and sigmoid products."""

from __future__ import annotations

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def ple_gate_reduce(
    key: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C Qwen4 PLE gate dot-reduction + signed-sqrt + sigmoid * value."""
    k_c = key.contiguous()
    q_c = query.contiguous()
    v_c = value.contiguous()
    out = torch.empty_like(k_c)
    if k_c.shape[0] > 0:
        _native_lib().qwen4_ple_gate_reduce(k_c, q_c, v_c, out)
    return out


def ple_gate_value(
    gate: torch.Tensor,
    value: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C Qwen4 PLE post-reduction gate signed-sqrt + sigmoid * value."""
    g_c = gate.contiguous()
    v_c = value.contiguous()
    out = torch.empty(
        (g_c.shape[0], g_c.shape[1], v_c.shape[1]),
        dtype=v_c.dtype,
        device=v_c.device,
    )
    if g_c.shape[0] > 0:
        _native_lib().qwen4_ple_gate_value(g_c, v_c, out)
    return out


def sigmoid_mul(
    attn_output: torch.Tensor,
    gate: torch.Tensor,
    *,
    inplace: bool = False,
    round_sigmoid: bool = False,
) -> torch.Tensor:
    """Bare Ascend C fused sigmoid(gate) * attn_output (flat, 2D, and 3D strided)."""
    if gate.ndim == 3 and attn_output.ndim == 2:
        num_tokens, num_heads, head_dim = gate.shape
        hidden_dim = num_heads * head_dim
        assert attn_output.shape == (num_tokens, hidden_dim)
        if gate.stride(2) != 1:
            gate = gate.contiguous()
        gate_stride_row = gate.stride(0)
        gate_stride_head = gate.stride(1)
    else:
        assert attn_output.shape == gate.shape, (
            "attn_output and gate must have the same shape"
        )
        head_dim = attn_output.shape[-1]
        num_heads = 1
        num_tokens = attn_output.numel() // head_dim if head_dim > 0 else 0
        if gate.ndim == 2:
            assert gate.stride(1) == 1, "a 2D gate must have inner stride 1"
            gate_stride_row = gate.stride(0)
        else:
            if not gate.is_contiguous():
                gate = gate.contiguous()
            gate_stride_row = head_dim
        gate_stride_head = head_dim

    if not attn_output.is_contiguous():
        if inplace:
            raise ValueError("inplace sigmoid_mul requires contiguous attn_output")
        attn_output = attn_output.contiguous()
    out = attn_output if inplace else torch.empty_like(attn_output)
    if num_tokens > 0 and num_heads > 0 and head_dim > 0:
        _native_lib().qwen4_sigmoid_mul(
            attn_output,
            gate,
            out,
            int(num_tokens),
            int(num_heads),
            int(head_dim),
            int(gate_stride_row),
            int(gate_stride_head),
            bool(round_sigmoid),
        )
    return out


def sigmoid_gate_mul_broadcast(
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C x * sigmoid(gate) where x is (N, D) and gate is (N, 1)."""
    x_c = x.contiguous()
    g_c = gate.contiguous()
    out = torch.empty_like(x_c)
    if x_c.shape[0] > 0 and x_c.shape[1] > 0:
        _native_lib().qwen4_sigmoid_gate_mul_broadcast(x_c, g_c, out)
    return out
