"""Strided causal convolution for decode, verify and prefill."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def gdn_causal_conv1d(
    x: torch.Tensor,
    weight_t: torch.Tensor,
    conv_states: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    activation_mode: int = 1,
    pad_slot_id: int = -1,
    run_mode: int = 1,
) -> torch.Tensor:
    """Graph-safe causal_conv1d accepting contiguous OR row-strided x[:, :C]."""
    del num_accepted_tokens
    if x.dim() == 3:
        x_in = x.reshape(-1, x.shape[-1])
    else:
        x_in = x
    # Keep zero-copy strided view if row-major with unit inner stride!
    if not (x_in.stride(1) == 1 and x_in.stride(0) >= x_in.shape[1]):
        x_in = x_in.contiguous()
    w_c = weight_t.contiguous()
    b_c = bias.contiguous() if bias is not None else None
    assert cache_indices is not None
    c_idx = cache_indices.to(torch.int32).contiguous()
    qsl_c = (
        query_start_loc.to(torch.int32).contiguous()
        if query_start_loc is not None
        else None
    )
    h_init_c = (
        has_initial_state.to(torch.bool).contiguous()
        if has_initial_state is not None
        else None
    )
    out = torch.empty(x_in.shape, dtype=x_in.dtype, device=x_in.device)
    if x_in.shape[0] > 0:
        _native_lib().qwen4_gdn_causal_conv1d(
            x_in,
            w_c,
            b_c,
            conv_states,
            qsl_c,
            c_idx,
            h_init_c,
            out,
            int(activation_mode),
            int(pad_slot_id),
            int(run_mode),
        )
    return out.reshape(x.shape) if x.dim() == 3 else out


gdn_causal_conv1d_update = gdn_causal_conv1d
