"""Ascend Torch-NPU attention operations."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def fused_infer_attention_score(*args, **kwargs):
    return torch_npu.npu_fused_infer_attention_score(*args, **kwargs)


def fused_infer_attention_score_v2(*args, **kwargs):
    return torch_npu.npu_fused_infer_attention_score_v2(*args, **kwargs)


def fused_infer_attention_score_out(*args, **kwargs):
    return torch.ops.npu.npu_fused_infer_attention_score.out(*args, **kwargs)


def fused_infer_attention_score_get_max_workspace(*args, **kwargs):
    return torch_npu._npu_fused_infer_attention_score_get_max_workspace(*args, **kwargs)


def paged_attention(*args, **kwargs):
    return torch_npu._npu_paged_attention(*args, **kwargs)


def paged_attention_mla(*args, **kwargs):
    return torch_npu._npu_paged_attention_mla(*args, **kwargs)


def attention_update(
    lse_list: Sequence[torch.Tensor],
    out_list: Sequence[torch.Tensor],
    update_type: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 LSE-weighted merge of partial attention outputs."""
    del update_type
    lses = torch.stack([t.float() for t in lse_list], dim=0)  # [W, ...]
    outs = torch.stack([t.float() for t in out_list], dim=0)  # [W, ..., D]
    global_lse = torch.logsumexp(lses, dim=0)
    weights = torch.exp(lses - global_lse.unsqueeze(0))
    weights = torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    merged = (outs * weights.unsqueeze(-1)).sum(dim=0)
    return merged.to(out_list[0].dtype), global_lse
