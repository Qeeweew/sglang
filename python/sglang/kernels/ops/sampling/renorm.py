"""Top-k / top-p probability renormalization, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_cuda, is_hip, is_musa, is_npu, is_xpu


def _torch_top_k_renorm_prob(
    probs: torch.Tensor, top_k: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch top-k probability renormalization (zero sgl_kernel_npu dependency)."""
    probs_f = probs.float()
    vocab = probs_f.shape[-1]
    if isinstance(top_k, int):
        k_val = max(1, min(top_k, vocab))
        if k_val >= vocab:
            return probs_f / probs_f.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        vals, _ = torch.topk(probs_f, k_val, dim=-1)
        thresh = vals[:, -1:]
    else:
        k_vec = top_k.to(device=probs_f.device, dtype=torch.int64).clamp(1, vocab)
        max_k = int(k_vec.max().item())
        if max_k >= vocab and bool((k_vec >= vocab).all().item()):
            return probs_f / probs_f.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        vals, _ = torch.topk(probs_f, max_k, dim=-1)
        thresh = vals.gather(1, (k_vec - 1).unsqueeze(1))
        thresh = torch.where((k_vec >= vocab).unsqueeze(1), torch.zeros_like(thresh), thresh)
    masked = torch.where(probs_f >= thresh, probs_f, torch.zeros_like(probs_f))
    return masked / masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _torch_top_p_renorm_prob(
    probs: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """Pure-PyTorch top-p probability renormalization (zero sgl_kernel_npu dependency)."""
    probs_f = probs.float()
    sorted_probs, sorted_idx = torch.sort(probs_f, dim=-1, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    p_col = (
        top_p.to(device=probs_f.device, dtype=torch.float32).reshape(-1, 1)
        if isinstance(top_p, torch.Tensor)
        else float(top_p)
    )
    remove = (cum - sorted_probs) > p_col
    remove[:, 0] = False
    sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
    out = torch.zeros_like(probs_f)
    out.scatter_(dim=-1, index=sorted_idx, src=sorted_probs)
    return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _npu_top_p_renorm_prob(
    probs: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """Native bare Ascend C top-p renormalization on NPU, with PyTorch fallback."""
    if probs.device.type == "npu" and probs.ndim == 2:
        from sglang.kernels.ops.sampling.ascend import npu_top_p_renorm_probs

        return npu_top_p_renorm_probs(probs, top_p)
    return _torch_top_p_renorm_prob(probs, top_p)


if is_cuda():
    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    top_k_renorm_prob = LazyImport("flashinfer.sampling", "top_k_renorm_probs")
    top_p_renorm_prob = LazyImport("flashinfer.sampling", "top_p_renorm_probs")
elif is_hip():
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton as top_k_renorm_prob,
    )
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_p_renorm_probs_triton as top_p_renorm_prob,
    )
elif is_npu():
    from sgl_kernel_npu.sample import top_k_renorm_prob, top_p_renorm_prob

    from sglang.kernels.arch.ascend import dsv41_enabled

    if dsv41_enabled():
        # The 910B cutoff keeps every token tied at the pivot probability.
        top_p_renorm_prob = _npu_top_p_renorm_prob
elif is_musa() or is_xpu():
    try:
        from sgl_kernel import top_k_renorm_prob, top_p_renorm_prob
    except Exception:
        top_k_renorm_prob = None
        top_p_renorm_prob = None
else:
    top_k_renorm_prob = None
    top_p_renorm_prob = None

__all__ = ["top_k_renorm_prob", "top_p_renorm_prob"]
