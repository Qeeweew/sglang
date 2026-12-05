"""Speculative verify sampling ops, resolved once per platform.

A name is ``None`` where the platform has no kernel for it.
"""

import torch

from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip, is_musa, is_npu


def _sample_from_probs(probs: torch.Tensor, u: float) -> int:
    cdf = torch.cumsum(probs.float(), dim=-1)
    total = float(cdf[-1].item())
    if total <= 0.0:
        return int(torch.argmax(probs).item())
    idx = int(torch.searchsorted(cdf, torch.tensor(u * total, device=probs.device)).item())
    return min(max(idx, 0), probs.shape[-1] - 1)


def _torch_tree_speculative_sampling(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
    use_draft_probs: bool = False,
    block_verification: bool = False,
) -> None:
    """Pure-PyTorch speculative verify sampling for NPU (zero sgl_kernel_npu dependency)."""
    del deterministic, block_verification
    bs, num_draft = candidates.shape
    max_accept = accept_index.shape[1]
    if bs == 0:
        return

    # Chain fast-path (topk == 1, num_draft == max_accept): 100% device-only, zero D2H sync.
    if num_draft == max_accept:
        device = candidates.device
        if num_draft > 1:
            draft_tok = candidates[:, 1:].to(torch.int64).clamp(min=0).unsqueeze(-1)
            p_t = target_probs[:, :-1, :].gather(-1, draft_tok).squeeze(-1).float()
            u_step = uniform_samples[:, 1:].float()
            if use_draft_probs:
                p_d = draft_probs[:, :-1, :].gather(-1, draft_tok).squeeze(-1).float()
                ratio = torch.where(
                    p_d > 0.0,
                    (p_t / p_d.clamp_min(1e-12)).clamp_max(1.0),
                    (p_t > 0.0).to(torch.float32),
                )
                ok = u_step <= ratio
            else:
                prob_acc = torch.cumprod(p_t, dim=1)
                ok = (
                    (p_t >= threshold_single)
                    | (u_step <= p_t)
                    | (prob_acc >= threshold_acc)
                )
            alive = ok.to(torch.int32).cumprod(dim=1)
            acc_count = alive.sum(dim=1).to(torch.int64)
        else:
            acc_count = torch.zeros((bs,), dtype=torch.int64, device=device)

        cols = torch.arange(num_draft, device=device, dtype=torch.int64).unsqueeze(0)
        acc_mask = cols <= acc_count.unsqueeze(1)
        accept_index.copy_(
            torch.where(
                acc_mask,
                retrive_index.to(accept_index.dtype),
                torch.full_like(accept_index, -1),
            )
        )
        accept_token_num.copy_(acc_count.to(accept_token_num.dtype))

        batch_idx = torch.arange(bs, device=device, dtype=torch.int64)
        flat_sel = batch_idx * num_draft + acc_count
        p_final = (
            target_probs.reshape(bs * num_draft, -1).index_select(0, flat_sel).float()
        )
        if use_draft_probs:
            has_child = (acc_count < (num_draft - 1)).unsqueeze(1)
            d_final = (
                draft_probs.reshape(bs * num_draft, -1)
                .index_select(0, flat_sel)
                .float()
            )
            p_final = torch.where(
                has_child,
                (p_final - d_final).clamp_min(0.0),
                p_final,
            )
        if device.type == "npu":
            from sglang.srt.hardware_backend.npu.qwen4.sampling import (
                npu_sample_from_probs,
            )

            bonus_tok = npu_sample_from_probs(
                p_final, uniform_samples_for_final_sampling
            ).to(torch.int64)
        else:
            cdf = torch.cumsum(p_final, dim=-1)
            total = cdf[:, -1:]
            thresh = uniform_samples_for_final_sampling.float().unsqueeze(1) * total
            sampled = (cdf >= thresh).to(torch.int32).argmax(dim=-1)
            fallback = p_final.argmax(dim=-1)
            bonus_tok = torch.where(total.squeeze(-1) > 0.0, sampled, fallback)

        next_cand = (
            torch.cat(
                [candidates[:, 1:].to(torch.int64), bonus_tok.unsqueeze(1)], dim=1
            )
            if num_draft > 1
            else bonus_tok.unsqueeze(1)
        )
        vals = torch.where(
            cols == acc_count.unsqueeze(1), bonus_tok.unsqueeze(1), next_cand
        ).to(predicts.dtype)
        flat_ridx = retrive_index.reshape(-1).to(torch.int64)
        prev_pred = predicts.index_select(0, flat_ridx)
        new_pred = torch.where(acc_mask.reshape(-1), vals.reshape(-1), prev_pred)
        predicts.scatter_(0, flat_ridx, new_pred)
        return

    cand_cpu = candidates.to("cpu", dtype=torch.int64)
    ridx_cpu = retrive_index.to("cpu", dtype=torch.int64)
    next_tok_cpu = retrive_next_token.to("cpu", dtype=torch.int64)
    next_sib_cpu = retrive_next_sibling.to("cpu", dtype=torch.int64)
    u_cpu = uniform_samples.to("cpu", dtype=torch.float32)
    u_final_cpu = uniform_samples_for_final_sampling.to("cpu", dtype=torch.float32)

    acc_idx_out = torch.full((bs, max_accept), -1, dtype=accept_index.dtype)
    acc_num_out = torch.zeros((bs,), dtype=accept_token_num.dtype)
    pred_updates = []

    for b in range(bs):
        cur = 0
        acc_count = 0
        acc_idx_out[b, 0] = int(ridx_cpu[b, 0].item())
        prob_acc = 1.0
        while True:
            child = int(next_tok_cpu[b, cur].item())
            if child < 0:
                break
            accepted_child = -1
            p_cur = target_probs[b, cur]
            while child >= 0:
                tok = int(cand_cpu[b, child].item())
                p_t = float(p_cur[tok].item())
                if use_draft_probs:
                    p_d = float(draft_probs[b, cur, tok].item())
                    ratio = p_t / max(p_d, 1e-12) if p_d > 0.0 else (1.0 if p_t > 0.0 else 0.0)
                    ok = float(u_cpu[b, child].item()) <= min(1.0, ratio)
                else:
                    coin = float(u_cpu[b, child].item())
                    ok = (p_t >= threshold_single) or (coin <= p_t) or (
                        prob_acc * p_t >= threshold_acc
                    )
                if ok:
                    accepted_child = child
                    prob_acc *= p_t
                    break
                child = int(next_sib_cpu[b, child].item())
            if accepted_child < 0:
                break
            tok_acc = int(cand_cpu[b, accepted_child].item())
            pred_updates.append((int(ridx_cpu[b, cur].item()), tok_acc))
            acc_count += 1
            if acc_count < max_accept:
                acc_idx_out[b, acc_count] = int(ridx_cpu[b, accepted_child].item())
            cur = accepted_child

        # Sample bonus/corrected token from residual (or target) distribution at final node `cur`.
        p_final = target_probs[b, cur].float()
        if use_draft_probs and int(next_tok_cpu[b, cur].item()) >= 0:
            p_final = (p_final - draft_probs[b, cur].float()).clamp_min(0.0)
        bonus_tok = _sample_from_probs(p_final, float(u_final_cpu[b].item()))
        pred_updates.append((int(ridx_cpu[b, cur].item()), bonus_tok))
        acc_num_out[b] = acc_count

    accept_index.copy_(acc_idx_out.to(accept_index.device))
    accept_token_num.copy_(acc_num_out.to(accept_token_num.device))
    if pred_updates:
        idxs = torch.tensor([p[0] for p in pred_updates], dtype=torch.int64, device=predicts.device)
        vals = torch.tensor([p[1] for p in pred_updates], dtype=predicts.dtype, device=predicts.device)
        predicts.index_copy_(0, idxs, vals)


def compact_chain_speculative_sampling_target_only(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
) -> None:
    """Device-only, NPU-Graph-safe target-only speculative verify on compact [bs, W, K] top-k support."""
    bs, num_draft = candidates.shape
    if bs == 0:
        return
    device = candidates.device
    if num_draft > 1:
        cand_next = candidates[:, 1:].to(topk_ids.dtype).unsqueeze(-1)
        zero = torch.zeros((), dtype=topk_probs.dtype, device=device)
        p_t = torch.where(
            topk_ids[:, :-1, :].eq(cand_next),
            topk_probs[:, :-1, :],
            zero,
        ).sum(dim=-1)
        u_step = uniform_samples[:, 1:].float()
        prob_acc = torch.cumprod(p_t, dim=1)
        ok = (
            (p_t >= threshold_single)
            | (u_step <= p_t)
            | (prob_acc >= threshold_acc)
        )
        alive = ok.to(torch.int32).cumprod(dim=1)
        acc_count = alive.sum(dim=1).to(torch.int64)
    else:
        acc_count = torch.zeros((bs,), dtype=torch.int64, device=device)

    cols = torch.arange(num_draft, device=device, dtype=torch.int64).unsqueeze(0)
    acc_mask = cols <= acc_count.unsqueeze(1)
    accept_index.copy_(
        torch.where(
            acc_mask,
            retrive_index.to(accept_index.dtype),
            torch.full_like(accept_index, -1),
        )
    )
    accept_token_num.copy_(acc_count.to(accept_token_num.dtype))

    batch_idx = torch.arange(bs, device=device, dtype=torch.int64)
    flat_sel = batch_idx * num_draft + acc_count
    f_ids = topk_ids.reshape(bs * num_draft, -1).index_select(0, flat_sel)
    f_probs = topk_probs.reshape(bs * num_draft, -1).index_select(0, flat_sel).float()
    cdf = torch.cumsum(f_probs, dim=-1)
    total = cdf[:, -1:]
    thresh = uniform_samples_for_final_sampling.float().unsqueeze(1) * total
    sampled_off = (cdf >= thresh).to(torch.int32).argmax(dim=-1)
    fallback_off = f_probs.argmax(dim=-1)
    off = torch.where(total.squeeze(-1) > 0.0, sampled_off, fallback_off).to(torch.int64)
    bonus_tok = f_ids.gather(1, off.unsqueeze(1)).squeeze(1).to(torch.int64)

    next_cand = (
        torch.cat(
            [candidates[:, 1:].to(torch.int64), bonus_tok.unsqueeze(1)], dim=1
        )
        if num_draft > 1
        else bonus_tok.unsqueeze(1)
    )
    vals = torch.where(
        cols == acc_count.unsqueeze(1), bonus_tok.unsqueeze(1), next_cand
    ).to(predicts.dtype)
    flat_ridx = retrive_index.reshape(-1).to(torch.int64)
    prev_pred = predicts.index_select(0, flat_ridx)
    new_pred = torch.where(acc_mask.reshape(-1), vals.reshape(-1), prev_pred)
    predicts.scatter_(0, flat_ridx, new_pred)


def _npu_tree_speculative_sampling_target_only(**kwargs) -> None:
    _torch_tree_speculative_sampling(use_draft_probs=False, **kwargs)


def _npu_chain_speculative_sampling(**kwargs) -> None:
    _torch_tree_speculative_sampling(use_draft_probs=True, **kwargs)


if is_npu():
    try:
        from sgl_kernel_npu.sample import (
            chain_speculative_sampling_triton,
            tree_speculative_sampling_target_only,
        )
    except ImportError:
        chain_speculative_sampling_triton = None
        tree_speculative_sampling_target_only = None
else:
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )

    if is_cuda():
        from sglang.kernels.ops.speculative.sampling import (
            tree_speculative_sampling_target_only,
        )
    elif is_hip() and is_gfx95_supported():
        # Triton port of the CUDA kernel above, same operands and results.
        from sglang.kernels.ops.speculative.target_only_sampling import (
            tree_speculative_sampling_target_only_triton,
        )

        tree_speculative_sampling_target_only = (
            tree_speculative_sampling_target_only_triton
        )
    elif is_musa():
        try:
            from sgl_kernel import tree_speculative_sampling_target_only
        except Exception:
            tree_speculative_sampling_target_only = None
    else:
        tree_speculative_sampling_target_only = None

__all__ = [
    "chain_speculative_sampling_triton",
    "compact_chain_speculative_sampling_target_only",
    "tree_speculative_sampling_target_only",
]
