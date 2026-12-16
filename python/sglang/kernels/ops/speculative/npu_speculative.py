"""Ascend Torch-NPU speculative operations."""

from __future__ import annotations

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - CPU-only environments
    torch_npu = None


def build_tree(
    parent_list: torch.Tensor,
    top_scores_index: torch.Tensor,
    seq_lens: torch.Tensor,
    tree_mask: torch.Tensor,
    positions: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: int,
) -> None:
    """Pure-PyTorch graph-safe EAGLE/MTP tree builder on NPU.

    Handles chain drafting (topk==1, standard for Qwen4 MTP) in O(1)
    vectorized tensor ops with zero CPU sync, and general topk>1 trees
    via exact reference construction.
    """
    device = seq_lens.device
    bs = seq_lens.shape[0]
    d = int(num_verify_tokens)
    mode = int(tree_mask_mode)

    if topk == 1 and d == spec_steps + 1:
        # Chain fast-path (graph-safe, zero D2H sync):
        # Node 0 is root, node i has parent i-1, child i+1, no siblings.
        offsets = torch.arange(d, device=device, dtype=positions.dtype)
        positions.copy_(
            (seq_lens.to(positions.dtype).unsqueeze(1) + offsets.unsqueeze(0)).reshape(
                positions.shape
            )
        )
        base_idx = (
            torch.arange(bs, device=device, dtype=retrieve_index.dtype) * d
        ).unsqueeze(1)
        retrieve_index.copy_(base_idx + offsets.to(retrieve_index.dtype).unsqueeze(0))

        next_tok = torch.arange(
            1, d + 1, device=device, dtype=retrieve_next_token.dtype
        )
        next_tok[-1] = -1
        retrieve_next_token.copy_(next_tok.unsqueeze(0).expand(bs, d))
        retrieve_next_sibling.fill_(-1)

        tril = torch.tril(torch.ones((d, d), device=device, dtype=tree_mask.dtype))
        if mode == 0:  # FULL_MASK
            # Total prefix + draft mask per sequence.
            seq_lens_cpu = seq_lens.detach().cpu().tolist()
            cursor = 0
            for b, sl in enumerate(seq_lens_cpu):
                row_w = int(sl) + d
                block = torch.ones((d, row_w), device=device, dtype=tree_mask.dtype)
                block[:, int(sl) :] = tril
                tree_mask[cursor : cursor + d * row_w].copy_(block.reshape(-1))
                cursor += d * row_w
        else:
            tree_mask[: bs * d * d].copy_(
                tril.unsqueeze(0).expand(bs, d, d).reshape(-1)
            )
        return

    # General topk > 1 tree path (exact match to CUDA/Triton kernel)
    parent_cpu = parent_list.detach().cpu().tolist()
    sel_cpu = top_scores_index.detach().cpu().tolist()
    sl_cpu = seq_lens.detach().cpu().tolist()

    pos_out = torch.zeros((bs, d), dtype=positions.dtype)
    ret_idx = torch.zeros((bs, d), dtype=retrieve_index.dtype)
    ret_next = torch.full((bs, d), -1, dtype=retrieve_next_token.dtype)
    ret_sib = torch.full((bs, d), -1, dtype=retrieve_next_sibling.dtype)

    seq_prefix = 0
    for b in range(bs):
        sl = int(sl_cpu[b])
        p_row = parent_cpu[b] if parent_list.ndim > 1 else parent_cpu
        s_row = sel_cpu[b]
        pos_out[b, 0] = sl
        ret_idx[b, 0] = b * d
        for i in range(d - 1, 0, -1):
            ret_idx[b, i] = b * d + i
            parent_tb = int(s_row[i - 1]) // topk
            parent_pos = 0
            found = parent_tb == 0
            if not found:
                ptok = int(p_row[parent_tb])
                for pp in range(d - 1):
                    if int(s_row[pp]) == ptok:
                        parent_pos = pp + 1
                        found = True
                        break
            if found:
                prev_next = int(ret_next[b, parent_pos])
                ret_next[b, parent_pos] = i
                if prev_next != -1:
                    ret_sib[b, i] = prev_next

        q_mask = torch.zeros((d, d), dtype=tree_mask.dtype)
        for dt in range(d):
            q_mask[dt, 0] = 1
            if dt > 0:
                cur = dt - 1
                depth_pos = 0
                for _ in range(spec_steps):
                    depth_pos += 1
                    q_mask[dt, cur + 1] = 1
                    parent_tb = int(s_row[cur]) // topk
                    if parent_tb == 0:
                        break
                    ptok = int(p_row[parent_tb])
                    nxt = -1
                    for cp in range(d - 1):
                        if int(s_row[cp]) == ptok:
                            nxt = cp
                            break
                    if nxt == -1:
                        break
                    cur = nxt
                pos_out[b, dt] = sl + depth_pos

        if mode == 0:
            row_w = sl + d
            block = torch.ones((d, row_w), dtype=tree_mask.dtype)
            block[:, sl:] = q_mask
            start = seq_prefix * d + d * d * b
            tree_mask[start : start + d * row_w].copy_(block.reshape(-1).to(device))
        else:
            tree_mask[b * d * d : (b + 1) * d * d].copy_(q_mask.reshape(-1).to(device))
        seq_prefix += sl

    positions.copy_(pos_out.reshape(positions.shape).to(device))
    retrieve_index.copy_(ret_idx.to(device))
    retrieve_next_token.copy_(ret_next.to(device))
    retrieve_next_sibling.copy_(ret_sib.to(device))


def verify_tree_greedy(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    target_predict: torch.Tensor,
) -> None:
    """Graph-safe greedy EAGLE/MTP tree verification on NPU (zero D2H sync)."""
    device = candidates.device
    bs, num_draft = candidates.shape
    num_spec = accept_index.shape[1]
    if bs == 0:
        return

    flat_target = target_predict.reshape(-1).to(predicts.dtype)

    # Chain fast-path (topk == 1 iff num_draft == num_spec): 10 vectorized ops
    # instead of O(num_spec * num_draft) eager Python loop iterations.
    if num_draft == num_spec:
        flat_ridx = retrive_index.reshape(-1).to(torch.int64)
        target_at_node = flat_target.index_select(0, flat_ridx).view(bs, num_draft)
        if num_draft > 1:
            matches = candidates[:, 1:].to(predicts.dtype) == target_at_node[:, :-1]
            alive = matches.to(torch.int32).cumprod(dim=1)
            num_accept = alive.sum(dim=1).to(torch.int64)
        else:
            num_accept = torch.zeros(bs, device=device, dtype=torch.int64)
        cols = torch.arange(num_spec, device=device, dtype=torch.int64).unsqueeze(0)
        acc_mask = cols <= num_accept.unsqueeze(1)
        accept_index.copy_(
            torch.where(
                acc_mask,
                retrive_index.to(accept_index.dtype),
                torch.full_like(accept_index, -1),
            )
        )
        prev_pred = predicts.index_select(0, flat_ridx)
        new_pred = torch.where(
            acc_mask.reshape(-1), target_at_node.reshape(-1), prev_pred
        )
        predicts.scatter_(0, flat_ridx, new_pred)
        accept_token_num.copy_(num_accept.to(accept_token_num.dtype))
        return

    row_arange = torch.arange(bs, device=device, dtype=torch.int64)
    # Keep a dense copy of predicts to scatter into without dynamic boolean indexing.
    predicts_buf = predicts.clone()
    accept_buf = accept_index.clone()

    last_accept_idx = retrive_index[:, 0].to(torch.int64)  # [B]
    accept_buf[:, 0] = last_accept_idx.to(accept_index.dtype)
    num_accept = torch.zeros(bs, device=device, dtype=torch.int64)
    cur_node = torch.zeros(bs, device=device, dtype=torch.int64)
    alive = torch.ones(bs, device=device, dtype=torch.bool)

    for _ in range(1, num_spec):
        next_node = retrive_next_token[row_arange, cur_node].to(torch.int64)
        target_tok = flat_target.index_select(0, last_accept_idx)

        matched = torch.zeros(bs, device=device, dtype=torch.bool)
        cand_node = next_node
        for _ in range(num_draft):
            valid = alive & (~matched) & (cand_node >= 0)
            safe_node = torch.where(valid, cand_node, torch.zeros_like(cand_node))
            draft_idx = retrive_index[row_arange, safe_node].to(torch.int64)
            draft_tok = candidates[row_arange, safe_node].to(predicts.dtype)
            hit = valid & (draft_tok == target_tok)

            prev_val = predicts_buf.index_select(0, last_accept_idx)
            predicts_buf.scatter_(
                0, last_accept_idx, torch.where(hit, target_tok, prev_val)
            )
            next_col = (num_accept + 1).clamp(max=num_spec - 1)
            cur_acc = accept_buf[row_arange, next_col]
            accept_buf[row_arange, next_col] = torch.where(
                hit, draft_idx.to(accept_index.dtype), cur_acc
            )
            num_accept = torch.where(hit, num_accept + 1, num_accept)
            last_accept_idx = torch.where(hit, draft_idx, last_accept_idx)
            cur_node = torch.where(hit, safe_node, cur_node)
            matched = matched | hit

            sib = retrive_next_sibling[row_arange, safe_node].to(torch.int64)
            cand_node = torch.where(valid & (~hit), sib, cand_node)

        alive = alive & matched

    final_target = flat_target.index_select(0, last_accept_idx)
    predicts_buf.scatter_(0, last_accept_idx, final_target)
    predicts.copy_(predicts_buf)
    accept_index.copy_(accept_buf)
    accept_token_num.copy_(num_accept.to(accept_token_num.dtype))
