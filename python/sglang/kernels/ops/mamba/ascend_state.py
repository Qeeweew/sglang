"""Mamba state movement, tracking and rollback on Ascend."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib


def _as_idx_1d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.int32, torch.int64):
        return t if t.is_contiguous() else t.contiguous()
    return t.to(torch.int64).contiguous()


def gdn_move_intermediate_cache(
    ssm_states: torch.Tensor,
    intermediate_state_cache: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: Optional[torch.Tensor],
    step_indices: torch.Tensor,
    h_block_size: Optional[int] = None,
) -> None:
    del h_block_size
    if dst_indices.numel() == 0:
        return
    dst_in = ssm_states.unsqueeze(-1) if ssm_states.dim() == 2 else ssm_states
    src_in = (
        intermediate_state_cache.unsqueeze(-1)
        if intermediate_state_cache.dim() == 3
        else intermediate_state_cache
    )
    _native_lib().qwen4_gdn_move_intermediate_cache(
        dst_in,
        src_in,
        _as_idx_1d(dst_indices),
        _as_idx_1d(src_indices) if src_indices is not None else None,
        _as_idx_1d(step_indices),
    )


def gdn_copy_slots(
    state: torch.Tensor,
    dst_indices: torch.Tensor,
    src_indices: torch.Tensor,
    step_indices: torch.Tensor,
) -> None:
    if dst_indices.numel() == 0:
        return
    _native_lib().qwen4_gdn_copy_slots(
        state,
        _as_idx_1d(dst_indices),
        _as_idx_1d(src_indices),
        _as_idx_1d(step_indices),
    )


def gdn_conv_state_rollback(
    conv_states: torch.Tensor,
    slot_indices: torch.Tensor,
    last_steps: torch.Tensor,
    draft_token_num: int,
) -> None:
    if slot_indices.numel() == 0:
        return
    _native_lib().qwen4_gdn_conv_state_rollback(
        conv_states,
        _as_idx_1d(slot_indices),
        _as_idx_1d(last_steps),
        int(draft_token_num),
    )


def gdn_track_mamba_state(
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    mamba_track_mask: torch.Tensor,
    mamba_track_indices: torch.Tensor,
    batch_size: int,
    *,
    all_layers: bool = False,
    check_freed_slots: bool = False,
) -> None:
    """Bare Ascend C decode/all-layers Mamba conv+SSM state tracking (zero Triton)."""
    if batch_size <= 0:
        return
    mask_in = (
        mamba_track_mask
        if mamba_track_mask.is_contiguous()
        else mamba_track_mask.contiguous()
    )
    if mask_in.dtype not in (torch.bool, torch.uint8, torch.int32, torch.int64):
        mask_in = mask_in.to(torch.bool).contiguous()
    _native_lib().qwen4_gdn_track_mamba_state(
        conv_states,
        ssm_states,
        _as_idx_1d(cache_indices),
        mask_in,
        _as_idx_1d(mamba_track_indices),
        int(batch_size),
        bool(all_layers),
        bool(check_freed_slots),
    )


def gdn_commit_track_indices(
    accept_index: Optional[torch.Tensor],
    accept_lens: torch.Tensor,
    seq_lens: Optional[torch.Tensor],
    draft_token_num: int,
    mamba_track_interval: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Bare Ascend C verify-commit index calculation (zero Triton)."""
    al_in = _as_idx_1d(accept_lens)
    bs = int(al_in.shape[0])
    ai_in = None
    if accept_index is not None:
        ai_in = (
            accept_index if accept_index.is_contiguous() else accept_index.contiguous()
        )
        if ai_in.dtype not in (torch.int32, torch.int64):
            ai_in = ai_in.to(torch.int64).contiguous()
    seq_in = _as_idx_1d(seq_lens) if seq_lens is not None else None
    last_correct_out = torch.empty((bs,), dtype=torch.int64, device=al_in.device)
    track_steps_out = (
        torch.empty((bs,), dtype=torch.int64, device=al_in.device)
        if seq_in is not None
        else None
    )
    if bs > 0:
        _native_lib().qwen4_gdn_commit_track_indices(
            ai_in,
            al_in,
            seq_in,
            last_correct_out,
            track_steps_out,
            int(draft_token_num),
            int(mamba_track_interval),
        )
    return last_correct_out, track_steps_out
