"""Two-kernel Ascend GDN prefill with optional caller-owned workspace."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib

from .common import _as_row_major_2d

_CHUNK_WS_CORE_BYTES = 208 * 1024  # ScanOutPlan, including the H/dS handoff


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def chunk_workspace_bytes(total_chunks: int, hv: int, cube_cores: int = 32) -> int:
    """Bytes for the shared per-group scratch and intermediate chunk panels."""
    nt_hv = total_chunks * hv
    sz_core = cube_cores * _CHUNK_WS_CORE_BYTES
    sz_mat = _align_up(nt_hv * 64 * 128 * 2, 512)
    sz_decay = _align_up(nt_hv * 8 * 4, 512)  # last FP32 block of each head
    sz_p = nt_hv * 64 * 64 * 2
    needed = sz_core + 4 * sz_mat + sz_p + sz_decay
    return needed


def gdn_prepare_chunk_indices(
    cu_seqlens: torch.Tensor, chunk_size: int = 64
) -> torch.Tensor:
    """Build [NT, 2] int32 (seq_id, local_chunk_id) table for varlen chunk prefill."""
    lengths = cu_seqlens[1:] - cu_seqlens[:-1]
    counts = ((lengths + chunk_size - 1) // chunk_size).clamp_min(0).int()
    # The repeats-only overload falls back to CPU on Ascend. Explicit IDs
    # also preserve sequence numbers across zero-length requests.
    seq_ids = torch.arange(counts.numel(), device=counts.device, dtype=torch.int32)
    seq = torch.repeat_interleave(seq_ids, counts, dim=0)
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    rows = torch.arange(seq.numel(), device=seq.device, dtype=torch.int32)
    return torch.stack((seq, rows - starts.index_select(0, seq)), dim=1)


def gdn_fused_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    apply_sigmoid: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lightweight PyTorch gating helper for callers outside fused recurrent/chunk paths."""
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float()) if apply_sigmoid else b.float()
    return g, beta


def _chunk_heads(x: torch.Tensor) -> torch.Tensor:
    """Keep convolution views when the row gap fits the DMA descriptor."""
    if (
        x.stride(2) == 1
        and x.stride(1) == 128
        and x.stride(0) >= x.shape[1] * 128
        and x.stride(0) % 16 == 0
        and x.stride(0) // 16 - 8 <= 65535
    ):
        return x
    # contiguous() may keep an arbitrary pitch for a size-one dimension.
    return x.clone(memory_format=torch.contiguous_format)


def gdn_chunk_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g_or_a: torch.Tensor,
    beta_or_b: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    final_state: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    chunk_state: Optional[torch.Tensor] = None,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    workspace: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """1C2V GDN prefill with a per-forward chunk table.

    Prepare and scan/output share a workspace. Optional snapshots are written
    directly to the caller's H table, including the initial state of each chunk.
    Supports both fused gating (A_log + dt_bias provided) and precomputed (g, beta),
    as well as in-place state pool updates (initial_state is final_state + state_indices).
    """
    squeeze_batch = q.dim() == 4
    q_3d = _chunk_heads(q[0] if squeeze_batch else q)
    k_3d = _chunk_heads(k[0] if squeeze_batch else k)
    v_3d = _chunk_heads(v[0] if squeeze_batch else v)
    T, hk, dk = q_3d.shape
    hv, dv = v_3d.shape[1], v_3d.shape[2]
    assert dk == 128 and dv == 128, (
        f"GDN chunk prefill requires dk=dv=128, got {dk}/{dv}"
    )
    if scale is None:
        scale = 1.0 / math.sqrt(dk)

    ga_2d = _as_row_major_2d(g_or_a, T, hv)
    bb_2d = _as_row_major_2d(beta_or_b, T, hv)
    if A_log is not None:
        assert dt_bias is not None
        if ga_2d.dtype != bb_2d.dtype:
            ga_2d, bb_2d = ga_2d.float(), bb_2d.float()
        a_log_in = A_log.float().contiguous()
        dt_in = dt_bias.contiguous()
        if dt_in.dtype not in (torch.bfloat16, torch.float32):
            dt_in = dt_in.float()
    else:
        if ga_2d.dtype != torch.float32:
            ga_2d = ga_2d.float().contiguous()
        if bb_2d.dtype != torch.float32:
            bb_2d = bb_2d.float().contiguous()
        a_log_in, dt_in = None, None

    qsl_i32 = cu_seqlens.to(torch.int32).contiguous()
    bs = int(qsl_i32.shape[0]) - 1
    cidx_i32 = (
        chunk_indices.to(torch.int32).contiguous()
        if chunk_indices is not None
        else gdn_prepare_chunk_indices(qsl_i32, 64)
    )
    total_chunks = int(cidx_i32.shape[0])
    # Preserve the optional offsets argument. The scan derives offsets from qsl.
    coff_i32 = (
        chunk_offsets.to(torch.int32).contiguous()
        if chunk_offsets is not None
        else qsl_i32
    )

    if final_state is None:
        if state_indices is not None and initial_state is not None:
            final_state = initial_state
        else:
            st_dtype = (
                initial_state.dtype if initial_state is not None else torch.float32
            )
            final_state = torch.empty(
                (bs, hv, dv, dk), dtype=st_dtype, device=q_3d.device
            )
    sidx_i32 = (
        state_indices.to(torch.int32).contiguous()
        if state_indices is not None
        else None
    )

    out_3d = torch.empty((T, hv, dv), dtype=torch.bfloat16, device=q_3d.device)
    if T > 0 and total_chunks > 0:
        ws = workspace
        if ws is None:
            ws = torch.empty(
                chunk_workspace_bytes(total_chunks, hv),
                dtype=torch.uint8,
                device=q_3d.device,
            )
        _native_lib().qwen4_gdn_chunk_prefill(
            q_3d,
            k_3d,
            v_3d,
            ga_2d,
            bb_2d,
            a_log_in,
            dt_in,
            initial_state,
            final_state,
            sidx_i32,
            chunk_state,
            qsl_i32,
            cidx_i32,
            coff_i32,
            out_3d,
            ws,
            float(scale),
            bool(use_qk_l2norm),
        )
    out = out_3d.unsqueeze(0) if squeeze_batch else out_3d
    return out, final_state, chunk_state


def gdn_chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = True,
    inplace_update: bool = True,
    chunk_indices: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    chunk_state: Optional[torch.Tensor] = None,
    **kwargs,
):
    del kwargs
    if cu_seqlens is None:
        T = q.shape[1] if q.dim() == 4 else q.shape[0]
        cu_seqlens = torch.tensor([0, T], dtype=torch.int32, device=q.device)
    final_s = (
        initial_state
        if (inplace_update and initial_state_indices is not None)
        else None
    )
    out, final_s, h = gdn_chunk_prefill(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        initial_state=initial_state,
        final_state=final_s,
        state_indices=initial_state_indices,
        chunk_state=chunk_state,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
    )
    return out, final_s, h
