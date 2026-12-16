"""Bare Ascend C native GDN (Gated DeltaNet) operators for Qwen4 on 910B.

Unified operator surface (zero sgl_kernel_npu / Triton dependency):
- gdn_gated_rmsnorm: fused RMSNorm + sigmoid/swish gate
- gdn_causal_conv1d: decode/verify + varlen prefill (native strided mixed_qkvz read)
- gdn_recurrent: unified decode (W=1) & MTP verify (W=draft_len), always fused gating + L2Norm
- gdn_chunk_prefill: 1C2V WY prefill with fused gating and in-place state updates
- gdn_move_intermediate_cache / gdn_conv_state_rollback: MTP state commit & rollback
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_CHUNK_WS_CORE_BYTES = 208 * 1024  # ScanOutPlan, including the H/dS handoff
_CHUNK_WS_CACHE: dict[int, torch.Tensor] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def _get_chunk_workspace(
    device: torch.device,
    total_chunks: int,
    hv: int,
    cube_cores: int = 32,
) -> torch.Tensor:
    nt_hv = total_chunks * hv
    sz_core = cube_cores * _CHUNK_WS_CORE_BYTES
    sz_mat = _align_up(nt_hv * 64 * 128 * 2, 512)
    sz_decay = _align_up(nt_hv * 8 * 4, 512)  # last FP32 block of each head
    sz_p = nt_hv * 64 * 64 * 2
    needed = sz_core + 4 * sz_mat + sz_p + sz_decay
    dev_idx = device.index if device.index is not None else 0
    buf = _CHUNK_WS_CACHE.get(dev_idx)
    if buf is None or buf.device != device or buf.numel() < needed:
        alloc = max(needed, 16 * 1024 * 1024)
        buf = torch.empty((alloc,), dtype=torch.uint8, device=device)
        _CHUNK_WS_CACHE[dev_idx] = buf
    return buf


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


def _as_row_major_2d(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    if t.dim() == 2 and t.shape == (rows, cols) and t.stride(1) == 1 and t.stride(0) >= cols:
        return t
    if (
        t.dim() == 3
        and t.shape[0] == 1
        and t.shape[1] == rows
        and t.shape[2] == cols
        and t.stride(2) == 1
        and t.stride(1) >= cols
    ):
        return t[0]
    return t.reshape(rows, cols).contiguous()


def _as_idx_1d(t: torch.Tensor) -> torch.Tensor:
    if t.dtype in (torch.int32, torch.int64):
        return t if t.is_contiguous() else t.contiguous()
    return t.to(torch.int64).contiguous()


def gdn_gated_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: Optional[torch.Tensor],
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    activation: str = "swish",
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Gated RMSNorm matching Qwen4/Qwen3.5 RMSNormGated (zero-copy strided z)."""
    orig_shape = x.shape
    H = orig_shape[-1]
    G = H if group_size is None else int(group_size)
    act_mode = 0 if z is None else (2 if activation == "sigmoid" else 1)

    if (
        x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and (z is None or z.dtype == torch.bfloat16)
        and G % 64 == 0
        and G <= 512
        and H % G == 0
    ):
        w1d = weight if weight.is_contiguous() else weight.contiguous()
        x2d = x.reshape(-1, H)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        direct_out = (
            out is not None
            and out.is_contiguous()
            and out.shape == orig_shape
            and out.dtype == x.dtype
            and out.device == x.device
        )

        # Zero-copy 3D token-strided z [T, nv, dv] paired with 2D [T*nv, dv] or 3D [T, nv, dv] x.
        if (
            z is not None
            and z.dim() == 3
            and z.shape[2] == G
            and H == G
            and w1d.numel() == G
            and z.shape[0] * z.shape[1] == x2d.shape[0]
            and z.stride(2) == 1
            and z.stride(1) == G
            and z.stride(0) >= z.shape[1] * G
        ):
            T_tok, nv_tok = z.shape[0], z.shape[1]
            H_eff = nv_tok * G
            x_eff = x2d.view(T_tok, H_eff)
            z_eff = z.as_strided((T_tok, H_eff), (z.stride(0), 1), z.storage_offset())
            out_eff = (
                out.view(T_tok, H_eff)
                if direct_out
                else torch.empty((T_tok, H_eff), dtype=x.dtype, device=x.device)
            )
            if T_tok > 0 and nv_tok > 0:
                _native_lib().qwen4_gdn_gated_rmsnorm(
                    x_eff, w1d, z_eff, out_eff, G, act_mode, bool(norm_before_gate), float(eps)
                )
            if out is not None:
                if not direct_out:
                    out.copy_(out_eff.reshape(orig_shape))
                return out
            return out_eff.reshape(orig_shape)

        if z is None:
            z2d = None
        elif (
            z.dim() == 2
            and z.shape == x2d.shape
            and z.stride(1) == 1
            and z.stride(0) >= H
        ):
            z2d = z
        else:
            z2d = z.reshape(-1, H).contiguous()
        out2d = out.reshape(-1, H) if direct_out else torch.empty_like(x2d)
        if x2d.shape[0] > 0:
            _native_lib().qwen4_gdn_gated_rmsnorm(
                x2d, w1d, z2d, out2d, G, act_mode, bool(norm_before_gate), float(eps)
            )
        if out is not None:
            if not direct_out:
                out.copy_(out2d.reshape(orig_shape))
            return out
        return out2d.reshape(orig_shape)

    # Generic fallback for non-BF16 or unusual group sizes
    xf = x.float()
    wf = weight.float()
    zf = z.reshape(orig_shape).float() if (z is not None and z.shape != orig_shape) else (z.float() if z is not None else None)
    if zf is not None and not norm_before_gate:
        gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
        xf = xf * gate
    xf_g = xf.reshape(*orig_shape[:-1], H // G, G)
    inv_rms = torch.rsqrt(xf_g.pow(2).mean(dim=-1, keepdim=True) + eps)
    yf = (xf_g * inv_rms).reshape(orig_shape)
    yf = yf * (wf.view(*([1] * (len(orig_shape) - 1)), G) if wf.numel() == G and H != G else wf)
    if zf is not None and norm_before_gate:
        gate = torch.sigmoid(zf) if activation == "sigmoid" else F.silu(zf)
        yf = yf * gate
    res = yf.to(x.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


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


def gdn_recurrent(
    q_or_mix: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    *,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    hk: int,
    hv: int,
    dk: int = 128,
    dv: int = 128,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    intermediate_state: Optional[torch.Tensor] = None,
    inter_indices: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unified GDN recurrent kernel for BOTH decode (W=1) and MTP verify (W=draft_len).

    Always fuses A_log/dt_bias gating and optional Q/K L2Norm; supports both packed
    ``mixed_qkv`` ([B*W, 2*hk*dk+hv*dv]) and separate ``(q, k, v)`` tensors.
    """
    if scale is None:
        scale = 1.0 / math.sqrt(dk)
    packed = k is None and v is None
    if packed:
        mix_w = 2 * hk * dk + hv * dv
        if (
            q_or_mix.dim() == 2
            and q_or_mix.shape[1] == mix_w
            and q_or_mix.stride(1) == 1
            and q_or_mix.stride(0) >= mix_w
        ):
            q_in = q_or_mix
        else:
            q_in = q_or_mix.reshape(-1, mix_w).contiguous()
        k_in, v_in = None, None
        total_tokens = q_in.shape[0]
    else:
        assert k is not None and v is not None
        q_in = q_or_mix.reshape(-1, hk, dk).contiguous()
        k_in = k.reshape(-1, hk, dk).contiguous()
        v_in = v.reshape(-1, hv, dv).contiguous()
        total_tokens = q_in.shape[0]

    a_in = _as_row_major_2d(a, total_tokens, hv)
    b_in = _as_row_major_2d(b, total_tokens, hv)
    if a_in.dtype != b_in.dtype:
        a_in = a_in.float()
        b_in = b_in.float()
    a_log_in = A_log.float().contiguous()
    dt_in = dt_bias.contiguous()
    if dt_in.dtype not in (torch.bfloat16, torch.float32):
        dt_in = dt_in.float()
    c_idx = cache_indices.to(torch.int32).contiguous()
    i_idx = (
        inter_indices.to(torch.int32).contiguous()
        if inter_indices is not None
        else None
    )

    out_buf = (
        out.reshape(total_tokens, hv, dv)
        if out is not None
        else torch.empty((total_tokens, hv, dv), dtype=torch.bfloat16, device=q_in.device)
    )
    if total_tokens > 0 and c_idx.shape[0] > 0:
        _native_lib().qwen4_gdn_recurrent(
            q_in,
            k_in,
            v_in,
            a_in,
            b_in,
            a_log_in,
            dt_in,
            ssm_states,
            c_idx,
            intermediate_state,
            i_idx,
            out_buf,
            int(hk),
            int(hv),
            int(dk),
            int(dv),
            float(scale),
            bool(use_qk_l2norm),
        )
    return out_buf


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
    assert dk == 128 and dv == 128, f"GDN chunk prefill requires dk=dv=128, got {dk}/{dv}"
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
            st_dtype = initial_state.dtype if initial_state is not None else torch.float32
            final_state = torch.empty((bs, hv, dv, dk), dtype=st_dtype, device=q_3d.device)
    sidx_i32 = (
        state_indices.to(torch.int32).contiguous()
        if state_indices is not None
        else None
    )

    out_3d = torch.empty((T, hv, dv), dtype=torch.bfloat16, device=q_3d.device)
    if T > 0 and total_chunks > 0:
        ws = _get_chunk_workspace(q_3d.device, total_chunks, hv)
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
    mask_in = mamba_track_mask if mamba_track_mask.is_contiguous() else mamba_track_mask.contiguous()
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
        ai_in = accept_index if accept_index.is_contiguous() else accept_index.contiguous()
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


# Compatibility adapters matching TritonGDNKernel / FLA signatures when called outside AscendGDNAttnBackend.
def gdn_fused_decode(
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    initial_state_source: torch.Tensor,
    initial_state_indices: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    intermediate_state: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    del cu_seqlens, kwargs
    orig_shape = v.shape
    hv, dv = orig_shape[-2], orig_shape[-1]
    hk, dk = k.shape[-2], k.shape[-1]
    out = gdn_recurrent(
        q,
        a,
        b,
        A_log,
        dt_bias,
        initial_state_source,
        initial_state_indices,
        k=k,
        v=v,
        hk=hk,
        hv=hv,
        dk=dk,
        dv=dv,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm_in_kernel,
        intermediate_state=intermediate_state,
        inter_indices=intermediate_state_indices,
    )
    return out.reshape(orig_shape)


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
    final_s = initial_state if (inplace_update and initial_state_indices is not None) else None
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
