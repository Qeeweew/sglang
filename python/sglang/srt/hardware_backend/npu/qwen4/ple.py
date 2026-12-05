"""Ascend 910B shared host PLE table & bare Ascend C operators for Qwen4."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


class SharedHostPleTable:
    """dsv4.1-style shared host memory table for Qwen4 PLE embeddings on 910B.

    When a multi-rank TP group is live, Rank 0 creates one ``memfd`` covering
    the full vocabulary table and shares its descriptor via ``/proc/{pid}/fd``
    so every TP rank maps the exact same physical host pages with
    ``MADV_HUGEPAGE`` + ``aclrtHostRegisterV2(MAPPED|PINNED)``.
    Each rank loads its own TP shard in parallel, followed by a barrier in
    ``finish_load()``. At runtime every rank gathers the full table directly
    over UVA with a bare Ascend C AIV kernel and requires zero TP AllReduce.
    """

    def __init__(
        self,
        *,
        total_rows: int,
        local_rows: int,
        embedding_dim: int,
        dtype: torch.dtype,
        vocab_start: int,
        vocab_end: int,
        device: int,
        group=None,
        tag: str = "ple",
    ) -> None:
        from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram import HostBuffer

        if dtype != torch.bfloat16:
            raise TypeError(
                f"910B native PLE host table currently requires bfloat16, got {dtype}"
            )
        self.device = int(device)
        self.embedding_dim = int(embedding_dim)
        self.dtype = dtype
        self.elem_size = torch.empty(0, dtype=dtype).element_size()
        self.row_bytes = self.embedding_dim * self.elem_size
        self.group = group
        self.inodes = None
        self._lib = _native_lib()

        use_shared = (
            group is not None
            and getattr(group, "world_size", 1) > 1
            and hasattr(group, "broadcast_object")
        )
        if use_shared:
            rows = int(total_rows)
            nbytes = rows * self.row_bytes
            fds = []
            owner = None
            try:
                if group.rank_in_group == 0:
                    fd = os.memfd_create(f"qwen4-ple-{tag}", os.MFD_CLOEXEC)
                    fds.append(fd)
                    os.ftruncate(fd, nbytes)
                    owner = (os.getpid(), fd)
                pid, orig_fd = group.broadcast_object(owner, src=0)
                if group.rank_in_group != 0:
                    fds.append(os.open(f"/proc/{pid}/fd/{orig_fd}", os.O_RDWR))
                self.inodes = (os.fstat(fds[0]).st_ino,)
                self.host_buffer = HostBuffer.from_shared_fd(
                    fds[0], (rows, self.row_bytes), device=self.device
                )
                group.barrier()
            finally:
                for fd in fds:
                    os.close(fd)
            self.is_shared_full = True
            self.vocab_start = 0
            self.vocab_end = rows
            self.layout = "shared"
            self.weight_tensor = self.host_buffer.tensor.view(dtype).view(
                rows, self.embedding_dim
            )
            if group.rank_in_group == 0:
                logger.info(
                    "Qwen4 910B PLE: %.2f GiB shared host table (%d x %d %s, zero TP AllReduce).",
                    nbytes / 2**30,
                    rows,
                    self.embedding_dim,
                    dtype,
                )
        else:
            rows = int(local_rows)
            nbytes = rows * self.row_bytes
            self.host_buffer = HostBuffer(
                (rows, self.row_bytes), device=self.device
            )
            self.is_shared_full = False
            self.vocab_start = int(vocab_start)
            self.vocab_end = int(vocab_end)
            self.layout = "per_rank"
            self.weight_tensor = self.host_buffer.tensor.view(dtype).view(
                rows, self.embedding_dim
            )
            logger.info(
                "Qwen4 910B PLE: %.2f GiB per-rank registered host table (%d x %d %s).",
                nbytes / 2**30,
                rows,
                self.embedding_dim,
                dtype,
            )

    def finish_load(self) -> None:
        if self.is_shared_full and self.group is not None:
            self.group.barrier()

    def close(self) -> None:
        if self.host_buffer is not None:
            self.host_buffer.close()
            self.host_buffer = None

    def prepare(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        self._lib.prepare_qwen4_ple_gather_bf16(
            self.weight_tensor,
            ids.contiguous(),
            out,
            self.vocab_start,
            self.vocab_end,
        )

    def gather(
        self, ids: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if ids.dtype not in (torch.int64, torch.int32):
            ids = ids.to(torch.int64)
        ids_c = ids.contiguous()
        expected_shape = (*ids_c.shape, self.embedding_dim)
        if out is None:
            out = torch.empty(expected_shape, dtype=self.dtype, device=ids_c.device)
        if ids_c.numel() == 0:
            return out
        self._lib.qwen4_ple_gather_bf16(
            self.weight_tensor,
            ids_c,
            out,
            self.vocab_start,
            self.vocab_end,
        )
        return out


def gather_ple_bf16(
    table: torch.Tensor,
    ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    vocab_start: int = 0,
    vocab_end: Optional[int] = None,
) -> torch.Tensor:
    """Gather rows from a registered CPU HostBuffer or NPU BF16 table."""
    if ids.dtype not in (torch.int64, torch.int32):
        ids = ids.to(torch.int64)
    ids_c = ids.contiguous()
    dim = table.shape[1]
    if vocab_end is None:
        vocab_end = vocab_start + table.shape[0]
    if out is None:
        out = torch.empty((*ids_c.shape, dim), dtype=torch.bfloat16, device=ids_c.device)
    if ids_c.numel() == 0:
        return out
    _native_lib().qwen4_ple_gather_bf16(
        table, ids_c, out, int(vocab_start), int(vocab_end)
    )
    return out


ple_gather_bf16 = gather_ple_bf16


def grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Bare Ascend C GroupedGemmaRMSNorm for arbitrary (M, H, group_size)."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    w_1d = weight.reshape(-1).contiguous()
    out = torch.empty_like(x_2d)
    if x_2d.shape[0] > 0:
        _native_lib().qwen4_grouped_gemma_rmsnorm(
            x_2d, w_1d, out, int(group_size), float(eps)
        )
    return out.reshape(orig_shape)


def ple_short_conv(
    conv_input: torch.Tensor,
    weight: torch.Tensor,
    dilation: int,
    single_token: bool = False,
) -> torch.Tensor:
    """Bare Ascend C dilated depthwise conv1d for Qwen4 PLE (graph-safe)."""
    x = conv_input.contiguous()
    B, C, L_in = x.shape
    K = weight.shape[-1]
    W = L_in - (K - 1) * dilation
    w = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
    w = w.reshape(C, K).contiguous()
    if single_token:
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
    else:
        out = torch.empty((B, W, C), dtype=x.dtype, device=x.device)
    if B > 0 and W > 0 and C > 0:
        _native_lib().qwen4_ple_short_conv(x, w, out, int(dilation))
    return out


def ple_short_conv_decode_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    dilation: int,
    *,
    residual: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fully fused bare Ascend C PLE short-conv decode (graph-safe, slot-0 skip).

    Performs state load, dilated depthwise conv1d, optional SiLU, optional
    residual add, and in-place main + track state shift in one launch.
    """
    x_c = x.contiguous()
    B, C = x_c.shape
    out = torch.empty((B, C), dtype=x_c.dtype, device=x_c.device)
    if B == 0:
        return out
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous() if residual is not None else None
    s_idx = state_indices.contiguous()
    t_idx = track_indices.contiguous() if track_indices is not None else None
    _native_lib().qwen4_ple_short_conv_decode_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        t_idx,
        out,
        int(dilation),
        bool(apply_silu),
    )
    return out


def ple_short_conv_verify_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    valid_tokens: torch.Tensor,
    width: int,
    dilation: int,
    *,
    intermediate_cache: Optional[torch.Tensor] = None,
    intermediate_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fully fused bare Ascend C PLE short-conv verify (graph-safe).

    Computes W-step dilated conv1d + SiLU + residual masked by valid_tokens and
    populates intermediate_cache step windows in one launch.
    """
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.shape[0] == 0:
        return out
    C = x_c.shape[1]
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous()
    s_idx = state_indices.contiguous()
    valid_c = valid_tokens.contiguous()
    inter_idx = (
        intermediate_state_indices.contiguous()
        if intermediate_state_indices is not None
        else None
    )
    _native_lib().qwen4_ple_short_conv_verify_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        valid_c,
        intermediate_cache,
        inter_idx,
        out,
        int(width),
        int(dilation),
    )
    return out


def ple_short_conv_state(
    state: torch.Tensor,
    state_indices: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Bare Ascend C decode state movement: build [selected state, x] & shift."""
    x_c = x.contiguous()
    s_idx = state_indices.contiguous()
    B, C = x_c.shape
    state_len = state.shape[2]
    conv_input = torch.empty((B, C, state_len + 1), dtype=x_c.dtype, device=x_c.device)
    if B > 0:
        _native_lib().qwen4_ple_short_conv_state(state, s_idx, x_c, conv_input)
    return conv_input


def ple_short_conv_varlen_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    dilation: int,
    *,
    residual: Optional[torch.Tensor] = None,
    valid_tokens: Optional[torch.Tensor] = None,
    track_indices: Optional[torch.Tensor] = None,
    track_offsets: Optional[torch.Tensor] = None,
    apply_silu: bool = False,
) -> torch.Tensor:
    """Bare Ascend C packed-varlen PLE short-conv + state/track writeback."""
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    if x_c.shape[0] == 0 or state_indices.shape[0] == 0:
        return out
    C = x_c.shape[1]
    K = weight.shape[-1]
    w = weight if weight.dtype == x_c.dtype else weight.to(dtype=x_c.dtype)
    w = w.reshape(C, K).contiguous()
    res_c = residual.contiguous() if residual is not None else None
    valid_c = valid_tokens.contiguous() if valid_tokens is not None else None
    s_idx = state_indices.contiguous()
    qsl = query_start_loc.contiguous()
    tr_idx = track_indices.contiguous() if track_indices is not None else None
    tr_off = track_offsets.contiguous() if track_offsets is not None else None
    _native_lib().qwen4_ple_short_conv_varlen_fused(
        x_c,
        res_c,
        w,
        conv_state,
        s_idx,
        qsl,
        valid_c,
        tr_idx,
        tr_off,
        out,
        int(dilation),
        bool(apply_silu),
    )
    return out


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
