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
    w = weight.to(dtype=x.dtype).reshape(C, K).contiguous()
    if single_token:
        out = torch.empty((B, C), dtype=x.dtype, device=x.device)
    else:
        out = torch.empty((B, W, C), dtype=x.dtype, device=x.device)
    if B > 0 and W > 0 and C > 0:
        _native_lib().qwen4_ple_short_conv(x, w, out, int(dilation))
    return out
