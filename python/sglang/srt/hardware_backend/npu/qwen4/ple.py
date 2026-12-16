"""Ascend 910B shared host PLE table & bare Ascend C operators for Qwen4."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
from sglang.kernels.jit.ascend.runtime import native_ops as _native_lib

logger = logging.getLogger(__name__)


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
        from sglang.kernels.ops.memory.ascend_host import HostBuffer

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
            self.host_buffer = HostBuffer((rows, self.row_bytes), device=self.device)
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
