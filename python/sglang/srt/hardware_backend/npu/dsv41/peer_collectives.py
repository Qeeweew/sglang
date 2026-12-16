"""Opt-in TP2 Group Gather and EP8 TP1 MoE return for the serialized 910B decode path.

IPC buffers and compilation belong to eager startup/warmup. Device epochs are
shared by all shapes/graphs on the group; replays must use the same collective
order on all ranks. Concurrent model forwards require separate communicators.
"""

import socket
from dataclasses import dataclass

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.npu_peer_collectives import (
    npu_peer_group_gather,
    npu_peer_moe_return,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_buffer,
    get_forward,
    get_parallel,
    get_resources,
)

# The TP2 payload starts after the 16-worker IPC control page (layout.h).
_GROUP_GATHER_CAPACITY = 8 * 1024 * 1024 - (5 * 40 + 3) * 512


class PeerCommunicator:
    world = 2

    def __init__(self, cpu_group, device):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("warm peer collective before NPU Graph capture")
        from sglang.kernels.jit.ascend.runtime.native import load_library

        if dist.get_world_size(cpu_group) != self.world:
            raise ValueError("peer collective group size does not match communicator")
        self.cpu_group, self.device = cpu_group, torch.device(device)
        self.handle = None
        hosts = [None] * self.world
        dist.all_gather_object(hosts, socket.gethostname(), group=cpu_group)
        if any(host != hosts[0] for host in hosts):
            return  # Inter-host groups retain HCCL.
        status = [None] * self.world
        error = None
        try:
            load_library()
            self.handle = torch.classes.sglang_ascend.PeerCommunicator(
                self.device.index, dist.get_rank(cpu_group), self.world
            )
            metadata = (self.handle.key(), self.handle.pid(), None)
        except Exception as exc:
            error = exc
            metadata = (None, None, str(exc))
        dist.all_gather_object(status, metadata, group=cpu_group)
        if any(item[2] for item in status):
            if self.handle is not None:
                self.handle.close()
                self.handle = None
            raise RuntimeError(
                f"peer collective preparation failed: {[s[2] for s in status]}"
            ) from error
        pids = [item[1] for item in status]
        keys = [item[0] for item in status]
        # Propagate setup errors to all ranks. A local import/whitelist failure
        # must not strand another rank in its next collective.
        for operation in [
            lambda: self.handle.allow(pids),
            lambda: self.handle.connect(keys),
        ]:
            error = None
            try:
                operation()
            except Exception as exc:
                error = str(exc)
            errors = [None] * self.world
            dist.all_gather_object(errors, error, group=cpu_group)
            if any(errors):
                self.handle.disconnect()
                dist.barrier(group=cpu_group)
                self.handle.close()
                self.handle = None
                raise RuntimeError(f"peer collective IPC setup failed: {errors}")

    def close(self):
        """Collective; call after retiring graphs, before destroying cpu_group."""
        if self.handle is None:
            return
        torch.npu.synchronize(self.device)
        dist.barrier(group=self.cpu_group)
        self.handle.disconnect()
        dist.barrier(group=self.cpu_group)
        self.handle.close()
        self.handle = None


class PeerGroupGather(PeerCommunicator):
    def gather(self, input, rows, *, other, out, other_out, skip_own_output):
        if out is None:
            out = input.new_empty((*input.shape[:-2], rows, input.shape[-1]))
        if other is not None and other_out is None:
            other_out = other.new_empty((*other.shape[:-2], rows, other.shape[-1]))
        return npu_peer_group_gather(
            input,
            out,
            self.handle,
            other=other,
            other_output=other_out,
            skip_own_output=skip_own_output,
        )


def try_group_gather(
    input,
    rows,
    group,
    *,
    comm_role,
    other=None,
    out=None,
    other_out=None,
    skip_own_output=False,
):
    if (
        input.device.type != "npu"
        or group.world_size != 2
        or not enabled()
        or get_forward().multi_stream
        or not input.numel()
    ):
        return None
    tensors = (input,) if other is None else (input, other)
    # Use the padded geometry on both lanes so an odd tail cannot make them
    # disagree on whether to use IPC or HCCL.
    if sum(t.nbytes for t in tensors) > _GROUP_GATHER_CAPACITY or any(
        not t.is_contiguous() or t.shape[-1] * t.element_size() % 32 for t in tensors
    ):
        return None

    key = f"dsv41_peer_group_gather:{id(group.cpu_group)}:{input.device}:{comm_role}"
    comm = get_buffer(key, lambda: PeerGroupGather(group.cpu_group, input.device))
    if comm.handle is None:
        return None

    return comm.gather(
        input,
        rows,
        other=other,
        out=out,
        other_out=other_out,
        skip_own_output=skip_own_output,
    )


def close_group_peer_all_reduce(cpu_group):
    buffers = get_resources().buffers
    for key, comm in list(buffers.items()):
        if isinstance(comm, PeerCommunicator) and comm.cpu_group is cpu_group:
            comm.close()
            del buffers[key]


def enabled():
    from sglang.kernels.arch.ascend import dsv41_enabled as native_enabled

    return native_enabled() and envs.SGLANG_OPT_DSV41_NPU_PEER_COMM.get()


@dataclass(frozen=True)
class RoutedOutput:
    values: torch.Tensor
    inverse: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor


class PeerMoE(PeerCommunicator):
    world = 8

    def finish(self, partial, shared, rows):
        output = torch.empty((rows, 5120), dtype=torch.bfloat16, device=self.device)
        if isinstance(partial, RoutedOutput):
            return npu_peer_moe_return(
                partial.values,
                output,
                self.handle,
                shared=shared,
                inverse=partial.inverse,
                ids=partial.ids,
                weights=partial.weights,
            )
        return npu_peer_moe_return(partial, output, self.handle, shared=shared)


def moe_communicator(input, group, *, attention_tp=None):
    if (
        not enabled()
        or input.device.type != "npu"
        or input.dtype != torch.bfloat16
        or not input.is_contiguous()
        or input.ndim != 2
        or input.shape[1] != 5120
    ):
        return None
    tp = get_parallel().attn_tp_size if attention_tp is None else attention_tp
    if tp != 1 or not 0 < input.shape[0] <= 128 or get_forward().multi_stream:
        return None
    key = f"dsv41_peer_moe:{id(group.cpu_group)}:{input.device}"
    comm = get_buffer(key, lambda: PeerMoE(group.cpu_group, input.device))
    return comm if comm.handle is not None else None
