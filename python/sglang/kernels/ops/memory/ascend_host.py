"""Torch-owned host memory shared by Engram, MoE and PLE."""

import torch

from sglang.kernels.jit.ascend.runtime.native import load_library


class HostBuffer:
    """Tensor-owned compressed host storage registered by the extension.

    Allocation is startup work. Views retain the allocation and registration;
    close releases this owner's references after retiring asynchronous readers.
    """

    def __init__(self, shape, *, device=0, allocation="mmap"):
        if allocation not in ("mmap", "acl"):
            raise ValueError("allocation must be 'mmap' or 'acl'")
        self.device, self.shape = int(device), tuple(shape)
        self.allocation = allocation
        load_library()
        self._owner = torch.classes.sglang_ascend.HostBuffer(
            list(shape), self.device, -1, allocation == "acl"
        )
        self.tensor = self._owner.tensor()
        self.nbytes = self.tensor.numel()

    def close(self):
        if self.tensor is not None:
            torch.npu.synchronize(self.device)
            self.tensor = None
            self._owner.close()

    @classmethod
    def from_shared_fd(cls, fd, shape, *, device=0):
        """Register a MAP_SHARED view; native ownership duplicates the descriptor."""
        result = cls.__new__(cls)
        result.device, result.shape = int(device), tuple(shape)
        result.allocation = "shared"
        load_library()
        result._owner = torch.classes.sglang_ascend.HostBuffer.from_shared_fd(
            list(shape), result.device, int(fd)
        )
        result.tensor = result._owner.tensor()
        result.nbytes = result.tensor.numel()
        return result

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
