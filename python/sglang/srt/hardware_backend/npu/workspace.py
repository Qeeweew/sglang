"""Reusable scratch owned by the Ascend runtime, prepared during warmup."""

import torch

_workspaces: dict[tuple[int, str], torch.Tensor] = {}


def reserve_workspace(
    device: torch.device, tag: str, min_bytes: int, *, minimum_mib: int
) -> torch.Tensor:
    index = device.index if device.index is not None else torch.npu.current_device()
    key = (int(index), tag)
    buf = _workspaces.get(key)
    if buf is None or buf.numel() < min_bytes:
        buf = torch.empty(
            max(min_bytes, minimum_mib * 1024 * 1024), dtype=torch.uint8, device=device
        )
        _workspaces[key] = buf
    return buf
