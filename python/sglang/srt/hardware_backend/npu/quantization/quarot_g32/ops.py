"""Ascend 910B QuaRot H32 + signed INT4 G32 W4A8 MoE weight repacker and kernel launcher."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch

_PREFILL_WINDOW_TOKENS = 4096

# Per-(device_idx, stream_id) reusable scratch & routing buffers (avoid allocator churn / Graph bloat).
_SCRATCH_BUFFERS: dict[tuple[int, int], torch.Tensor] = {}
_ROUTE_BUFFERS: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _g32_stripe(depth: int, width: int) -> int:
    return next(
        size
        for size in range(128 if depth < width else 256, 0, -64)
        if width % size == 0
    )


def pack_g32_experts(
    codes: torch.Tensor, metadata: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized CPU repack of [E, N, K//2] codes & [E, N, K//32+4] metadata into 1C2V G32 panels.

    Matches int4_g32_a8.pack_g32 bit-for-bit without expanding weights to BF16/FP16.
    """
    if (
        codes.device.type != "cpu"
        or metadata.device.type != "cpu"
        or codes.ndim != 3
        or metadata.ndim != 3
        or codes.dtype != torch.uint8
        or metadata.dtype != torch.uint8
    ):
        raise ValueError(
            f"expected 3D CPU uint8 tensors, got codes={codes.dtype}{tuple(codes.shape)} "
            f"metadata={metadata.dtype}{tuple(metadata.shape)}"
        )
    experts, width, packed = codes.shape
    depth = 2 * packed
    if (
        experts <= 0
        or depth < 256
        or depth > 8192
        or depth % 64 != 0
        or width % 64 != 0
        or tuple(metadata.shape) != (experts, width, depth // 32 + 4)
    ):
        raise ValueError(
            f"invalid signed INT4 G32 expert geometry: codes={tuple(codes.shape)}, "
            f"metadata={tuple(metadata.shape)}"
        )

    stripe = _g32_stripe(depth, width)
    groups = depth // 32
    codes_np = codes.contiguous().numpy()
    panels = codes_np.reshape(
        experts, width // stripe, stripe // 32, 32, groups, 16
    ).transpose(0, 1, 4, 2, 5, 3)
    even, odd = panels[..., ::2], panels[..., 1::2]
    slab = np.empty(even.shape[:-1] + (2, 16), np.uint8)
    slab[..., 0, :] = (even & 15) | (odd << 4)
    slab[..., 1, :] = (even >> 4) | (odd & 240)

    meta_np = metadata.contiguous().numpy()
    factors = np.ascontiguousarray(
        meta_np[:, :, :-4]
        .reshape(experts, width // stripe, stripe, groups)
        .transpose(0, 1, 3, 2)
    )

    channel = np.ascontiguousarray(meta_np[:, :, -4:]).view("<f4").reshape(experts, width)
    if not np.all(np.isfinite(channel) & (channel != 0)):
        raise ValueError("invalid non-finite or zero INT4 G32 channel scale")

    return (
        torch.from_numpy(slab.reshape(experts, width * depth // 2)),
        torch.from_numpy(factors.reshape(experts, width * depth // 32)),
        torch.from_numpy(channel),
    )


def pack_g32_experts_into(
    codes: torch.Tensor,
    metadata: torch.Tensor,
    packed_dst: torch.Tensor,
    factors_dst: torch.Tensor,
    channel_dst: torch.Tensor,
    *,
    chunk_experts: int = 32,
) -> None:
    """Stream-repack CPU [E, N, K//2] + [E, N, K//32+4] into pre-allocated NPU G32 buffers."""
    experts = int(codes.shape[0])
    step = max(1, int(chunk_experts))
    for start in range(0, experts, step):
        end = min(experts, start + step)
        slab, factors, channel = pack_g32_experts(
            codes[start:end], metadata[start:end]
        )
        packed_dst[start:end].copy_(slab, non_blocking=False)
        factors_dst[start:end].copy_(factors, non_blocking=False)
        channel_dst[start:end].copy_(channel, non_blocking=False)


def _get_scratch(device: torch.device, needed_bytes: int) -> torch.Tensor:
    if torch.npu.is_current_stream_capturing():
        return torch.empty((int(needed_bytes),), dtype=torch.uint8, device=device)
    dev_idx = _device_index(device)
    stream_id = int(torch.npu.current_stream(dev_idx).npu_stream)
    key = (dev_idx, stream_id)
    buf = _SCRATCH_BUFFERS.get(key)
    if buf is None or buf.numel() < needed_bytes:
        alloc_bytes = max(int(needed_bytes), buf.numel() if buf is not None else 0)
        buf = torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)
        _SCRATCH_BUFFERS[key] = buf
    return buf[:needed_bytes]


def _get_route_buffers(
    device: torch.device, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if torch.npu.is_current_stream_capturing():
        vec_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        workers = min(vec_cores, num_local_experts)
        stride = ((num_local_experts + 15) // 16) * 16
        return (
            torch.empty((num_local_experts,), dtype=torch.int32, device=device),
            torch.empty((num_local_experts + 1,), dtype=torch.int32, device=device),
            torch.empty((4 * (num_local_experts + 1),), dtype=torch.int32, device=device),
            torch.empty((workers, stride), dtype=torch.int32, device=device),
        )
    dev_idx = _device_index(device)
    stream_id = int(torch.npu.current_stream(dev_idx).npu_stream)
    key = (dev_idx, stream_id, int(num_local_experts))
    bufs = _ROUTE_BUFFERS.get(key)
    if bufs is None:
        vec_cores = int(torch.npu.get_device_properties(device).vector_core_num)
        workers = min(vec_cores, num_local_experts)
        stride = ((num_local_experts + 15) // 16) * 16
        counts = torch.empty((num_local_experts,), dtype=torch.int32, device=device)
        offsets = torch.empty(
            (num_local_experts + 1,), dtype=torch.int32, device=device
        )
        metadata = torch.empty(
            (4 * (num_local_experts + 1),), dtype=torch.int32, device=device
        )
        histogram = torch.empty((workers, stride), dtype=torch.int32, device=device)
        bufs = (counts, offsets, metadata, histogram)
        _ROUTE_BUFFERS[key] = bufs
    return bufs


class QuaRotG32MoEOp:
    """Cached launcher for QuaRot H32 + INT4 G32 W4A8 MoE on Ascend 910B."""

    def __init__(self) -> None:
        self._prepared: set[tuple] = set()
        self._scratch_sizes: dict[tuple[int, int, int], int] = {}

    def _scratch_bytes(self, device: torch.device, depth: int, width: int) -> int:
        dev_idx = _device_index(device)
        key = (dev_idx, int(depth), int(width))
        size = self._scratch_sizes.get(key)
        if size is None:
            size = int(_native_lib().int4_g32_a8_scratch(int(depth), int(width), dev_idx))
            self._scratch_sizes[key] = size
        return size

    def precompile(
        self,
        *,
        device: torch.device,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        top_k: int,
        dtype: torch.dtype,
        interleaved: bool,
        swiglu_limit: float,
        w13_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        w2_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mid_hadamard: int = 32,
    ) -> None:
        """Pre-compile all Ascend C kernels and pre-allocate workspaces before NPU Graph capture."""
        dev_idx = _device_index(device)
        bf16 = dtype == torch.bfloat16
        clipped = math.isfinite(swiglu_limit) and 0.0 < swiglu_limit < 1e9
        key = (
            dev_idx,
            int(hidden_size),
            int(intermediate_size),
            int(num_local_experts),
            int(top_k),
            bf16,
            bool(interleaved),
            bool(clipped),
            int(mid_hadamard),
        )
        if key in self._prepared:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                f"QuaRot G32 MoE kernels for {key} were not precompiled before NPU Graph capture"
            )

        lib = _native_lib()
        with torch.npu.device(device):
            s13 = self._scratch_bytes(device, hidden_size, 2 * intermediate_size)
            s2 = self._scratch_bytes(device, intermediate_size, hidden_size)
            scratch = _get_scratch(device, max(s13, s2))
            counts, offsets, metadata, histogram = _get_route_buffers(
                device, num_local_experts
            )

            # 1. Precompile h32_quant and swiglu_h32_quant
            lib.precompile_h32_quant(int(hidden_size), bf16, False, 32)
            lib.precompile_swiglu_h32_quant(
                int(intermediate_size),
                bf16,
                bool(interleaved),
                bool(clipped),
                int(mid_hadamard),
            )

            # 2. Precompile int4_g32_a8 (w13 and w2)
            out_dtype = torch.bfloat16 if bf16 else torch.float16
            d_a13 = torch.empty((1, hidden_size), dtype=torch.int8, device=device)
            d_t = torch.ones((1,), dtype=torch.float32, device=device)
            d_gu = torch.empty((1, 2 * intermediate_size), dtype=out_dtype, device=device)
            lib.int4_g32_a8(d_a13, *w13_weights, d_t, metadata, d_gu, scratch[:s13], True)

            d_a2 = torch.empty((1, intermediate_size), dtype=torch.int8, device=device)
            d_v = torch.empty((1, hidden_size), dtype=out_dtype, device=device)
            lib.int4_g32_a8(d_a2, *w2_weights, d_t, metadata, d_v, scratch[:s2], True)

            # 3. Precompile route_bucket, route_gather_a8, and route_combine
            k_eff = max(1, int(top_k))
            d_ids = torch.zeros((1, k_eff), dtype=torch.int32, device=device)
            d_local = torch.empty_like(d_ids)
            d_order = torch.empty((k_eff,), dtype=torch.int32, device=device)
            d_inv = torch.empty((k_eff,), dtype=torch.int32, device=device)
            d_w = torch.ones((1, k_eff), dtype=torch.float32, device=device)
            lib.prepare_route_bucket(
                d_ids, d_local, counts, offsets, d_order, metadata, histogram, 0
            )
            # Warmup route_gather_a8 on 1 dummy row (triggers JIT compile before capture).
            lib.route_bucket(
                d_ids, d_local, counts, offsets, d_order, metadata, histogram, 0
            )
            d_sc = torch.empty((k_eff, hidden_size), dtype=torch.int8, device=device)
            d_ss = torch.empty((k_eff,), dtype=torch.float32, device=device)
            lib.route_gather_a8(
                d_a13, d_order, metadata, d_sc, d_inv, k_eff, d_t, d_ss
            )
            d_vals = torch.empty((k_eff, hidden_size), dtype=out_dtype, device=device)
            d_out = torch.empty((1, hidden_size), dtype=torch.bfloat16, device=device)
            lib.prepare_route_combine(d_vals, d_inv, d_local, d_w, d_out)

        self._prepared.add(key)

    def _run_chunk(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        w13_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        w2_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        num_local_experts: int,
        intermediate_size: int,
        interleaved: bool,
        swiglu_limit: float,
        mid_hadamard: int = 32,
    ) -> torch.Tensor:
        rows, hidden_size = x.shape
        top_k = int(topk_ids.shape[1])
        slots = rows * top_k
        device = x.device
        out_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float16

        lib = _native_lib()
        s13 = self._scratch_bytes(device, hidden_size, 2 * intermediate_size)
        s2 = self._scratch_bytes(device, intermediate_size, hidden_size)
        scratch = _get_scratch(device, max(s13, s2))
        counts, offsets, metadata, histogram = _get_route_buffers(
            device, num_local_experts
        )

        # 1. H32 + per-token INT8 quant on unique tokens [T, H]
        x_codes = torch.empty((rows, hidden_size), dtype=torch.int8, device=device)
        x_scales = torch.empty((rows,), dtype=torch.float32, device=device)
        lib.h32_quant(x, x_codes, x_scales, False, None)

        # 2. Bucket local expert routes (preserves -1 for remote EP slots)
        local_ids = torch.empty_like(topk_ids)
        order = torch.empty((slots,), dtype=torch.int32, device=device)
        lib.route_bucket(
            topk_ids, local_ids, counts, offsets, order, metadata, histogram, 0
        )

        # 3. Gather INT8 codes & FP32 token scales in expert order
        sorted_codes = torch.empty((slots, hidden_size), dtype=torch.int8, device=device)
        sorted_scales = torch.empty((slots,), dtype=torch.float32, device=device)
        inverse = torch.empty((slots,), dtype=torch.int32, device=device)
        lib.route_gather_a8(
            x_codes, order, metadata, sorted_codes, inverse, top_k, x_scales, sorted_scales
        )

        # 4. Gate/Up INT4 G32 grouped GEMM -> BF16/FP16 [T*K, 2*I]
        gate_up = torch.empty(
            (slots, 2 * intermediate_size), dtype=out_dtype, device=device
        )
        lib.int4_g32_a8(
            sorted_codes,
            *w13_weights,
            sorted_scales,
            metadata,
            gate_up,
            scratch[:s13],
            False,
        )

        # 5. Fused SwiGLU + H32/H128 + INT8 quant (reads live valid row count metadata[1:2] on device)
        mid_codes = torch.empty(
            (slots, intermediate_size), dtype=torch.int8, device=device
        )
        mid_scales = torch.empty((slots,), dtype=torch.float32, device=device)
        lib.swiglu_h32_quant(
            gate_up,
            mid_codes,
            mid_scales,
            float(swiglu_limit),
            metadata[1:2],
            bool(interleaved),
            int(mid_hadamard),
        )

        # 6. Down INT4 G32 grouped GEMM -> BF16/FP16 [T*K, H]
        values = torch.empty((slots, hidden_size), dtype=out_dtype, device=device)
        lib.int4_g32_a8(
            mid_codes,
            *w2_weights,
            mid_scales,
            metadata,
            values,
            scratch[:s2],
            False,
        )

        # 7. Weighted expert combine -> BF16 [T, H]
        out_bf16 = torch.empty((rows, hidden_size), dtype=torch.bfloat16, device=device)
        lib.route_combine(values, inverse, local_ids, topk_weights, out_bf16)
        return out_bf16 if x.dtype == torch.bfloat16 else out_bf16.to(x.dtype)

    def apply(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        w13_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        w2_weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        num_local_experts: int,
        intermediate_size: int,
        interleaved: bool,
        swiglu_limit: float = 0.0,
        mid_hadamard: int = 32,
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return torch.empty_like(x)
        x_c = x.contiguous()
        ids_c = (
            topk_ids.contiguous()
            if topk_ids.dtype == torch.int32
            else topk_ids.to(torch.int32).contiguous()
        )
        w_c = (
            topk_weights.contiguous()
            if topk_weights.dtype == torch.float32
            else topk_weights.to(torch.float32).contiguous()
        )
        rows = int(x_c.shape[0])
        if rows <= _PREFILL_WINDOW_TOKENS:
            return self._run_chunk(
                x_c,
                ids_c,
                w_c,
                w13_weights=w13_weights,
                w2_weights=w2_weights,
                num_local_experts=num_local_experts,
                intermediate_size=intermediate_size,
                interleaved=interleaved,
                swiglu_limit=swiglu_limit,
                mid_hadamard=mid_hadamard,
            )

        out = torch.empty_like(x_c)
        for start in range(0, rows, _PREFILL_WINDOW_TOKENS):
            end = min(rows, start + _PREFILL_WINDOW_TOKENS)
            out[start:end] = self._run_chunk(
                x_c[start:end],
                ids_c[start:end],
                w_c[start:end],
                w13_weights=w13_weights,
                w2_weights=w2_weights,
                num_local_experts=num_local_experts,
                intermediate_size=intermediate_size,
                interleaved=interleaved,
                swiglu_limit=swiglu_limit,
                mid_hadamard=mid_hadamard,
            )
        return out
