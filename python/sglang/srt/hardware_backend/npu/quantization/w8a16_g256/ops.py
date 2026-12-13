"""Shared Ascend 910B INT8 G256 W8A16 dense and grouped GEMM operator facades."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

W8A16_GROUP_SIZE = 256
W8A16_C0 = 16


def align_w8a16_k(k: int) -> int:
    """Round K up to a multiple of W8A16_GROUP_SIZE (256)."""
    return ((int(k) + W8A16_GROUP_SIZE - 1) // W8A16_GROUP_SIZE) * W8A16_GROUP_SIZE

# 22 MiB per (device, stream) covers both w8a16_dense (<=10 MiB) and w8a16_grouped
# (<=20.4 MiB for 20 cores * (1 MiB batched bridge + 16 KiB skew)), avoiding per-launch
# caching allocator churn and per-NPUGraph pool bloat.
_DEFAULT_SHARED_WORKSPACE_BYTES = 22 * 1024 * 1024
_SHARED_WORKSPACES: dict[tuple[int, int], torch.Tensor] = {}


def _native_lib():
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
        load_library,
    )

    return load_library()


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _get_shared_workspace(
    device: torch.device, dtype: torch.dtype, min_elements: int
) -> Optional[torch.Tensor]:
    """Return a pre-allocated per-(device, stream) scratch view, or None if capturing."""
    dev_idx = _device_index(device)
    stream_id = int(torch.npu.current_stream(dev_idx).npu_stream)
    key = (dev_idx, stream_id)
    needed_bytes = max(int(min_elements) * 2, _DEFAULT_SHARED_WORKSPACE_BYTES)
    buf = _SHARED_WORKSPACES.get(key)
    if buf is None or buf.numel() < needed_bytes:
        if torch.npu.is_current_stream_capturing():
            return None
        buf = torch.empty((needed_bytes,), dtype=torch.uint8, device=device)
        _SHARED_WORKSPACES[key] = buf
    return buf[: int(min_elements) * 2].view(dtype)


def _grouped_workspace_elements(workers: int, bm: int, bn: int, bk: int) -> int:
    panel_elems = bn * bk
    panel_bytes = panel_elems * 2
    if bm == 16:
        sync_b = 1
        while sync_b * 2 <= 16 and (sync_b * 2) * panel_bytes <= 512 * 1024:
            sync_b *= 2
    else:
        sync_b = 2
    slots = 2 * sync_b
    core_pad_elems = (16 * 1024) // 2
    return workers * (slots * panel_elems + core_pad_elems)


def quantize_g256_weight(
    weight: torch.Tensor, out: torch.Tensor, scales: torch.Tensor
) -> None:
    """Quantize BF16 or FP16 [N, K] weight to INT8 [N, K] and raw FP16 [K/256, N]."""
    _native_lib().quantize_g256_weight(weight, out, scales)


def repack_w8a16_2d(
    weight_i8: torch.Tensor, scales_f16: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Repack ND INT8 [N, K] + FP16 [K/256, N] -> N16 [N/16, K, 16] + [N/16, K/256, 16]."""
    if weight_i8.ndim != 2 or weight_i8.dtype != torch.int8:
        raise ValueError("INT8 [N, K] weight required")
    n, k = weight_i8.shape
    if n <= 0 or k <= 0 or n % W8A16_C0 != 0 or k % W8A16_GROUP_SIZE != 0:
        raise ValueError(f"N16 and K256 alignment required, got N={n}, K={k}")
    if scales_f16.dtype != torch.float16 or tuple(scales_f16.shape) != (
        k // W8A16_GROUP_SIZE,
        n,
    ):
        raise ValueError(
            f"raw FP16 [{k // W8A16_GROUP_SIZE}, {n}] scales required, got "
            f"{scales_f16.dtype} {tuple(scales_f16.shape)}"
        )
    packed = (
        weight_i8.reshape(n // W8A16_C0, W8A16_C0, k).permute(0, 2, 1).contiguous()
    )
    packed_scales = (
        scales_f16.reshape(k // W8A16_GROUP_SIZE, n // W8A16_C0, W8A16_C0)
        .permute(1, 0, 2)
        .contiguous()
    )
    return packed, packed_scales


def quantize_and_repack_2d(
    weight_fp: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 [N, K] on NPU and repack directly to N16 layout."""
    if weight_fp.ndim != 2 or weight_fp.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"BF16/FP16 [N, K] weight required, got {weight_fp.dtype} {tuple(weight_fp.shape)}"
        )
    w = weight_fp.contiguous()
    if w.device.type != "npu":
        w = w.to(f"npu:{torch.npu.current_device()}")
    n, k = w.shape
    q_i8 = torch.empty((n, k), dtype=torch.int8, device=w.device)
    scales = torch.empty(
        (k // W8A16_GROUP_SIZE, n), dtype=torch.float16, device=w.device
    )
    quantize_g256_weight(w, q_i8, scales)
    return repack_w8a16_2d(q_i8, scales)


def quantize_and_repack_3d(
    weight_fp: torch.Tensor,
    *,
    chunk_experts: int = 32,
    pad_k: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 [E, N, K] experts on NPU in bounded chunks to N16 layout.

    When pad_k=True and K % 256 != 0, each expert chunk is zero-padded
    along K up to align_w8a16_k(K) before quantization (exact zero codes on
    the padded tail, keeping peak HBM bounded to one chunk).

    Returns:
        packed_weight: int8 [E, N/16, K_pad, 16]
        packed_scales: float16 [E, N/16, K_pad/256, 16]
    """
    if weight_fp.ndim != 3 or weight_fp.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"BF16/FP16 [E, N, K] expert weights required, got {weight_fp.dtype} {tuple(weight_fp.shape)}"
        )
    e, n, k = weight_fp.shape
    k_pad = align_w8a16_k(k) if pad_k else k
    if (
        e <= 0
        or n <= 0
        or n % 64 != 0
        or k <= 0
        or k_pad % W8A16_GROUP_SIZE != 0
        or k_pad > 65535
    ):
        raise ValueError(
            f"W8A16 grouped GEMM requires E>0, N%64==0, 0<K<=65535 (aligned to 256), got {(e, n, k)}"
        )
    device = (
        weight_fp.device
        if weight_fp.device.type == "npu"
        else torch.device(f"npu:{torch.npu.current_device()}")
    )
    packed_w = torch.empty(
        (e, n // W8A16_C0, k_pad, W8A16_C0), dtype=torch.int8, device=device
    )
    packed_s = torch.empty(
        (e, n // W8A16_C0, k_pad // W8A16_GROUP_SIZE, W8A16_C0),
        dtype=torch.float16,
        device=device,
    )
    step = max(1, int(chunk_experts))
    for start in range(0, e, step):
        end = min(e, start + step)
        chunk = weight_fp[start:end].contiguous()
        if chunk.device != device:
            chunk = chunk.to(device)
        m_e = end - start
        if k_pad != k:
            flat = torch.zeros((m_e * n, k_pad), dtype=chunk.dtype, device=device)
            flat[:, :k].copy_(chunk.view(m_e * n, k))
        else:
            flat = chunk.view(m_e * n, k)
        q_i8 = torch.empty((m_e * n, k_pad), dtype=torch.int8, device=device)
        scales = torch.empty(
            (k_pad // W8A16_GROUP_SIZE, m_e * n), dtype=torch.float16, device=device
        )
        quantize_g256_weight(flat, q_i8, scales)
        packed_w[start:end].copy_(
            q_i8.view(m_e, n // W8A16_C0, W8A16_C0, k_pad).permute(0, 1, 3, 2)
        )
        packed_s[start:end].copy_(
            scales.view(
                k_pad // W8A16_GROUP_SIZE, m_e, n // W8A16_C0, W8A16_C0
            ).permute(1, 2, 0, 3)
        )
    return packed_w, packed_s


def build_grouped_metadata(
    expert_tokens: torch.Tensor,
    metadata: Optional[torch.Tensor] = None,
    *,
    group_list_type: int = 0,
) -> torch.Tensor:
    """Convert 1D expert_tokens (cumsum=0 or counts=1) -> compact int32 grouped_metadata."""
    experts = int(expert_tokens.shape[0])
    if metadata is None:
        metadata = torch.empty(
            (4 * (experts + 1),), dtype=torch.int32, device=expert_tokens.device
        )
    _native_lib().build_grouped_metadata(
        expert_tokens.contiguous(), metadata, int(group_list_type)
    )
    return metadata


class W8A16DenseOp:
    """Cached launcher for shared W8A16 G256 dense GEMM (BF16/FP16)."""

    def __init__(self) -> None:
        self._plans: dict[tuple, tuple[object, tuple[int, int, int]]] = {}
        self._workers: dict[int, int] = {}

    def _get_workers(self, device: torch.device) -> int:
        idx = _device_index(device)
        workers = self._workers.get(idx)
        if workers is None:
            workers = int(_native_lib().quant_gmm_cores(idx))
            self._workers[idx] = workers
        return workers

    @staticmethod
    def _row_bucket(rows: int) -> int:
        if rows <= 16:
            return 16
        if rows <= 64:
            return 64
        if rows <= 128:
            return 128
        if rows <= 256:
            return 256
        # Above 256 rows, dense::select_plan uses bm=256 and checks row_tiles*(n/128) >= workers.
        # For N>=512 on 20 workers, row_tiles>=5 (1280 rows) already saturates the condition.
        return min(((rows + 255) // 256) * 256, 1280)

    def prepare(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        block_m: Optional[int] = None,
        block_n: Optional[int] = None,
        block_k: Optional[int] = None,
    ) -> Tuple[object, Tuple[int, int, int]]:
        native = _native_lib()
        _, bm, bn, bk = native.prepare_w8a16(
            x, weight, scales, out, None, block_m, block_n, block_k
        )
        return native, (int(bm), int(bn), int(bk))

    def precompile_common_plans(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        *,
        dtype: torch.dtype,
        output_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Pre-compile decode/verify/prefill tile plans before Graph capture."""
        out_dtype = output_dtype or dtype
        device = weight.device
        dev_idx = _device_index(device)
        n = int(weight.shape[0]) * W8A16_C0
        k = int(weight.shape[1])
        workers = self._get_workers(device)
        # Ensure shared scratch buffer exists on the default stream before capture.
        _get_shared_workspace(device, dtype, workers * 2 * 256 * 512)
        for sample_rows in (16, 64, 128, 256, 512, 1280):
            bucket = self._row_bucket(sample_rows)
            key = (dev_idx, dtype, out_dtype, bucket, k, n)
            if key in self._plans:
                continue
            dummy_x = torch.empty((bucket, k), dtype=dtype, device=device)
            dummy_out = torch.empty((bucket, n), dtype=out_dtype, device=device)
            self._plans[key] = self.prepare(dummy_x, weight, scales, out=dummy_out)

    def apply(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        output_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        n = weight.shape[0] * W8A16_C0
        out_dtype = output_dtype or x.dtype
        if x.numel() == 0:
            if out is not None:
                return out
            return torch.empty(orig_shape[:-1] + (n,), dtype=out_dtype, device=x.device)
        flat = x.reshape(-1, k).contiguous()
        rows = flat.shape[0]
        if out is None:
            out_view = torch.empty((rows, n), dtype=out_dtype, device=x.device)
            result = out_view.view(orig_shape[:-1] + (n,))
        else:
            out_view = out.view(rows, n)
            result = out
        dev_idx = _device_index(x.device)
        key = (dev_idx, flat.dtype, out_view.dtype, self._row_bucket(rows), k, n)
        prepared = self._plans.get(key)
        if prepared is None:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    f"W8A16 dense shape (rows={rows}, k={k}, n={n}, dtype={flat.dtype}) "
                    "was not warmed up before NPU Graph capture"
                )
            prepared = self.prepare(flat, weight, scales, out=out_view)
            self._plans[key] = prepared
        native, (bm, bn, bk) = prepared
        workers = self._get_workers(x.device)
        jobs = ((rows + bm - 1) // bm) * (n // bn)
        active = min(workers, jobs)
        # Expose up to 10 MiB of the existing stream allocation. The kernel
        # also accepts the original compact two-slot scratch from other callers.
        ws = _get_shared_workspace(x.device, flat.dtype, active * 4 * bn * bk)
        native.w8a16(flat, weight, scales, out_view, ws, bm, bn, bk)
        return result


class W8A16GroupedGemmOp:
    """Cached launcher for shared W8A16 G256 grouped GEMM (BF16/FP16)."""

    def __init__(self) -> None:
        self._plans: dict[tuple, tuple[object, tuple[int, int, int]]] = {}
        self._prepared_kernels: set[tuple] = set()
        self._workers: dict[int, int] = {}

    def _get_workers(self, device: torch.device) -> int:
        idx = _device_index(device)
        workers = self._workers.get(idx)
        if workers is None:
            workers = int(_native_lib().quant_gmm_cores(idx))
            self._workers[idx] = workers
        return workers

    def select_plan(
        self,
        k: int,
        n: int,
        experts: int,
        rows: int,
        *,
        device: torch.device,
        bf16: bool,
        mean_rows: Optional[float] = None,
        bound_rows: Optional[int] = None,
    ) -> Tuple[int, int, int]:
        bound = rows if bound_rows is None else bound_rows
        mean = (
            (rows / experts if experts > 0 else 0.0) if mean_rows is None else mean_rows
        )
        workers = self._get_workers(device)
        bm, bn, bk = _native_lib().w8a16_grouped_select(
            int(k),
            int(n),
            int(experts),
            int(rows),
            float(mean),
            int(bound),
            int(workers),
            bool(bf16),
        )
        return int(bm), int(bn), int(bk)

    def prepare(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        routing: torch.Tensor,
        out: torch.Tensor,
        *,
        block_m: Optional[int] = None,
        block_n: Optional[int] = None,
        block_k: Optional[int] = None,
        mean_rows: Optional[float] = None,
        bound_rows: Optional[int] = None,
    ) -> Tuple[int, int, int]:
        bm, bn, bk = _native_lib().prepare_w8a16_grouped(
            x,
            weight,
            scales,
            routing,
            out,
            None,
            block_m,
            block_n,
            block_k,
            mean_rows,
            bound_rows,
        )
        plan = (int(bm), int(bn), int(bk))
        kernel_key = (
            _device_index(x.device),
            x.dtype,
            out.dtype,
            int(weight.shape[0]),
            int(x.shape[1]),
            int(out.shape[1]),
            plan,
        )
        self._prepared_kernels.add(kernel_key)
        return plan

    def precompile_common_plans(
        self,
        weight: torch.Tensor,
        scales: torch.Tensor,
        routing: torch.Tensor,
        *,
        dtype: torch.dtype,
        output_dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Pre-compile the standard decode + verify + prefill plans before Graph capture."""
        out_dtype = output_dtype or dtype
        device = weight.device
        dev_idx = _device_index(device)
        experts = int(weight.shape[0])
        n = int(weight.shape[1]) * W8A16_C0
        k = int(weight.shape[2])
        bf16 = dtype == torch.bfloat16
        workers = self._get_workers(device)
        plans = set()
        for rows, mean, bound in (
            (8, 1.0, 8),
            (32, 1.0, 32),
            (40, 1.0, 40),
            (64, 1.0, 64),
            (256, 1.5, 256),
            (1024, 4.0, 1024),
            (4096, 16.0, 4096),
            (16384, 64.0, 16384),
            (65536, 256.0, 65536),
        ):
            plans.add(
                self.select_plan(
                    k,
                    n,
                    experts,
                    rows,
                    device=device,
                    bf16=bf16,
                    mean_rows=mean,
                    bound_rows=bound,
                )
            )
        dummy_x = torch.empty((0, k), dtype=dtype, device=device)
        dummy_out = torch.empty((0, n), dtype=out_dtype, device=device)
        max_ws = 0
        for bm, bn, bk in sorted(plans):
            max_ws = max(max_ws, _grouped_workspace_elements(workers, bm, bn, bk))
            kernel_key = (dev_idx, dtype, out_dtype, experts, k, n, (bm, bn, bk))
            if kernel_key in self._prepared_kernels:
                continue
            self.prepare(
                dummy_x,
                weight,
                scales,
                routing,
                dummy_out,
                block_m=bm,
                block_n=bn,
                block_k=bk,
            )
        if max_ws > 0:
            _get_shared_workspace(device, dtype, max_ws)

    def apply(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        scales: torch.Tensor,
        routing: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
        output_dtype: Optional[torch.dtype] = None,
        block_m: Optional[int] = None,
        block_n: Optional[int] = None,
        block_k: Optional[int] = None,
        mean_rows: Optional[float] = None,
        bound_rows: Optional[int] = None,
    ) -> torch.Tensor:
        rows, k = x.shape
        experts = int(weight.shape[0])
        n = int(weight.shape[1]) * W8A16_C0
        out_dtype = output_dtype or x.dtype
        if out is None:
            out = torch.empty((rows, n), dtype=out_dtype, device=x.device)
        if rows == 0:
            return out
        x_c = x.contiguous()
        bf16 = x_c.dtype == torch.bfloat16
        dev_idx = _device_index(x_c.device)
        if block_m is not None and block_n is not None and block_k is not None:
            plan = (int(block_m), int(block_n), int(block_k))
        else:
            sel_key = (
                dev_idx,
                x_c.dtype,
                out.dtype,
                experts,
                k,
                n,
                rows,
                mean_rows,
                bound_rows,
            )
            cached = self._plans.get(sel_key)
            if cached is None:
                plan = self.select_plan(
                    k,
                    n,
                    experts,
                    rows,
                    device=x_c.device,
                    bf16=bf16,
                    mean_rows=mean_rows,
                    bound_rows=bound_rows,
                )
                if block_m is not None:
                    plan = (int(block_m), plan[1], plan[2])
                if block_n is not None:
                    plan = (plan[0], int(block_n), plan[2])
                if block_k is not None:
                    plan = (plan[0], plan[1], int(block_k))
                if len(self._plans) < 512:
                    self._plans[sel_key] = (_native_lib(), plan)
            else:
                plan = cached[1]

        kernel_key = (dev_idx, x_c.dtype, out.dtype, experts, k, n, plan)
        if kernel_key not in self._prepared_kernels:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    f"W8A16 grouped GEMM plan {plan} for (E={experts}, K={k}, N={n}, dtype={x_c.dtype}) "
                    "was not prepared before NPU Graph capture"
                )
            self.prepare(
                x_c,
                weight,
                scales,
                routing,
                out,
                block_m=plan[0],
                block_n=plan[1],
                block_k=plan[2],
            )
        workers = self._get_workers(x_c.device)
        ws_elems = _grouped_workspace_elements(workers, plan[0], plan[1], plan[2])
        ws = _get_shared_workspace(x_c.device, x_c.dtype, ws_elems)
        _native_lib().w8a16_grouped(
            x_c, weight, scales, routing, out, ws, plan[0], plan[1], plan[2]
        )
        return out
