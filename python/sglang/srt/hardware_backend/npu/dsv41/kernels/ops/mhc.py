"""DeepJIT Ascend C mHC specialized to actual geometry with stable stream rings.

``previous_pre`` belongs to the preceding connection. Projection/statistics
remain IEEE FP32; state handoffs explicitly round to BF16.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401
from sglang.srt.hardware_backend.npu.dsv41.kernels.config import V41
from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import (
    check_tensor,
    load_library,
    require_disjoint,
)

# arch2201 DMA block/Vector repeat widths, matching native/params.h.
_FP32_BYTES = torch.finfo(torch.float32).bits // 8
_VECTOR_ELEMENTS = 256 // _FP32_BYTES
_BLOCK_ELEMENTS = 32 // _FP32_BYTES
_WIDTH_ALIGNMENT = 2 * _VECTOR_ELEMENTS
_WIDTH_CAPACITY = 2 * _VECTOR_ELEMENTS**2


class Triplet(NamedTuple):
    pre: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class PreResult(NamedTuple):
    input: torch.Tensor
    triplet: Triplet


class MegaResult(NamedTuple):
    updated: torch.Tensor
    output: torch.Tensor
    triplet: Triplet


def _residual(value):
    if (
        not isinstance(value, torch.Tensor)
        or value.dtype != torch.bfloat16
        or value.ndim != 3
        or value.device.type != "npu"
        or not value.is_contiguous()
    ):
        raise ValueError(
            "residual must be contiguous BF16 [rows,branches,width] on an NPU"
        )
    m, b, h = value.shape
    if (
        not 1 <= b <= _BLOCK_ELEMENTS
        or h <= 0
        or h % _WIDTH_ALIGNMENT
        or h > _WIDTH_CAPACITY
    ):
        raise ValueError(
            "mHC branches must fit one FP32 block; width must be128-aligned and <=8192"
        )
    return m, value.device


def _require_v41(residual, op_name):
    b, h = residual.shape[1:]
    if (b, h) != (V41.mhc_streams, V41.hidden):
        raise ValueError(
            f"{op_name} requires B={V41.mhc_streams}, H={V41.hidden}; got B={b}, H={h}"
        )
    return b, h


def _make_triplet(m, b, device, triplet):
    if triplet is None:
        return Triplet(
            torch.empty((m, b), dtype=torch.float32, device=device),
            torch.empty((m, b), dtype=torch.float32, device=device),
            torch.empty((m, b, b), dtype=torch.float32, device=device),
        )
    return triplet


class MHC:
    def __init__(self, *, rms_eps=1e-20):
        self.rms_eps = float(rms_eps)
        if not math.isfinite(self.rms_eps) or self.rms_eps <= 0:
            raise ValueError("mHC RMS epsilon must be positive and finite")
        self.native = load_library()
        self.combine_kernel = self._combine_call
        self.post_kernel = self._post_call
        self.collapse_kernel = self._collapse_call
        self.mean_kernel = self._mean_call
        self.stats_kernel = self._stats_call
        self.mega_kernel = self._mega_call
        self._prepared = set()

    def _call(self, operation, *args):
        geometry = tuple(
            (value.device, value.dtype, tuple(value.shape), tuple(value.stride()))
            if isinstance(value, torch.Tensor)
            else value
            for value in args
        )
        # epsilon is numerical policy and mean column a per-call selector;
        # neither changes the device code or its physical output stride.
        if operation in ("mhc_stats", "mhc_mean", "mhc_mega"):
            geometry = geometry[:-1]
        key = (operation, geometry)
        if key not in self._prepared:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "warm the complete mHC call with actual tensors before capture"
                )
            getattr(self.native, "prepare_" + operation)(*args)
            self._prepared.add(key)
        getattr(self.native, operation)(*args)

    def _stats_call(self, *, Residual, Fn, Scale, Base, Pre, Post, Comb):
        self._call(
            "mhc_stats",
            Residual,
            Fn,
            Scale,
            Base,
            Pre,
            Post,
            Comb,
            self.rms_eps,
        )

    def _combine_call(self, *, Residual, PreviousPre, NormWeight, Out, Initial):
        self._call("mhc_combine", Residual, PreviousPre, NormWeight, Out, bool(Initial))

    def _collapse_call(self, *, Residual, PreviousPre, Out):
        self._call("mhc_combine", Residual, PreviousPre, None, Out, False)

    def _post_call(self, *, X, Residual, Post, Comb, Out):
        self._call("mhc_post", X, Residual, Post, Comb, Out)

    def _mean_call(self, *, Residual, Packed, Column):
        self._call("mhc_mean", Residual, Packed, Column)

    def _mega_call(
        self,
        *,
        X,
        Residual,
        Pre,
        Post,
        Comb,
        NormWeight,
        Fn,
        Scale,
        Base,
        Updated,
        Out,
        NextPre,
        NextPost,
        NextComb,
    ):
        b = Residual.shape[1]
        self._call(
            "mhc_mega",
            X,
            Residual,
            Pre,
            Post,
            Comb.view(-1, b, b),
            NormWeight,
            Fn,
            Scale,
            Base,
            Updated,
            Out,
            NextPre,
            NextPost,
            NextComb,
            self.rms_eps,
        )

    def stats(self, residual, fn, scale, base, *, triplet=None):
        m, device = _residual(residual)
        b, h = _require_v41(residual, "mhc_stats")
        cols = b * (b + 2)
        check_tensor(fn, torch.float32, (cols, b * h), device, "fn")
        check_tensor(scale, torch.float32, (3,), device, "scale")
        check_tensor(base, torch.float32, (cols,), device, "base")
        triplet = _make_triplet(m, b, device, triplet)
        for value, shape, name in (
            (triplet.pre, (m, b), "pre"),
            (triplet.post, (m, b), "post"),
            (triplet.comb, (m, b, b), "comb"),
        ):
            check_tensor(value, torch.float32, shape, device, name)
        require_disjoint((*triplet,), (residual, fn, scale, base))
        if m:
            self.stats_kernel(
                Residual=residual,
                Fn=fn,
                Scale=scale,
                Base=base,
                Pre=triplet.pre,
                Post=triplet.post,
                Comb=triplet.comb,
            )
        return triplet

    def combine(self, residual, previous_pre, norm_weight, *, out=None):
        m, device = _residual(residual)
        b, h = residual.shape[1:]
        check_tensor(norm_weight, torch.float32, (h,), device, "norm_weight")
        initial = previous_pre is None
        if initial:
            previous_pre = torch.empty((m, b), dtype=torch.float32, device=device)
        else:
            check_tensor(previous_pre, torch.float32, (m, b), device, "previous_pre")
        out = (
            torch.empty((m, h), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, h), device, "out")
        require_disjoint((out,), (residual, previous_pre, norm_weight))
        if m:
            self.combine_kernel(
                Residual=residual,
                PreviousPre=previous_pre,
                NormWeight=norm_weight,
                Out=out,
                Initial=initial,
            )
        return out

    def pre(
        self,
        residual,
        fn,
        scale,
        base,
        norm_weight,
        previous_pre=None,
        *,
        triplet=None,
        out=None,
    ):
        return PreResult(
            self.combine(residual, previous_pre, norm_weight, out=out),
            self.stats(residual, fn, scale, base, triplet=triplet),
        )

    def post(self, x, residual, post, comb, *, out=None):
        m, device = _residual(residual)
        b, h = residual.shape[1:]
        for value, dtype, shape, name in (
            (x, torch.bfloat16, (m, h), "x"),
            (post, torch.float32, (m, b), "post"),
            (comb, torch.float32, (m, b, b), "comb"),
        ):
            check_tensor(value, dtype, shape, device, name)
        out = torch.empty_like(residual) if out is None else out
        check_tensor(out, torch.bfloat16, (m, b, h), device, "out")
        require_disjoint((out,), (x, residual, post, comb))
        if m:
            self.post_kernel(X=x, Residual=residual, Post=post, Comb=comb, Out=out)
        return out

    def head(self, residual, last_pre, norm_weight, *, out=None):
        if last_pre is None:
            raise ValueError("head requires the last connection's pre")
        return self.combine(residual, last_pre, norm_weight, out=out)

    def mega(
        self,
        x,
        residual,
        pre,
        post,
        comb,
        norm_weight,
        fn,
        scale,
        base,
        *,
        updated=None,
        out=None,
        triplet=None,
    ):
        m, device = _residual(residual)
        b, h = _require_v41(residual, "mhc_mega")
        cols = b * (b + 2)
        for value, dtype, shape, name in (
            (x, torch.bfloat16, (m, h), "x"),
            (pre, torch.float32, (m, b), "pre"),
            (post, torch.float32, (m, b), "post"),
            (comb, torch.float32, (m, b, b), "comb"),
            (norm_weight, torch.float32, (h,), "norm_weight"),
            (fn, torch.float32, (cols, b * h), "fn"),
            (scale, torch.float32, (3,), "scale"),
            (base, torch.float32, (cols,), "base"),
        ):
            check_tensor(value, dtype, shape, device, name)
        updated = torch.empty_like(residual) if updated is None else updated
        out = x.new_empty((m, h)) if out is None else out
        triplet = _make_triplet(m, b, device, triplet)
        check_tensor(updated, torch.bfloat16, (m, b, h), device, "updated")
        check_tensor(out, torch.bfloat16, (m, h), device, "out")
        check_tensor(triplet.pre, torch.float32, (m, b), device, "next_pre")
        check_tensor(triplet.post, torch.float32, (m, b), device, "next_post")
        check_tensor(triplet.comb, torch.float32, (m, b, b), device, "next_comb")
        require_disjoint(
            (updated, out, *triplet),
            (x, residual, pre, post, comb, norm_weight, fn, scale, base),
        )
        if m:
            self.mega_kernel(
                X=x,
                Residual=residual,
                Pre=pre,
                Post=post,
                Comb=comb,
                NormWeight=norm_weight,
                Fn=fn,
                Scale=scale,
                Base=base,
                Updated=updated,
                Out=out,
                NextPre=triplet.pre,
                NextPost=triplet.post,
                NextComb=triplet.comb,
            )
        return MegaResult(updated, out, triplet)

    def mean_packed(self, residual, packed, column):
        m, device = _residual(residual)
        h = residual.shape[2]
        if (
            not isinstance(column, int)
            or packed.ndim != 2
            or packed.shape[1] % h
            or not 0 <= column < packed.shape[1] // h
        ):
            raise ValueError(
                "capture column must index a complete hidden-width packed segment"
            )
        check_tensor(packed, torch.bfloat16, (m, packed.shape[1]), device, "packed")
        require_disjoint((packed,), (residual,))
        if m:
            self.mean_kernel(Residual=residual, Packed=packed, Column=column)
        return packed[:, column * h : (column + 1) * h]

    def collapse(self, residual, last_pre, *, out=None):
        if residual.ndim == 2 and last_pre.ndim == 2 and last_pre.shape[1] > 0:
            branches = last_pre.shape[1]
            if residual.shape[1] % branches == 0:
                residual = residual.view(
                    residual.shape[0], branches, residual.shape[1] // branches
                )
        m, device = _residual(residual)
        b, h = residual.shape[1:]
        check_tensor(last_pre, torch.float32, (m, b), device, "last_pre")
        out = (
            torch.empty((m, h), dtype=torch.bfloat16, device=device)
            if out is None
            else out
        )
        check_tensor(out, torch.bfloat16, (m, h), device, "out")
        require_disjoint((out,), (residual, last_pre))
        if m:
            self.collapse_kernel(Residual=residual, PreviousPre=last_pre, Out=out)
        return out
