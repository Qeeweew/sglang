"""DeepJIT Ascend C RMSNorm."""

import math
from functools import partial

import torch

from sglang.kernels.jit.ascend.runtime.native import load_library

# arch2201 Vector repeat is 256 bytes; a two-level r64 tree covers one
# panel of VECTOR_ELEMENTS**2 FP32 elements. Native binding rechecks the budget.
_FP32_BYTES = torch.finfo(torch.float32).bits // 8
_VECTOR_ELEMENTS = 256 // _FP32_BYTES
_REDUCTION_PANEL_ELEMENTS = _VECTOR_ELEMENTS**2


class RMSNorm:
    def __init__(self, *, dimension=5120, epsilon=1e-20):
        if (
            dimension <= 0
            or dimension > 2 * _REDUCTION_PANEL_ELEMENTS
            or dimension % _VECTOR_ELEMENTS
            or (
                dimension > _REDUCTION_PANEL_ELEMENTS
                and dimension % (2 * _VECTOR_ELEMENTS)
            )
        ):
            raise ValueError(
                "RMSNorm dimension requires complete arch22 reduction panels"
            )
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("RMSNorm epsilon must be positive and finite")
        self.d, self.epsilon = dimension, float(epsilon)
        library = load_library()
        self._native, self._prepare = library.rms_norm, library.prepare_rms_norm
        self._prepared_shapes = set()

    def bind(self, x, weight, *, out):
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError("RMSNorm input width differs from dimension")
        key = (x.device, x.shape[0])
        if key not in self._prepared_shapes:
            self._prepare(x, weight, out, self.epsilon)
            self._prepared_shapes.add(key)
        return partial(self._native, x, weight, out, self.epsilon)

    def __call__(self, x, weight, *, out=None):
        out = torch.empty_like(x) if out is None else out
        self.bind(x, weight, out=out)()
        return out
