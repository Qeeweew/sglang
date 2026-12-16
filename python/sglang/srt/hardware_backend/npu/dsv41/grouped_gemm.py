"""SRT stream-local G32 workspace and invocation."""

import torch


class G32GroupedGemm:
    """Routed projection using the token codes shared with the TP1 expert."""

    def __init__(self, k, n, *, device):
        from sglang.kernels.jit.ascend.runtime.native import load_library

        self.device = device
        library = load_library()
        self.op = library.int4_g32_a8
        self.scratch_bytes = library.int4_g32_a8_scratch(k, n, device.index)

    def _workspace(self, x):
        from sglang.srt.runtime_context import get_buffer

        stream = torch.npu.current_stream(self.device)
        return get_buffer(
            f"dsv41.int4_g32_a8.{self.device}.{stream.npu_stream}.{self.scratch_bytes}",
            lambda: x.new_empty(self.scratch_bytes, dtype=torch.uint8),
        )

    def from_quantized(self, quantized, scale, weights, routing, *, out):
        self.op(quantized, *weights, scale, routing, out, self._workspace(quantized))
