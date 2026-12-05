"""Online W8A16 (INT8 G256) LinearMethod for Ascend 910B (BF16/FP16)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
from torch.nn.parameter import Parameter

from sglang.srt.hardware_backend.npu.quantization.linear_utils import (
    create_unquantized_linear_weight,
)
from sglang.srt.hardware_backend.npu.quantization.online_weight_loader import (
    NPUOnlineDenseWeightLoader,
)
from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.ops import (
    W8A16_GROUP_SIZE,
    W8A16DenseOp,
    quantize_and_repack_2d,
)
from sglang.srt.layers.quantization.base_config import LinearMethodBase

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

logger = logging.getLogger(__name__)

# Process-wide shared dense launcher (shares compiled DeepJIT plans across layers).
_SHARED_DENSE_OP = W8A16DenseOp()


class NPUW8A16G256LinearMethod(LinearMethodBase):
    """Streamingly quantize BF16/FP16 dense/shared weights to INT8 G256 N16 on load."""

    def __init__(self, quant_config: Optional["QuantizationConfig"] = None) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        n = sum(output_partition_sizes)
        k = input_size_per_partition
        if k % W8A16_GROUP_SIZE != 0 or n % 128 != 0 or k > 65535:
            raise ValueError(
                f"W8A16 G256 dense requires K%256==0 (K<=65535) and N%128==0, "
                f"got N={n}, K={k}"
            )
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"W8A16 G256 dense requires BF16/FP16 weights, got {params_dtype}"
            )
        loader = NPUOnlineDenseWeightLoader(
            layer,
            params_dtype,
            extra_weight_attrs.get("weight_loader"),
            lambda: self._quantize_weights(layer),
        )
        with torch.device("meta"):
            create_unquantized_linear_weight(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                params_dtype,
                **{**extra_weight_attrs, "weight_loader": loader.weight_loader},
            )
        loader.register_source(layer.weight)
        layer._npu_online_dense_loader = loader

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        weight_fp = layer.weight.data
        if weight_fp.dtype not in (torch.bfloat16, torch.float16):
            weight_fp = weight_fp.to(torch.bfloat16)
        orig_dtype = weight_fp.dtype
        packed_w, packed_s = quantize_and_repack_2d(weight_fp)
        layer.weight = Parameter(packed_w, requires_grad=False)
        layer.register_parameter(
            "w8a16_scale", Parameter(packed_s, requires_grad=False)
        )
        _SHARED_DENSE_OP.precompile_common_plans(
            packed_w, packed_s, dtype=orig_dtype, output_dtype=orig_dtype
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._npu_online_dense_loader.finish_post_load()

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = _SHARED_DENSE_OP.apply(x, layer.weight, layer.w8a16_scale)
        if bias is not None:
            out.add_(bias)
        return out
