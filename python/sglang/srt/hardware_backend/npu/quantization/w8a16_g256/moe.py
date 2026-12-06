"""Online W8A16 (INT8 G256) FusedMoE method and Ascend kernel for 910B (BF16/FP16)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.hardware_backend.npu.quantization.moe_methods import _NPUMoEMethodBase
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.quantization.online_weight_loader import (
    NPUOnlineMoEWeightLoader,
)
from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.ops import (
    W8A16_C0,
    W8A16_GROUP_SIZE,
    W8A16GroupedGemmOp,
    align_w8a16_k,
    build_grouped_metadata,
    quantize_and_repack_3d,
)
from sglang.srt.layers.moe.utils import get_moe_runner_backend

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

logger = logging.getLogger(__name__)

# Process-wide shared grouped GEMM launcher (caches compiled DeepJIT plans across layers).
_SHARED_GROUPED_OP = W8A16GroupedGemmOp()


class NPUW8A16G256MoEKernel(_NPUMoEMethodBase):
    """Per-projection W8A16 INT8 G256 grouped GEMM kernel for AscendRunnerCore."""

    def __init__(self, weight_prefix: str) -> None:
        super().__init__(quant_config=None)
        self.weight_prefix = weight_prefix

    def process_weights_after_loading(
        self, layer: torch.nn.Module, weight_prefix: str
    ) -> None:
        self._validate_weight_prefix(layer, weight_prefix)
        weight = getattr(layer, f"{weight_prefix}_weight")
        orig_dtype = weight.dtype
        if orig_dtype in (torch.bfloat16, torch.float16):
            packed_w, packed_s = quantize_and_repack_3d(
                weight.data, chunk_experts=32, pad_k=True
            )
            layer.register_parameter(
                f"{weight_prefix}_weight", Parameter(packed_w, requires_grad=False)
            )
            layer.register_parameter(
                f"{weight_prefix}_weight_scale",
                Parameter(packed_s, requires_grad=False),
            )
            # Pre-allocate compact routing metadata buffer once per MoE layer (~4 KiB).
            if not hasattr(layer, "_w8a16_routing_meta"):
                num_local_experts = int(packed_w.shape[0])
                layer.register_buffer(
                    "_w8a16_routing_meta",
                    torch.empty(
                        (4 * (num_local_experts + 1),),
                        dtype=torch.int32,
                        device=packed_w.device,
                    ),
                    persistent=False,
                )
                layer._w8a16_meta_tokens_key = None
            # Precompile common decode/verify/prefill kernels for this unique (E, K, N, dtype).
            _SHARED_GROUPED_OP.precompile_common_plans(
                packed_w,
                packed_s,
                layer._w8a16_routing_meta,
                dtype=orig_dtype,
                output_dtype=orig_dtype,
            )
            if weight_prefix == "w13":
                # "bf16" selects quant_mode=-1 (unquantized float dispatch), preserving
                # both BF16 and FP16 activations through npu_moe_init_routing.
                self._set_moe_dispatch_dtype(layer, "bf16")

    def apply(
        self,
        quant_info: "AscendQuantInfo",
        hidden_states: torch.Tensor,
        expert_tokens: torch.Tensor,
        pertoken_scale: Optional[torch.Tensor],
        output_dtype: torch.dtype,
        weight_prefix: str,
        group_list_type: int,
    ) -> torch.Tensor:
        del pertoken_scale  # W8A16 keeps activations unquantized (BF16/FP16).
        weight = getattr(quant_info, f"{weight_prefix}_weight")
        weight_scale = getattr(quant_info, f"{weight_prefix}_weight_scale")
        experts = int(weight.shape[0])
        meta = getattr(quant_info, "_w8a16_routing_meta", None)
        if meta is None or meta.device != hidden_states.device:
            meta = torch.empty(
                (4 * (experts + 1),), dtype=torch.int32, device=hidden_states.device
            )
            setattr(quant_info, "_w8a16_routing_meta", meta)
            setattr(quant_info, "_w8a16_meta_tokens_key", None)

        # Build compact grouped_metadata once in w13 and reuse directly in w2
        # (same stream, same expert_tokens tensor -> saves 1 kernel launch/layer).
        tokens_key = (expert_tokens.data_ptr(), int(group_list_type))
        if weight_prefix == "w13" or getattr(
            quant_info, "_w8a16_meta_tokens_key", None
        ) != tokens_key:
            build_grouped_metadata(
                expert_tokens, meta, group_list_type=int(group_list_type)
            )
            setattr(quant_info, "_w8a16_meta_tokens_key", tokens_key)

        k_in = int(hidden_states.shape[-1])
        k_weight = int(weight.shape[2])
        if k_in != k_weight:
            if k_in > k_weight:
                raise ValueError(
                    f"W8A16 G256 {weight_prefix} input width {k_in} exceeds "
                    f"packed weight K={k_weight}"
                )
            if hidden_states.shape[0] > 0:
                hidden_states = F.pad(hidden_states, (0, k_weight - k_in))
            else:
                hidden_states = torch.empty(
                    (0, k_weight),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )

        out = _SHARED_GROUPED_OP.apply(
            hidden_states,
            weight,
            weight_scale,
            meta,
            output_dtype=output_dtype,
        )
        bias = getattr(quant_info, f"{weight_prefix}_weight_bias", None)
        if bias is not None:
            raise NotImplementedError(
                "W8A16 G256 grouped GEMM does not currently support expert bias"
            )
        return out


class NPUW8A16G256OnlineMoEMethod(UnquantizedFusedMoEMethod):
    """Online W8A16 (INT8 G256) FusedMoE method for Ascend 910B (BF16/FP16)."""

    def __init__(self, quant_config: Optional["QuantizationConfig"] = None) -> None:
        super().__init__()
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ) -> None:
        if with_bias:
            raise ValueError("W8A16 G256 MoE does not support expert bias")
        k2_pad = align_w8a16_k(intermediate_size_per_partition)
        if (
            hidden_size <= 0
            or hidden_size > 65535
            or hidden_size % W8A16_GROUP_SIZE != 0
            or intermediate_size_per_partition <= 0
            or intermediate_size_per_partition % 64 != 0
            or k2_pad > 65535
        ):
            raise ValueError(
                "W8A16 G256 MoE requires hidden_size divisible by 256 (<=65535) and "
                "intermediate_size_per_partition divisible by 64 (padded K<=65535), "
                f"got hidden={hidden_size}, "
                f"intermediate={intermediate_size_per_partition}"
            )
        original_loader = extra_weight_attrs["weight_loader"]
        loader = NPUOnlineMoEWeightLoader(layer, params_dtype, original_loader)
        with torch.device("meta"):
            super().create_weights(
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                with_bias=False,
                **{**extra_weight_attrs, "weight_loader": loader.weight_loader},
            )
        loader.register_sources()
        layer._npu_online_moe_loader = loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._npu_online_moe_loader.finish_post_load()

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ) -> None:
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            raise ValueError(
                "W8A16 G256 MoE on Ascend requires --moe-runner-backend 'auto' or "
                f"'ascend', got {backend.value!r}."
            )
        self.moe_runner_config = moe_runner_config
        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=NPUW8A16G256MoEKernel("w13"),
            w2_kernel=NPUW8A16G256MoEKernel("w2"),
        )
        self._aiter_runner = None
