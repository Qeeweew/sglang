"""Online W8A16 (INT8 G256) quantization for Ascend 910B, selected via ``--quantization w8a16_g256``."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import torch

from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.npu_mxfp4_utils import local_input_size
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

W8A16_G256_GROUP_SIZE = 256
W8A16_G256_DENSE_N_ALIGN = 128
W8A16_G256_GROUPED_N_ALIGN = 64

# Suffixes / module path tokens kept in full BF16/FP16 for numerical fidelity:
# - lm_head / embed: vocabulary boundary
# - visual / vision: image encoder (K not aligned to 256, prefill-only)
# - router gates: non-differentiable routing logits (mlp.gate, shared_expert_gate)
# - GDN decay/write gates: in_proj_ba / in_proj_a / in_proj_b (tiny N & sensitive recurrence)
# - MTP hidden projection: fc_hidden (near-identity diagonal spikes)
# - HyperConnection: fused 1C2V BF16 kernels
_DEFAULT_SKIP_SUBSTRINGS = (
    "lm_head",
    "embed_tokens",
    "visual",
    "vision_tower",
    "vision_model",
    "shared_expert_gate",
    "in_proj_ba",
    "in_proj_a",
    "in_proj_b",
    "fc_hidden",
    "hyper_connection",
)
_DEFAULT_SKIP_EXACT_LEAVES = (
    "gate",
    "router",
)


def _is_default_skipped(prefix: str) -> bool:
    if not prefix:
        return False
    for sub in _DEFAULT_SKIP_SUBSTRINGS:
        if sub in prefix:
            return True
    leaf = prefix.rsplit(".", 1)[-1]
    return leaf in _DEFAULT_SKIP_EXACT_LEAVES


def _local_output_size(layer) -> int:
    """Resolve local N before LinearBase calls create_weights."""
    from sglang.srt.distributed.utils import get_group_rank_size
    from sglang.srt.layers.linear import ColumnParallelLinear

    if isinstance(layer, ColumnParallelLinear) and layer.tp_group is not None:
        _, tp_size = get_group_rank_size(layer.tp_group)
        return layer.output_size // tp_size
    return layer.output_size


class NpuW8A16G256Config(QuantizationConfig):
    """Online INT8 G256 weight-only quantization (BF16/FP16 activations) on Ascend 910B."""

    def __init__(
        self,
        ignored_layers: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__()
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}

    @classmethod
    def get_name(cls) -> str:
        return "w8a16_g256"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.half]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return []

    @classmethod
    def from_config(cls, config: Dict) -> NpuW8A16G256Config:
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert"], None
        )
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        return cls(
            ignored_layers=ignored_layers,
            packed_modules_mapping=packed_modules_mapping,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            VocabParallelEmbedding,
        )

        if isinstance(layer, (VocabParallelEmbedding, ParallelLMHead)):
            return None

        if isinstance(layer, LinearBase):
            if _is_default_skipped(prefix) or is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            local_k = local_input_size(layer)
            local_n = _local_output_size(layer)
            if (
                local_k <= 0
                or local_k > 65535
                or local_k % W8A16_G256_GROUP_SIZE != 0
                or local_n <= 0
                or local_n % W8A16_G256_DENSE_N_ALIGN != 0
            ):
                logger.debug(
                    "w8a16_g256: keeping %s unquantized (local N=%d, K=%d).",
                    prefix,
                    local_n,
                    local_k,
                )
                return UnquantizedLinearMethod()
            if is_npu():
                from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.linear import (
                    NPUW8A16G256LinearMethod,
                )

                return NPUW8A16G256LinearMethod(self)
            raise NotImplementedError(
                "w8a16_g256 is currently implemented only for the Ascend NPU backend."
            )

        if isinstance(layer, FusedMoE):
            if _is_default_skipped(prefix) or is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)
            h = getattr(layer, "hidden_size", 0)
            inter = getattr(layer, "intermediate_size_per_partition", 0)
            inter_k_pad = (
                ((inter + W8A16_G256_GROUP_SIZE - 1) // W8A16_G256_GROUP_SIZE)
                * W8A16_G256_GROUP_SIZE
                if inter > 0
                else 0
            )
            if (
                h <= 0
                or h > 65535
                or h % W8A16_G256_GROUP_SIZE != 0
                or h % W8A16_G256_GROUPED_N_ALIGN != 0
                or inter < W8A16_G256_GROUP_SIZE
                or inter_k_pad > 65535
                or inter % W8A16_G256_GROUPED_N_ALIGN != 0
                or (2 * inter) % W8A16_G256_GROUPED_N_ALIGN != 0
                or getattr(layer, "with_bias", False)
            ):
                logger.warning(
                    "w8a16_g256: keeping MoE %s unquantized (hidden=%d, local_inter=%d).",
                    prefix,
                    h,
                    inter,
                )
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)
            if is_npu():
                from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
                    NPUW8A16G256OnlineMoEMethod,
                )

                return NPUW8A16G256OnlineMoEMethod(self)
            raise NotImplementedError(
                "w8a16_g256 FusedMoE is currently implemented only for the Ascend NPU backend."
            )

        return None

    def get_scaled_act_names(self) -> List[str]:
        return []
