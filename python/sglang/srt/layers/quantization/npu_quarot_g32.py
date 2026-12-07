"""Calibration-free QuaRot H32 + signed INT4 G32 W4A8 QuantizationConfig for Ascend 910B."""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import torch

from sglang.srt.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

QUAROT_G32_FORMAT = "quarot_h32_int4_g32_v1"


def _env_dense_w8a16() -> bool:
    return os.environ.get("SGLANG_QUAROT_G32_DENSE_W8A16", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _env_mtp_w8a16() -> bool:
    return os.environ.get("SGLANG_QUAROT_G32_MTP_W8A16", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _is_mtp_prefix(prefix: str) -> bool:
    return prefix.startswith("mtp.") or ".mtp." in prefix


class QuaRotG32Config(QuantizationConfig):
    """QuaRot H32 + signed INT4 G32 W4A8 MoE config with online W8A16 G256 for MTP/dense."""

    def __init__(
        self,
        *,
        quarot_format: str = QUAROT_G32_FORMAT,
        interleaved: bool = True,
        input_sign_folded: bool = False,
        mid_sign_folded: bool = True,
        mid_hadamard: int = 32,
        dense_w8a16: Optional[bool] = None,
        mtp_w8a16: Optional[bool] = None,
        ignored_layers: Optional[List[str]] = None,
        packed_modules_mapping: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__()
        if quarot_format != QUAROT_G32_FORMAT:
            raise ValueError(
                f"unsupported quarot_g32_format={quarot_format!r}, expected {QUAROT_G32_FORMAT!r}"
            )
        if input_sign_folded:
            raise ValueError(
                "QuaRotG32Config currently expects input_sign_folded=False (untouched router/HC)"
            )
        mid_hadamard = int(mid_hadamard)
        if mid_hadamard not in (32, 128):
            raise ValueError(
                f"unsupported quarot_g32_mid_hadamard={mid_hadamard}, expected 32 or 128"
            )
        self.quarot_format = quarot_format
        self.interleaved = bool(interleaved)
        self.input_sign_folded = bool(input_sign_folded)
        self.mid_sign_folded = bool(mid_sign_folded)
        self.mid_hadamard = mid_hadamard
        self.dense_w8a16 = (
            (_env_dense_w8a16() and is_npu())
            if dense_w8a16 is None
            else bool(dense_w8a16)
        )
        self.mtp_w8a16 = (
            (_env_mtp_w8a16() and is_npu())
            if mtp_w8a16 is None
            else bool(mtp_w8a16)
        )
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}
        self._dense_w8a16_config = None
        if self.dense_w8a16:
            from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config

            self._dense_w8a16_config = NpuW8A16G256Config(
                ignored_layers=self.ignored_layers,
                packed_modules_mapping=self.packed_modules_mapping,
            )
        self._mtp_w8a16_config = None
        if self.mtp_w8a16:
            if self._dense_w8a16_config is not None:
                self._mtp_w8a16_config = self._dense_w8a16_config
            else:
                from sglang.srt.layers.quantization.npu_w8a16_g256 import (
                    NpuW8A16G256Config,
                )

                self._mtp_w8a16_config = NpuW8A16G256Config(
                    ignored_layers=self.ignored_layers,
                    packed_modules_mapping=self.packed_modules_mapping,
                )

    @classmethod
    def get_name(cls) -> str:
        return "quarot_g32"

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
    def from_config(cls, config: Dict) -> "QuaRotG32Config":
        hf_config = config.get("hf_config")
        text_cfg = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None

        def _get(key: str, default):
            if key in config and config[key] is not None:
                return config[key]
            if text_cfg is not None and hasattr(text_cfg, key):
                val = getattr(text_cfg, key)
                if val is not None:
                    return val
            return default

        default_interleaved = True
        if text_cfg is not None and hasattr(text_cfg, "moe_intermediate_size"):
            inter = getattr(text_cfg, "moe_intermediate_size")
            if inter is not None:
                default_interleaved = (int(inter) % 256) == 0

        quarot_format = _get("quarot_g32_format", QUAROT_G32_FORMAT)
        interleaved = bool(_get("quarot_g32_interleaved", default_interleaved))
        input_sign_folded = bool(_get("quarot_g32_input_sign_folded", False))
        mid_sign_folded = bool(_get("quarot_g32_mid_sign_folded", True))
        mid_hadamard = int(_get("quarot_g32_mid_hadamard", 32))
        dense_w8a16 = config.get("dense_w8a16", None)
        if dense_w8a16 is None and text_cfg is not None:
            dense_w8a16 = getattr(text_cfg, "quarot_g32_dense_w8a16", None)
        mtp_w8a16 = config.get("mtp_w8a16", None)
        if mtp_w8a16 is None and text_cfg is not None:
            mtp_w8a16 = getattr(text_cfg, "quarot_g32_mtp_w8a16", None)

        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert"], None
        )
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        return cls(
            quarot_format=quarot_format,
            interleaved=interleaved,
            input_sign_folded=input_sign_folded,
            mid_sign_folded=mid_sign_folded,
            mid_hadamard=mid_hadamard,
            dense_w8a16=dense_w8a16,
            mtp_w8a16=mtp_w8a16,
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
            if _is_mtp_prefix(prefix):
                if self._mtp_w8a16_config is not None:
                    return self._mtp_w8a16_config.get_quant_method(layer, prefix)
                return UnquantizedLinearMethod()
            if self._dense_w8a16_config is not None:
                return self._dense_w8a16_config.get_quant_method(layer, prefix)
            return UnquantizedLinearMethod()

        if isinstance(layer, FusedMoE):
            if is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)
            if _is_mtp_prefix(prefix):
                if self._mtp_w8a16_config is not None:
                    return self._mtp_w8a16_config.get_quant_method(layer, prefix)
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)
            if is_npu():
                from sglang.srt.hardware_backend.npu.quantization.quarot_g32.moe import (
                    NPUQuaRotG32MoEMethod,
                )

                return NPUQuaRotG32MoEMethod(self)
            raise NotImplementedError(
                "quarot_g32 FusedMoE is currently implemented only for the Ascend NPU backend."
            )

        return None

    def get_scaled_act_names(self) -> List[str]:
        return []
