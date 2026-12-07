"""Calibration-free QuaRot H32 + signed INT4 G32 W4A8 FusedMoE method for Ascend 910B."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Optional

import torch
from torch.nn.parameter import Parameter

from sglang.srt.hardware_backend.npu.quantization.quarot_g32.ops import (
    QuaRotG32MoEOp,
    pack_g32_experts_into,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.quantization.quarot_g32.config import (
        QuaRotG32Config,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput

logger = logging.getLogger(__name__)

_SHARED_QUAROT_G32_OP = QuaRotG32MoEOp()


def _env_host_mapped_vram() -> bool:
    return os.environ.get("SGLANG_QUAROT_G32_HOST_MAPPED_VRAM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class NPUQuaRotG32MoEMethod(FusedMoEMethodBase):
    """Load INT4 G32 expert tensors, repack on CPU in bounded chunks, and run 1C2V W4A8 MoE."""

    def __init__(self, quant_config: "QuaRotG32Config") -> None:
        super().__init__()
        self.quant_config = quant_config
        self.interleaved = bool(quant_config.interleaved)
        self.mid_hadamard = int(getattr(quant_config, "mid_hadamard", 32))
        self.swiglu_limit: float = 0.0
        self.runner = None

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
            raise ValueError("QuaRot G32 MoE does not support expert bias")
        if params_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"QuaRot G32 MoE requires BF16/FP16 activations, got {params_dtype}"
            )
        if hidden_size < 256 or hidden_size > 8192 or hidden_size % 64 != 0:
            raise ValueError(f"unsupported QuaRot G32 hidden_size={hidden_size}")
        if (
            intermediate_size_per_partition < 256
            or intermediate_size_per_partition > 5120
            or intermediate_size_per_partition % 64 != 0
        ):
            raise ValueError(
                f"unsupported QuaRot G32 intermediate_size_per_partition={intermediate_size_per_partition}"
            )
        if self.interleaved and intermediate_size_per_partition % 256 != 0:
            raise ValueError(
                f"QuaRot G32 interleaved=True requires local intermediate % 256 == 0, "
                f"got {intermediate_size_per_partition}"
            )
        if intermediate_size_per_partition % self.mid_hadamard != 0:
            raise ValueError(
                f"QuaRot G32 mid_hadamard={self.mid_hadamard} requires local intermediate % "
                f"{self.mid_hadamard} == 0, got {intermediate_size_per_partition}"
            )

        device = torch.device("npu", torch.npu.current_device())
        e_local = int(num_experts)
        h = int(hidden_size)
        i_local = int(intermediate_size_per_partition)
        i_global = int(extra_weight_attrs.get("moe_intermediate_size", i_local))
        ep_rank = int(getattr(layer, "moe_ep_rank", 0))
        tp_rank = int(getattr(layer, "moe_tp_rank", 0))
        tp_size = int(getattr(layer, "moe_tp_size", 1))
        if i_global != tp_size * i_local:
            raise ValueError(
                f"inconsistent QuaRot G32 TP geometry: global_i={i_global}, tp={tp_size}, local_i={i_local}"
            )

        layer._quarot_meta = {
            "e_local": e_local,
            "h": h,
            "i_local": i_local,
            "i_global": i_global,
            "first_expert": ep_rank * e_local,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "params_dtype": params_dtype,
            "pending": {},
            "loaded": {"w13": False, "w2": False},
        }

        # Allocate ONLY final compressed 1C2V G32 payloads (HBM resident by default, or
        # zero-copy ACL_HOST_REG_MAPPED HostBuffer when SGLANG_QUAROT_G32_HOST_MAPPED_VRAM=1).
        if _env_host_mapped_vram():
            from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.engram import (
                HostBuffer,
            )

            dev_idx = device.index if device.index is not None else torch.npu.current_device()
            hb_w13_w = HostBuffer((e_local, (2 * i_local) * h // 2), device=dev_idx)
            hb_w13_f = HostBuffer((e_local, (2 * i_local) * h // 32), device=dev_idx)
            hb_w13_c = HostBuffer((e_local, (2 * i_local) * 4), device=dev_idx)
            hb_w2_w = HostBuffer((e_local, h * i_local // 2), device=dev_idx)
            hb_w2_f = HostBuffer((e_local, h * i_local // 32), device=dev_idx)
            hb_w2_c = HostBuffer((e_local, h * 4), device=dev_idx)
            layer._quarot_host_buffers = (
                hb_w13_w,
                hb_w13_f,
                hb_w13_c,
                hb_w2_w,
                hb_w2_f,
                hb_w2_c,
            )
            w13_packed = hb_w13_w.tensor
            w13_factors = hb_w13_f.tensor
            w13_channel = hb_w13_c.tensor.view(torch.float32).view(e_local, 2 * i_local)
            w13_channel.fill_(1.0)
            w2_packed = hb_w2_w.tensor
            w2_factors = hb_w2_f.tensor
            w2_channel = hb_w2_c.tensor.view(torch.float32).view(e_local, h)
            w2_channel.fill_(1.0)
            layer._quarot_meta["host_mapped_vram"] = True
        else:
            w13_packed = torch.empty((e_local, (2 * i_local) * h // 2), dtype=torch.uint8, device=device)
            w13_factors = torch.empty((e_local, (2 * i_local) * h // 32), dtype=torch.uint8, device=device)
            w13_channel = torch.ones((e_local, 2 * i_local), dtype=torch.float32, device=device)

            w2_packed = torch.empty((e_local, h * i_local // 2), dtype=torch.uint8, device=device)
            w2_factors = torch.empty((e_local, h * i_local // 32), dtype=torch.uint8, device=device)
            w2_channel = torch.ones((e_local, h), dtype=torch.float32, device=device)
            layer._quarot_meta["host_mapped_vram"] = False

        def _make_loader(target_layer: torch.nn.Module):
            def _weight_loader(
                param: torch.nn.Parameter,
                loaded_weight: torch.Tensor,
                weight_name: str = "",
                shard_id: Optional[str] = None,
                expert_id: Optional[int] = None,
                **kwargs,
            ) -> None:
                del param, expert_id, kwargs
                self._load_projection_tensor(
                    target_layer, loaded_weight, weight_name, shard_id
                )

            return _weight_loader

        loader = _make_loader(layer)
        for pname, tensor in (
            ("w13_weight", w13_packed),
            ("w13_weight_scale", w13_factors),
            ("w2_weight", w2_packed),
            ("w2_weight_scale", w2_factors),
        ):
            p = Parameter(tensor, requires_grad=False)
            p.weight_loader = loader
            layer.register_parameter(pname, p)

        layer.register_buffer("w13_channel_scale", w13_channel, persistent=False)
        layer.register_buffer("w2_channel_scale", w2_channel, persistent=False)

    def _load_projection_tensor(
        self,
        layer: torch.nn.Module,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: Optional[str],
    ) -> None:
        meta = layer._quarot_meta
        raw = loaded_weight.detach()
        if raw.device.type != "cpu":
            raw = raw.cpu()
        raw = raw.view(torch.uint8)
        if raw.ndim != 3:
            raise ValueError(
                f"QuaRot G32 expects 3D packed checkpoint tensor for {weight_name}, got {tuple(raw.shape)}"
            )

        if shard_id is None:
            if "w13_weight_scale" in weight_name or "gate_up_proj.scale" in weight_name:
                shard_id = "w13_scale"
            elif "w13_weight" in weight_name or "gate_up_proj.weight" in weight_name:
                shard_id = "w13_weight"
            elif "w2_weight_scale" in weight_name or "down_proj.scale" in weight_name:
                shard_id = "w2_scale"
            elif "w2_weight" in weight_name or "down_proj.weight" in weight_name:
                shard_id = "w2_weight"
            else:
                raise ValueError(f"cannot infer QuaRot G32 shard_id for {weight_name}")

        first = meta["first_expert"]
        e_local = meta["e_local"]
        h = meta["h"]
        i_local = meta["i_local"]
        i_global = meta["i_global"]
        tp_rank = meta["tp_rank"]
        tp_size = meta["tp_size"]

        local_raw = raw[first : first + e_local]
        if local_raw.shape[0] != e_local:
            raise ValueError(
                f"checkpoint expert slice [{first}:{first + e_local}] out of bounds for {tuple(raw.shape)}"
            )

        is_w13 = shard_id.startswith("w13")
        is_scale = shard_id.endswith("scale")
        proj = "w13" if is_w13 else "w2"
        kind = "scale" if is_scale else "weight"

        if is_w13:
            exp_cols = h // 32 + 4 if is_scale else h // 2
            if tuple(local_raw.shape) != (e_local, 2 * i_global, exp_cols):
                raise ValueError(
                    f"unexpected {shard_id} shape {tuple(local_raw.shape)}, "
                    f"expected {(e_local, 2 * i_global, exp_cols)}"
                )
            if tp_size > 1:
                lo, hi = tp_rank * i_local, (tp_rank + 1) * i_local
                local_raw = (
                    local_raw.view(e_local, 2, i_global, exp_cols)[:, :, lo:hi, :]
                    .reshape(e_local, 2 * i_local, exp_cols)
                    .contiguous()
                )
            else:
                local_raw = local_raw.contiguous()
        else:
            exp_cols = i_global // 32 + 4 if is_scale else i_global // 2
            if tuple(local_raw.shape) != (e_local, h, exp_cols):
                raise ValueError(
                    f"unexpected {shard_id} shape {tuple(local_raw.shape)}, "
                    f"expected {(e_local, h, exp_cols)}"
                )
            if tp_size > 1:
                lo, hi = tp_rank * i_local, (tp_rank + 1) * i_local
                if is_scale:
                    local_raw = torch.cat(
                        (local_raw[:, :, lo // 32 : hi // 32], local_raw[:, :, -4:]),
                        dim=-1,
                    ).contiguous()
                else:
                    local_raw = local_raw[:, :, lo // 2 : hi // 2].contiguous()
            else:
                local_raw = local_raw.contiguous()

        pending = meta["pending"]
        slot = pending.setdefault(proj, {})
        slot[kind] = local_raw
        if "weight" in slot and "scale" in slot:
            if proj == "w13":
                pack_g32_experts_into(
                    slot["weight"],
                    slot["scale"],
                    layer.w13_weight.data,
                    layer.w13_weight_scale.data,
                    layer.w13_channel_scale.data,
                    chunk_experts=32,
                )
            else:
                pack_g32_experts_into(
                    slot["weight"],
                    slot["scale"],
                    layer.w2_weight.data,
                    layer.w2_weight_scale.data,
                    layer.w2_channel_scale.data,
                    chunk_experts=32,
                )
            pending.pop(proj, None)
            meta["loaded"][proj] = True

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ) -> None:
        if (
            not moe_runner_config.is_gated
            or moe_runner_config.activation != "silu"
            or moe_runner_config.apply_router_weight_on_input
        ):
            raise ValueError(
                "QuaRot G32 MoE requires output-weighted gated SiLU activation"
            )
        self.moe_runner_config = moe_runner_config
        limit = getattr(moe_runner_config, "swiglu_limit", None)
        self.swiglu_limit = float(limit) if limit is not None and limit > 0 else 0.0
        self.runner = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        meta = layer._quarot_meta
        if meta["pending"]:
            raise RuntimeError(
                f"incomplete QuaRot G32 expert weights: pending={list(meta[pending].keys())}"
            )
        if not (meta["loaded"]["w13"] and meta["loaded"]["w2"]):
            # DummyModelLoader path (no checkpoint weights fed): keep unit scales safe for warmup.
            layer.w13_channel_scale.fill_(1.0)
            layer.w2_channel_scale.fill_(1.0)
            layer.w13_weight.zero_()
            layer.w13_weight_scale.zero_()
            layer.w2_weight.zero_()
            layer.w2_weight_scale.zero_()

        top_k = int(getattr(layer, "top_k", 8))
        npu_device = (
            torch.device("npu", torch.npu.current_device())
            if layer.w13_weight.device.type == "cpu"
            else layer.w13_weight.device
        )
        _SHARED_QUAROT_G32_OP.precompile(
            device=npu_device,
            hidden_size=meta["h"],
            intermediate_size=meta["i_local"],
            num_local_experts=meta["e_local"],
            top_k=top_k,
            dtype=meta["params_dtype"],
            interleaved=self.interleaved,
            swiglu_limit=self.swiglu_limit,
            mid_hadamard=self.mid_hadamard,
            w13_weights=(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w13_channel_scale.data,
            ),
            w2_weights=(
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                layer.w2_channel_scale.data,
            ),
        )

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "DispatchOutput",
    ) -> "CombineInput":
        if not isinstance(dispatch_output, StandardDispatchOutput):
            raise NotImplementedError(
                f"QuaRot G32 MoE currently requires StandardDispatchOutput, got {type(dispatch_output).__name__}"
            )
        meta = layer._quarot_meta
        topk_output = dispatch_output.topk_output
        out = _SHARED_QUAROT_G32_OP.apply(
            dispatch_output.hidden_states,
            topk_output.topk_ids,
            topk_output.topk_weights,
            w13_weights=(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w13_channel_scale.data,
            ),
            w2_weights=(
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                layer.w2_channel_scale.data,
            ),
            num_local_experts=meta["e_local"],
            intermediate_size=meta["i_local"],
            interleaved=self.interleaved,
            swiglu_limit=self.swiglu_limit,
            mid_hadamard=self.mid_hadamard,
        )
        return StandardCombineInput(hidden_states=out)
