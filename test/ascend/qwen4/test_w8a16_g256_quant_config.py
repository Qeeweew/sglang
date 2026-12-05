"""Unit & integration tests for online --quantization w8a16_g256 on Ascend 910B."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _dequant_ref_2d(w_fp: torch.Tensor) -> torch.Tensor:
    """Exact INT8 G256 reference weight (matches quantize.asc + decode.h)."""
    n, k = w_fp.shape
    w_f32 = w_fp.float().view(n, k // 256, 256)
    max_abs = w_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(max_abs / 127.0, min=2.0**-24).to(torch.float16)
    q = torch.clamp(torch.round(w_f32 / scale.float()), -127, 127).to(torch.int8)
    deq = (q.to(torch.float16) * scale).to(w_fp.dtype).view(n, k)
    return deq


class _DummyLinear(torch.nn.Module):
    """Minimal LinearBase stand-in for get_quant_method tests."""

    pass


def test_registration_and_skip_policy():
    from sglang.srt.arg_groups.choices import QUANTIZATION_CHOICES
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.linear import (
        NPUW8A16G256LinearMethod,
    )
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
        NPUW8A16G256OnlineMoEMethod,
    )
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization import get_quantization_config
    from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedFusedMoEMethod,
        UnquantizedLinearMethod,
    )

    assert "w8a16_g256" in QUANTIZATION_CHOICES
    assert get_quantization_config("w8a16_g256") is NpuW8A16G256Config
    cfg = NpuW8A16G256Config()
    assert cfg.get_name() == "w8a16_g256"
    assert torch.bfloat16 in cfg.get_supported_act_dtypes()
    assert torch.float16 in cfg.get_supported_act_dtypes()

    def make_lin(k, n, prefix):
        layer = ReplicatedLinear(
            k, n, bias=False, params_dtype=torch.bfloat16, quant_config=cfg, prefix=prefix
        )
        return layer.quant_method

    # Quantized dense/shared projections
    for prefix, k, n in (
        ("model.layers.0.self_attn.qkv_proj", 2048, 4608),
        ("model.layers.0.linear_attn.in_proj_qkvz", 2048, 6144),
        ("model.layers.0.linear_attn.out_proj", 2048, 2048),
        ("model.layers.0.mlp.shared_expert.gate_up_proj", 2048, 512),
        ("model.layers.0.mlp.shared_expert.down_proj", 256, 2048),
        ("model.layers.0.ple.key_proj", 2048, 8192),
        ("mtp.fc_embedding", 2048, 2048),
    ):
        assert isinstance(make_lin(k, n, prefix), NPUW8A16G256LinearMethod), prefix

    # Default skipped layers (accuracy/alignment/fusion boundaries)
    for prefix, k, n in (
        ("lm_head", 2048, 248320),
        ("model.visual.blocks.0.attn.qkv", 2048, 2048),
        ("model.layers.0.mlp.gate", 2048, 256),
        ("model.layers.0.mlp.shared_expert_gate", 2048, 128),
        ("model.layers.0.linear_attn.in_proj_ba", 2048, 128),
        ("mtp.fc_hidden", 2048, 2048),
        ("model.layers.0.hyper_connection.input_mix_down", 8192, 256),
    ):
        assert isinstance(make_lin(k, n, prefix), UnquantizedLinearMethod), prefix

    # Alignment fallbacks
    assert isinstance(
        make_lin(2048, 320, "model.layers.0.self_attn.indexer.index_qk_proj"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        make_lin(128, 2048, "model.layers.0.mlp.shared_expert.down_proj"),
        UnquantizedLinearMethod,
    )

    # FusedMoE selection and TP4/K128 fallback
    fake_moe_ok = object.__new__(FusedMoE)
    fake_moe_ok.hidden_size = 2048
    fake_moe_ok.intermediate_size_per_partition = 256
    fake_moe_ok.with_bias = False
    fake_moe_ok.use_flashinfer_trtllm_moe = False
    assert isinstance(
        cfg.get_quant_method(fake_moe_ok, "model.layers.0.mlp.experts"),
        NPUW8A16G256OnlineMoEMethod,
    )

    fake_moe_unaligned = object.__new__(FusedMoE)
    fake_moe_unaligned.hidden_size = 2048
    fake_moe_unaligned.intermediate_size_per_partition = 128
    fake_moe_unaligned.with_bias = False
    fake_moe_unaligned.use_flashinfer_trtllm_moe = False
    assert isinstance(
        cfg.get_quant_method(fake_moe_unaligned, "model.layers.0.mlp.experts"),
        UnquantizedFusedMoEMethod,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 16, 65, 300])
def test_online_dense_linear_streaming_and_graph(dtype, rows):
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config

    device = torch.device("npu:0")
    torch.manual_seed(17)
    cfg = NpuW8A16G256Config()
    k, n = 2048, 512

    with torch.device(device):
        layer = ReplicatedLinear(
            k,
            n,
            bias=False,
            params_dtype=dtype,
            quant_config=cfg,
            prefix="model.layers.0.mlp.shared_expert.gate_up_proj",
        )
    # Online loader keeps source on meta before checkpoint shards arrive.
    assert layer.weight.is_meta

    w_src = (torch.randn((n, k), dtype=dtype, device=device) * 0.05).contiguous()
    layer.weight.weight_loader(layer.weight, w_src)
    layer.quant_method.process_weights_after_loading(layer)

    assert layer.weight.dtype == torch.int8
    assert tuple(layer.weight.shape) == (n // 16, k, 16)
    assert layer.w8a16_scale.dtype == torch.float16
    assert tuple(layer.w8a16_scale.shape) == (n // 16, k // 256, 16)

    x = (torch.randn((rows, k), dtype=dtype, device=device) * 0.5).contiguous()
    y, _ = layer(x)
    ref = F.linear(x.float(), _dequant_ref_2d(w_src).float()).to(dtype)
    cos = F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9999, f"cosine={cos}"

    # Verify NPU Graph capture & mutated-input replay
    if rows == 16:
        g_in = x.clone()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            g_out, _ = layer(g_in)
        torch.npu.synchronize()
        x2 = (torch.randn((rows, k), dtype=dtype, device=device) * 0.5).contiguous()
        g_in.copy_(x2)
        g.replay()
        torch.npu.synchronize()
        ref2 = F.linear(x2.float(), _dequant_ref_2d(w_src).float()).to(dtype)
        cos2 = F.cosine_similarity(
            g_out.float().flatten(), ref2.float().flatten(), dim=0
        ).item()
        assert cos2 > 0.9999, f"graph cosine={cos2}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_online_moe_method_full_runner_and_graph(dtype):
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
        NPUW8A16G256OnlineMoEMethod,
    )
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config

    device = torch.device("npu:0")
    torch.manual_seed(42)
    e, h, inter, top_k = 16, 512, 256, 4

    class _MockMoELayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size = h
            self.intermediate_size_per_partition = inter
            self.num_local_experts = e
            self.with_bias = False

        def _weight_loader_expert_ids(self, param, expert_id):
            return [expert_id]

        def weight_loader(self, param, loaded_weight, weight_name, shard_id, expert_id=None):
            if shard_id == "w1":
                param.data[expert_id, :inter].copy_(loaded_weight)
            elif shard_id == "w3":
                param.data[expert_id, inter:].copy_(loaded_weight)
            elif shard_id == "w2":
                param.data[expert_id].copy_(loaded_weight)
            elif shard_id in ("w13",):
                param.data.copy_(loaded_weight)
            else:
                raise AssertionError(shard_id)

    method = NPUW8A16G256OnlineMoEMethod(NpuW8A16G256Config())
    runner_cfg = MoeRunnerConfig(
        num_experts=e,
        num_local_experts=e,
        top_k=top_k,
        hidden_size=h,
        intermediate_size_per_partition=inter,
        activation="silu",
        apply_router_weight_on_input=False,
        inplace=False,
        no_combine=False,
        routed_scaling_factor=None,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        swiglu_limit=None,
    )
    with torch.device(device):
        layer = _MockMoELayer()
        layer.moe_runner_config = runner_cfg
        method.create_weights(
            layer,
            num_experts=e,
            hidden_size=h,
            intermediate_size_per_partition=inter,
            params_dtype=dtype,
            with_bias=False,
            weight_loader=layer.weight_loader,
        )
        method.create_moe_runner(layer, runner_cfg)

    assert layer.w13_weight.is_meta
    assert layer.w2_weight.is_meta

    w13_src = (torch.randn((e, 2 * inter, h), dtype=dtype, device=device) * 0.04).contiguous()
    w2_src = (torch.randn((e, h, inter), dtype=dtype, device=device) * 0.04).contiguous()

    # Stream per-expert shards (matches HF safetensors loader)
    for eid in range(e):
        layer.w13_weight.weight_loader(
            layer.w13_weight, w13_src[eid, :inter], "w13_weight", "w1", eid
        )
        layer.w13_weight.weight_loader(
            layer.w13_weight, w13_src[eid, inter:], "w13_weight", "w3", eid
        )
        layer.w2_weight.weight_loader(
            layer.w2_weight, w2_src[eid], "w2_weight", "w2", eid
        )
    method.process_weights_after_loading(layer)

    assert layer.w13_weight.dtype == torch.int8
    assert tuple(layer.w13_weight.shape) == (e, (2 * inter) // 16, h, 16)
    assert layer.w2_weight.dtype == torch.int8
    assert tuple(layer.w2_weight.shape) == (e, h // 16, inter, 16)

    # Exact dequant reference forward
    w13_deq = torch.stack([_dequant_ref_2d(w13_src[i]) for i in range(e)], dim=0)
    w2_deq = torch.stack([_dequant_ref_2d(w2_src[i]) for i in range(e)], dim=0)

    def ref_moe(x, topk_ids, topk_weights):
        out = torch.zeros_like(x, dtype=torch.float32)
        for tok in range(x.shape[0]):
            for slot in range(top_k):
                eid = int(topk_ids[tok, slot])
                w = float(topk_weights[tok, slot])
                h13 = F.linear(x[tok].float(), w13_deq[eid].float())
                g, u = h13[:inter], h13[inter:]
                act = F.silu(g) * u
                h2 = F.linear(act, w2_deq[eid].float())
                out[tok] += w * h2
        return out.to(dtype)

    for tokens in (1, 16, 40):
        x = (torch.randn((tokens, h), dtype=dtype, device=device) * 0.3).contiguous()
        scores = torch.randn((tokens, e), dtype=torch.float32, device=device)
        topk_w, topk_ids = torch.topk(torch.softmax(scores, dim=-1), k=top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(dtype)
        topk_ids = topk_ids.to(torch.int32)

        dispatch = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_w, topk_ids=topk_ids, router_logits=scores
            ),
        )
        out = method.forward_npu(layer, dispatch).hidden_states
        ref = ref_moe(x, topk_ids, topk_w)
        cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
        assert cos > 0.9995, f"tokens={tokens} dtype={dtype} cos={cos}"

    # Verify NPUGraph capture + replay with mutated activations AND mutated routing
    tokens = 8
    g_x = (torch.randn((tokens, h), dtype=dtype, device=device) * 0.3).contiguous()
    g_scores = torch.randn((tokens, e), dtype=torch.float32, device=device)
    g_w, g_ids = torch.topk(torch.softmax(g_scores, dim=-1), k=top_k, dim=-1)
    g_w = (g_w / g_w.sum(dim=-1, keepdim=True)).to(dtype)
    g_ids = g_ids.to(torch.int32)

    def run_once():
        dispatch = StandardDispatchOutput(
            hidden_states=g_x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=g_w, topk_ids=g_ids, router_logits=g_scores
            ),
        )
        return method.forward_npu(layer, dispatch).hidden_states

    # Warmup before capture
    _ = run_once()
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        g_out = run_once()
    torch.npu.synchronize()

    # Mutate BOTH activations and expert routing before replay
    x2 = (torch.randn((tokens, h), dtype=dtype, device=device) * 0.3).contiguous()
    scores2 = torch.randn((tokens, e), dtype=torch.float32, device=device)
    w2, ids2 = torch.topk(torch.softmax(scores2, dim=-1), k=top_k, dim=-1)
    w2 = (w2 / w2.sum(dim=-1, keepdim=True)).to(dtype)
    ids2 = ids2.to(torch.int32)
    g_x.copy_(x2)
    g_w.copy_(w2)
    g_ids.copy_(ids2)
    g.replay()
    torch.npu.synchronize()

    ref_g = ref_moe(x2, ids2, w2)
    cos_g = F.cosine_similarity(g_out.float().flatten(), ref_g.float().flatten(), dim=0).item()
    assert cos_g > 0.9995, f"graph replay dtype={dtype} cos={cos_g}"
