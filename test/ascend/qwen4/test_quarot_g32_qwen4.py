"""Unit & integration tests for QuaRot H32 + INT4 G32 W4A8 on Qwen4 & Qwen3.8 (Ascend 910B)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend NPU required",
)


def _hadamard32() -> torch.Tensor:
    h = torch.ones(1, 1)
    for _ in range(5):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h


def test_quarot_g32_config_registration_and_autodetect():
    from sglang.srt.arg_groups.choices import QUANTIZATION_CHOICES
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.hardware_backend.npu.quantization.quarot_g32 import (
        QUAROT_G32_FORMAT,
        NPUQuaRotG32MoEMethod,
        QuaRotG32Config,
    )
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.linear import (
        NPUW8A16G256LinearMethod,
    )
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization import get_quantization_config
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedFusedMoEMethod,
        UnquantizedLinearMethod,
    )

    assert "quarot_g32" in QUANTIZATION_CHOICES
    assert get_quantization_config("quarot_g32") is QuaRotG32Config

    cfg_bf16 = QuaRotG32Config(interleaved=True, dense_w8a16=False)
    lin_bf16 = ReplicatedLinear(
        2048, 2048, bias=False, params_dtype=torch.bfloat16, quant_config=cfg_bf16,
        prefix="model.layers.0.linear_attn.out_proj",
    )
    assert isinstance(lin_bf16.quant_method, UnquantizedLinearMethod)

    cfg_w8 = QuaRotG32Config(interleaved=False, dense_w8a16=True)
    lin_w8 = ReplicatedLinear(
        2560, 2560, bias=False, params_dtype=torch.bfloat16, quant_config=cfg_w8,
        prefix="model.layers.0.linear_attn.out_proj",
    )
    assert isinstance(lin_w8.quant_method, NPUW8A16G256LinearMethod)
    lin_router = ReplicatedLinear(
        2560, 512, bias=False, params_dtype=torch.bfloat16, quant_config=cfg_w8,
        prefix="model.layers.0.mlp.gate",
    )
    assert isinstance(lin_router.quant_method, UnquantizedLinearMethod)

    fake_moe = object.__new__(FusedMoE)
    fake_moe.use_flashinfer_trtllm_moe = False
    assert isinstance(
        cfg_bf16.get_quant_method(fake_moe, "model.layers.0.mlp.experts"),
        NPUQuaRotG32MoEMethod,
    )
    assert isinstance(
        cfg_bf16.get_quant_method(fake_moe, "mtp.layers.0.mlp.experts"),
        UnquantizedFusedMoEMethod,
    )

    # Auto-detection from exported checkpoints if present
    for model_path, expected_interleaved in (
        ("/mnt/models/Qwen4-35B-A3B-quarot-int4-g32", True),
        ("/mnt/models/Qwen3.8-Flash-Next-quarot-int4-g32", False),
    ):
        if not Path(model_path, "config.json").is_file():
            continue
        mc = ModelConfig(model_path=model_path, trust_remote_code=True)
        assert mc.quantization == "quarot_g32"
        qc = QuaRotG32Config.from_config({"hf_config": mc.hf_config})
        assert qc.quarot_format == QUAROT_G32_FORMAT
        assert qc.interleaved is expected_interleaved
        assert qc.input_sign_folded is False
        assert qc.mid_sign_folded is True


@pytest.mark.parametrize(
    "width,interleaved,rows",
    [(640, False, 1), (640, False, 65), (512, True, 65), (2048, False, 65), (2560, False, 65)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_h32_quant_qwen4_widths_and_canary(width, interleaved, rows, dtype):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library

    torch.npu.set_device(0)
    lib = load_library()
    h = _hadamard32()
    gen = torch.Generator().manual_seed(300 + width)
    src = (torch.randn(rows, width, generator=gen) * 7.0).to(dtype)
    src[0].zero_()
    x = src.npu()

    canary = torch.full((rows * width + 512,), -77, dtype=torch.int8, device="npu")
    codes = canary[: rows * width].view(rows, width)
    scales = torch.empty(rows, dtype=torch.float32, device="npu")
    lib.h32_quant(x, codes, scales, interleaved, None)
    torch.npu.synchronize()
    assert (canary[rows * width :] == -77).all().item()

    nat = src.reshape(-1, 32, 8).transpose(1, 2).reshape_as(src) if interleaved else src
    rot = (nat.float().reshape(-1, 32) @ h).reshape_as(src)
    peak = rot.abs().amax(1)
    expected = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))
    torch.testing.assert_close(scales.cpu(), expected, rtol=2e-6, atol=0)
    assert (codes.cpu().int() - rot / expected[:, None]).abs().max() <= 0.501


@pytest.mark.parametrize(
    "width,interleaved,limit,rows",
    [
        (512, True, 0.0, 65),
        (512, True, float("inf"), 65),
        (512, False, 0.0, 65),
        (640, False, 0.0, 1),
        (640, False, 0.0, 65),
        (640, False, float("inf"), 65),
        (640, False, 10.0, 65),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_swiglu_h32_quant_unclipped_and_i640(width, interleaved, limit, rows, dtype):
    from sglang.srt.hardware_backend.npu.dsv41.kernels.runtime.native import load_library

    torch.npu.set_device(0)
    lib = load_library()
    h = _hadamard32()
    gen = torch.Generator().manual_seed(400 + width)
    src = (torch.randn(rows, 2 * width, generator=gen) * 5.0).to(dtype)
    src[0].zero_()
    if rows > 1:
        src[1, :width] = torch.tensor([-100.0, 25.0, -25.0, 0.0], dtype=dtype).repeat(width // 4)
        src[1, width:] = torch.tensor([20.0, -20.0, 2.5, -1.5], dtype=dtype).repeat(width // 4)
    gu = src.npu()

    canary = torch.full((rows * width + 512,), -66, dtype=torch.int8, device="npu")
    codes = canary[: rows * width].view(rows, width)
    scales = torch.empty(rows, dtype=torch.float32, device="npu")
    lib.swiglu_h32_quant(gu, codes, scales, float(limit), None, interleaved)
    torch.npu.synchronize()
    assert (canary[rows * width :] == -66).all().item()

    clipped = math.isfinite(limit) and 0.0 < limit < 1e9
    g = src[:, :width].float()
    u = src[:, width:].float()
    if clipped:
        g = g.clamp(max=limit)
        u = u.clamp(-limit, limit)
    mid = (g / (1.0 + torch.exp(-g))) * u
    nat = mid.reshape(-1, 32, 8).transpose(1, 2).reshape(rows, width) if interleaved else mid
    rot = (nat.reshape(-1, 32) @ h).reshape(rows, width)
    peak = rot.abs().amax(1)
    expected = torch.where(peak > 0, peak / 127.0, torch.ones_like(peak))
    assert torch.isfinite(scales.cpu()).all()
    torch.testing.assert_close(scales.cpu(), expected, rtol=1e-4, atol=1e-5)
    assert (codes.cpu().int() - rot / expected[:, None]).abs().max() <= 0.502


@pytest.mark.parametrize(
    "bf16_dir,g32_dir,layer_id,top_k,interleaved",
    [
        ("/mnt/models/Qwen4-35B-A3B", "/mnt/models/Qwen4-35B-A3B-quarot-int4-g32", 0, 8, True),
        ("/mnt/models/Qwen4-35B-A3B", "/mnt/models/Qwen4-35B-A3B-quarot-int4-g32", 39, 8, True),
        ("/mnt/models/Qwen3.8-Flash-Next", "/mnt/models/Qwen3.8-Flash-Next-quarot-int4-g32", 0, 10, False),
    ],
)
def test_real_exported_layer_moe_method_and_graph(bf16_dir, g32_dir, layer_id, top_k, interleaved):
    from safetensors import safe_open
    from sglang.srt.hardware_backend.npu.quantization.quarot_g32 import (
        NPUQuaRotG32MoEMethod,
        QuaRotG32Config,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if not Path(g32_dir, "config.json").is_file():
        pytest.skip(f"{g32_dir} not exported")

    torch.npu.set_device(0)
    device = torch.device("npu:0")

    idx_g32 = json.load(open(f"{g32_dir}/model.safetensors.index.json"))["weight_map"]
    idx_bf16 = json.load(open(f"{bf16_dir}/model.safetensors.index.json"))["weight_map"]
    prefix = f"model.language_model.layers.{layer_id}.mlp.experts"

    def _load(root, idx_map, key):
        with safe_open(os.path.join(root, idx_map[key]), framework="pt") as f:
            return f.get_tensor(key)

    gu_w = _load(g32_dir, idx_g32, f"{prefix}.gate_up_proj.weight")
    gu_s = _load(g32_dir, idx_g32, f"{prefix}.gate_up_proj.scale")
    dn_w = _load(g32_dir, idx_g32, f"{prefix}.down_proj.weight")
    dn_s = _load(g32_dir, idx_g32, f"{prefix}.down_proj.scale")
    bf16_gu = _load(bf16_dir, idx_bf16, f"{prefix}.gate_up_proj")
    bf16_dn = _load(bf16_dir, idx_bf16, f"{prefix}.down_proj")

    e_total, two_i, half_h = gu_w.shape
    h = 2 * half_h
    inter = two_i // 2

    cfg = QuaRotG32Config(interleaved=interleaved)
    method = NPUQuaRotG32MoEMethod(cfg)
    layer = torch.nn.Module()
    layer.moe_ep_rank = 0
    layer.moe_tp_rank = 0
    layer.moe_tp_size = 1
    layer.top_k = top_k
    method.create_weights(
        layer,
        num_experts=e_total,
        hidden_size=h,
        intermediate_size_per_partition=inter,
        params_dtype=torch.bfloat16,
        with_bias=False,
        moe_intermediate_size=inter,
    )
    runner_cfg = SimpleNamespace(
        is_gated=True,
        activation="silu",
        apply_router_weight_on_input=False,
        swiglu_limit=None,
    )
    method.create_moe_runner(layer, runner_cfg)

    layer.w13_weight.weight_loader(layer.w13_weight, gu_w, "w13_weight", shard_id="w13_weight")
    layer.w13_weight_scale.weight_loader(layer.w13_weight_scale, gu_s, "w13_weight_scale", shard_id="w13_scale")
    layer.w2_weight.weight_loader(layer.w2_weight, dn_w, "w2_weight", shard_id="w2_weight")
    layer.w2_weight_scale.weight_loader(layer.w2_weight_scale, dn_s, "w2_weight_scale", shard_id="w2_scale")
    method.process_weights_after_loading(layer)

    # Compare against exact FP32 BF16 MoE reference for BS=1 and BS=16
    gen = torch.Generator().manual_seed(900 + layer_id)
    for tokens in (1, 16):
        x_cpu = (torch.randn((tokens, h), generator=gen) * 0.5).to(torch.bfloat16)
        logits = torch.randn((tokens, e_total), generator=gen)
        topk_w, topk_ids = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).float()
        topk_ids = topk_ids.int()

        ref = torch.zeros((tokens, h), dtype=torch.float32)
        for t in range(tokens):
            for k_i in range(top_k):
                eid = int(topk_ids[t, k_i])
                w = float(topk_w[t, k_i])
                gu = F.linear(x_cpu[t].float(), bf16_gu[eid].float())
                mid = F.silu(gu[:inter]) * gu[inter:]
                ref[t] += w * F.linear(mid, bf16_dn[eid].float())

        dispatch = StandardDispatchOutput(
            hidden_states=x_cpu.to(device),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_w.to(device),
                topk_ids=topk_ids.to(device),
                router_logits=logits.to(device),
            ),
        )
        out = method.apply(layer, dispatch).hidden_states.cpu().float()
        rel_l2 = (out - ref).norm().item() / max(ref.norm().item(), 1e-12)
        cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
        print(
            f"  REAL LAYER {Path(g32_dir).name} L{layer_id:02d} T={tokens:2d}: rel_l2={rel_l2:.4f}, cos={cos:.5f}"
        )
        assert cos > 0.985, f"low cosine {cos} on {g32_dir} L{layer_id}"
        assert rel_l2 < 0.18, f"high rel_l2 {rel_l2} on {g32_dir} L{layer_id}"

    # Verify NPUGraph capture & replay with mutated activations AND mutated routing
    g_x = (torch.randn((8, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    g_logits = torch.randn((8, e_total), generator=gen)
    g_w, g_ids = torch.topk(torch.softmax(g_logits, dim=-1), k=top_k, dim=-1)
    g_w = (g_w / g_w.sum(dim=-1, keepdim=True)).float().to(device)
    g_ids = g_ids.int().to(device)
    g_dispatch = StandardDispatchOutput(
        hidden_states=g_x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=g_w, topk_ids=g_ids, router_logits=g_logits.to(device)
        ),
    )
    _ = method.apply(layer, g_dispatch)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        g_out = method.apply(layer, g_dispatch).hidden_states
    torch.npu.synchronize()

    # Mutate inputs + routing and compare graph replay bit-for-bit against eager!
    x2 = (torch.randn((8, h), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    l2 = torch.randn((8, e_total), generator=gen)
    w2, ids2 = torch.topk(torch.softmax(l2, dim=-1), k=top_k, dim=-1)
    w2 = (w2 / w2.sum(dim=-1, keepdim=True)).float().to(device)
    ids2 = ids2.int().to(device)
    g_x.copy_(x2)
    g_w.copy_(w2)
    g_ids.copy_(ids2)
    graph.replay()
    eager_out = method.apply(layer, g_dispatch).hidden_states
    torch.npu.synchronize()
    torch.testing.assert_close(g_out.cpu(), eager_out.cpu(), rtol=0, atol=0)
