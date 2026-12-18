"""Tests & single-layer MTP benchmarks for online INT8 G256 W8A16 on Ascend 910B.

Covers:
1. NPUW8A16G256OnlineMoEMethod on Qwen4-35B (H=2048, I=512, E=256, K=8) and
   Qwen3.8-Flash-Next (H=2560, I=640, E=512, K=10) including non-256-aligned
   w2 K-dim padding (640 -> 768) in both BF16 and FP16.
2. Numerical accuracy vs BF16 reference (rel_l2, cos_sim > 0.999), using real
   exported MTP safetensors weights when available (fallback to synthetic).
3. Exact HBM footprint comparison (BF16 vs W8A16 G256) for 256E and 512E MTP.
4. Single-layer latency at M=1 (draft decode) and M=4 (draft extend): BF16 vs W8A16.
5. Live torch.npu.NPUGraph capture & replay for M=1 and M=4 with mutated inputs
   and mutated expert routing (0 errors, exact match with eager).
6. QuaRotG32Config & ModelConfig(is_draft_model=True) quantization routing for
   both Qwen4-35B-A3B-quarot-int4-g32 and Qwen3.8-Flash-Next-quarot-int4-g32
   (default MTP W8A16 enabled, SGLANG_QUAROT_G32_MTP_W8A16=0 BF16 ablation,
   explicit w8a16_g256, and explicit unquant opt-out).
"""

from __future__ import annotations

import gc
import json
import os
import statistics
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(),
    reason="Ascend NPU required",
)

QWEN4_35B_G32_DIR = "/mnt/models/Qwen4-35B-A3B-quarot-int4-g32"
QWEN38_NEXT_G32_DIR = "/mnt/models/Qwen3.8-Flash-Next-quarot-int4-g32"


class _MockMoELayer(torch.nn.Module):
    def __init__(self, num_experts: int, hidden_size: int, inter: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = inter
        self.num_local_experts = num_experts
        self.with_bias = False

    def _weight_loader_expert_ids(self, param, expert_id):
        return [expert_id]

    def weight_loader(
        self, param, loaded_weight, weight_name, shard_id, expert_id=None
    ):
        inter = self.intermediate_size_per_partition
        if shard_id == "w1":
            param.data[expert_id, :inter].copy_(loaded_weight)
        elif shard_id == "w3":
            param.data[expert_id, inter:].copy_(loaded_weight)
        elif shard_id == "w2":
            param.data[expert_id].copy_(loaded_weight)
        elif shard_id == "w13":
            param.data.copy_(loaded_weight)
        else:
            raise AssertionError(f"unexpected shard_id={shard_id!r}")


def _make_runner_cfg(num_experts: int, hidden_size: int, inter: int, top_k: int):
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig

    return MoeRunnerConfig(
        num_experts=num_experts,
        num_local_experts=num_experts,
        top_k=top_k,
        hidden_size=hidden_size,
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


def _load_or_synth_mtp_experts(
    model_dir: str,
    num_experts: int,
    hidden_size: int,
    inter: int,
    dtype: torch.dtype,
    seed: int,
):
    idx_path = Path(model_dir, "model.safetensors.index.json")
    if dtype == torch.bfloat16 and idx_path.is_file():
        from safetensors import safe_open

        wm = json.loads(idx_path.read_text())["weight_map"]
        k_gu = "mtp.layers.0.mlp.experts.gate_up_proj"
        k_dn = "mtp.layers.0.mlp.experts.down_proj"
        if k_gu in wm and k_dn in wm:
            with safe_open(os.path.join(model_dir, wm[k_gu]), framework="pt") as sf:
                w13 = sf.get_tensor(k_gu)
            with safe_open(os.path.join(model_dir, wm[k_dn]), framework="pt") as sf:
                w2 = sf.get_tensor(k_dn)
            assert tuple(w13.shape) == (num_experts, 2 * inter, hidden_size)
            assert tuple(w2.shape) == (num_experts, hidden_size, inter)
            return w13.contiguous(), w2.contiguous(), "real_ckpt"
    gen = torch.Generator().manual_seed(seed)
    w13 = (torch.randn((num_experts, 2 * inter, hidden_size), generator=gen) * 0.04).to(
        dtype
    )
    w2 = (torch.randn((num_experts, hidden_size, inter), generator=gen) * 0.04).to(
        dtype
    )
    return w13.contiguous(), w2.contiguous(), "synthetic"


def _build_w8a16_moe_layer(
    w13_cpu: torch.Tensor,
    w2_cpu: torch.Tensor,
    top_k: int,
    device: torch.device,
):
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
        NPUW8A16G256OnlineMoEMethod,
    )
    from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config

    num_experts, two_inter, hidden_size = w13_cpu.shape
    inter = two_inter // 2
    dtype = w13_cpu.dtype
    method = NPUW8A16G256OnlineMoEMethod(NpuW8A16G256Config())
    runner_cfg = _make_runner_cfg(num_experts, hidden_size, inter, top_k)

    with torch.device(device):
        layer = _MockMoELayer(num_experts, hidden_size, inter)
        layer.moe_runner_config = runner_cfg
        method.create_weights(
            layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter,
            params_dtype=dtype,
            with_bias=False,
            weight_loader=layer.weight_loader,
        )
        method.create_moe_runner(layer, runner_cfg)

    assert layer.w13_weight.is_meta
    assert layer.w2_weight.is_meta

    # Stream per-expert shards exactly as Qwen3_5ForCausalLMMTP.load_weights does.
    w1_cpu, w3_cpu = w13_cpu.chunk(2, dim=-2)
    for eid in range(num_experts):
        layer.w13_weight.weight_loader(
            layer.w13_weight,
            w1_cpu[eid],
            "model.layers.0.mlp.experts.w13_weight",
            "w1",
            eid,
        )
    for eid in range(num_experts):
        layer.w13_weight.weight_loader(
            layer.w13_weight,
            w3_cpu[eid],
            "model.layers.0.mlp.experts.w13_weight",
            "w3",
            eid,
        )
    for eid in range(num_experts):
        layer.w2_weight.weight_loader(
            layer.w2_weight,
            w2_cpu[eid],
            "model.layers.0.mlp.experts.w2_weight",
            "w2",
            eid,
        )
    method.process_weights_after_loading(layer)
    torch.npu.synchronize()
    return method, layer


def _build_bf16_moe_layer(
    w13_cpu: torch.Tensor,
    w2_cpu: torch.Tensor,
    top_k: int,
    device: torch.device,
):
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    num_experts, two_inter, hidden_size = w13_cpu.shape
    inter = two_inter // 2
    dtype = w13_cpu.dtype
    method = UnquantizedFusedMoEMethod()
    runner_cfg = _make_runner_cfg(num_experts, hidden_size, inter, top_k)

    with torch.device(device):
        layer = _MockMoELayer(num_experts, hidden_size, inter)
        layer.moe_runner_config = runner_cfg
        method.create_weights(
            layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=inter,
            params_dtype=dtype,
            with_bias=False,
            weight_loader=layer.weight_loader,
        )
        method.create_moe_runner(layer, runner_cfg)

    layer.w13_weight.data.copy_(w13_cpu.to(device))
    layer.w2_weight.data.copy_(w2_cpu.to(device))
    method.process_weights_after_loading(layer)
    torch.npu.synchronize()
    return method, layer


def _ref_bf16_moe_fp32(
    x_cpu: torch.Tensor,
    w13_cpu: torch.Tensor,
    w2_cpu: torch.Tensor,
    topk_ids_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
) -> torch.Tensor:
    tokens, hidden = x_cpu.shape
    inter = w13_cpu.shape[1] // 2
    top_k = topk_ids_cpu.shape[1]
    out = torch.zeros((tokens, hidden), dtype=torch.float32)
    for t in range(tokens):
        xt = x_cpu[t].float()
        for s in range(top_k):
            eid = int(topk_ids_cpu[t, s])
            w = float(topk_w_cpu[t, s])
            gu = F.linear(xt, w13_cpu[eid].float())
            mid = F.silu(gu[:inter]) * gu[inter:]
            out[t] += w * F.linear(mid, w2_cpu[eid].float())
    return out


def _make_dispatch(
    tokens: int, hidden: int, num_experts: int, top_k: int, dtype, device, seed: int
):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    gen = torch.Generator().manual_seed(seed)
    x_cpu = (torch.randn((tokens, hidden), generator=gen) * 0.35).to(dtype)
    logits = torch.randn((tokens, num_experts), generator=gen)
    topk_w_cpu, topk_ids_cpu = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)
    topk_w_cpu = (topk_w_cpu / topk_w_cpu.sum(dim=-1, keepdim=True)).to(dtype)
    topk_ids_cpu = topk_ids_cpu.to(torch.int32)
    dispatch = StandardDispatchOutput(
        hidden_states=x_cpu.to(device),
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=topk_w_cpu.to(device),
            topk_ids=topk_ids_cpu.to(device),
            router_logits=logits.to(device),
        ),
    )
    return x_cpu, topk_ids_cpu, topk_w_cpu, dispatch


def _bench_fn_us(fn, warmup: int = 10, iters: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(samples)


@pytest.mark.parametrize(
    "name,model_dir,num_experts,hidden_size,inter,top_k,expected_w2_k",
    [
        ("Qwen4-35B-MTP", QWEN4_35B_G32_DIR, 256, 2048, 512, 8, 512),
        ("Qwen3.8-Next-MTP", QWEN38_NEXT_G32_DIR, 512, 2560, 640, 10, 768),
    ],
)
def test_mtp_moe_w8a16_accuracy_hbm_latency_and_graph(
    name, model_dir, num_experts, hidden_size, inter, top_k, expected_w2_k
):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    dtype = torch.bfloat16

    w13_cpu, w2_cpu, src_kind = _load_or_synth_mtp_experts(
        model_dir, num_experts, hidden_size, inter, dtype, seed=100 + inter
    )

    # 1) Build & benchmark BF16 baseline first, then free before W8A16 measurement
    gc.collect()
    torch.npu.empty_cache()
    bf16_mem_before = torch.npu.memory_allocated(device)
    bf16_method, bf16_layer = _build_bf16_moe_layer(w13_cpu, w2_cpu, top_k, device)
    bf16_mem_after = torch.npu.memory_allocated(device)
    bf16_tensor_bytes = bf16_layer.w13_weight.nbytes + bf16_layer.w2_weight.nbytes

    bf16_eager_us = {}
    bf16_graph_us = {}
    bf16_outputs = {}
    for m in (1, 4):
        x_cpu, topk_ids_cpu, topk_w_cpu, dispatch = _make_dispatch(
            m, hidden_size, num_experts, top_k, dtype, device, seed=200 + m
        )
        bf16_out = bf16_method.forward_npu(bf16_layer, dispatch).hidden_states
        torch.npu.synchronize()
        bf16_outputs[m] = (x_cpu, topk_ids_cpu, topk_w_cpu, bf16_out.cpu().float())
        bf16_eager_us[m] = _bench_fn_us(
            lambda d=dispatch: bf16_method.forward_npu(bf16_layer, d)
        )
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            _ = bf16_method.forward_npu(bf16_layer, dispatch)
        torch.npu.synchronize()
        bf16_graph_us[m] = _bench_fn_us(g.replay)
        del g

    bf16_method = bf16_layer = None
    gc.collect()
    torch.npu.empty_cache()

    # 2) Build & verify W8A16 G256 online MoE layer
    w8_mem_before = torch.npu.memory_allocated(device)
    w8_method, w8_layer = _build_w8a16_moe_layer(w13_cpu, w2_cpu, top_k, device)
    w8_mem_after = torch.npu.memory_allocated(device)

    assert w8_layer.w13_weight.dtype == torch.int8
    assert tuple(w8_layer.w13_weight.shape) == (
        num_experts,
        (2 * inter) // 16,
        hidden_size,
        16,
    )
    assert tuple(w8_layer.w13_weight_scale.shape) == (
        num_experts,
        (2 * inter) // 16,
        hidden_size // 256,
        16,
    )
    assert w8_layer.w2_weight.dtype == torch.int8
    assert tuple(w8_layer.w2_weight.shape) == (
        num_experts,
        hidden_size // 16,
        expected_w2_k,
        16,
    )
    assert tuple(w8_layer.w2_weight_scale.shape) == (
        num_experts,
        hidden_size // 16,
        expected_w2_k // 256,
        16,
    )

    w8_tensor_bytes = (
        w8_layer.w13_weight.nbytes
        + w8_layer.w13_weight_scale.nbytes
        + w8_layer.w2_weight.nbytes
        + w8_layer.w2_weight_scale.nbytes
    )
    hbm_saved_mib = (bf16_tensor_bytes - w8_tensor_bytes) / (1024 * 1024)
    hbm_saved_pct = 100.0 * (bf16_tensor_bytes - w8_tensor_bytes) / bf16_tensor_bytes
    assert w8_tensor_bytes < bf16_tensor_bytes * 0.56

    # 3) Numerical accuracy vs FP32 BF16 reference AND live NPU BF16 + latency + NPUGraph
    for m in (1, 4):
        x_cpu, topk_ids_cpu, topk_w_cpu, bf16_npu_out = bf16_outputs[m]
        dispatch = StandardDispatchOutput(
            hidden_states=x_cpu.to(device),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=topk_w_cpu.to(device),
                topk_ids=topk_ids_cpu.to(device),
                router_logits=torch.zeros((m, num_experts), device=device),
            ),
        )
        w8_out = w8_method.forward_npu(w8_layer, dispatch).hidden_states
        torch.npu.synchronize()
        w8_out_f = w8_out.cpu().float()

        ref_fp32 = _ref_bf16_moe_fp32(x_cpu, w13_cpu, w2_cpu, topk_ids_cpu, topk_w_cpu)
        rel_l2 = (w8_out_f - ref_fp32).norm().item() / max(ref_fp32.norm().item(), 1e-12)
        cos_sim = F.cosine_similarity(
            w8_out_f.flatten(), ref_fp32.flatten(), dim=0
        ).item()
        cos_vs_bf16_npu = F.cosine_similarity(
            w8_out_f.flatten(), bf16_npu_out.flatten(), dim=0
        ).item()
        assert cos_sim > 0.999, f"{name} M={m} cos_sim={cos_sim:.6f}"
        assert (
            cos_vs_bf16_npu > 0.999
        ), f"{name} M={m} cos_vs_bf16_npu={cos_vs_bf16_npu:.6f}"
        assert rel_l2 < 0.03, f"{name} M={m} rel_l2={rel_l2:.6f}"

        # Live NPUGraph capture & replay with mutated activations AND mutated routing
        g_x = x_cpu.to(device).clone()
        g_w = topk_w_cpu.to(device).clone()
        g_ids = topk_ids_cpu.to(device).clone()
        g_logits = torch.zeros((m, num_experts), device=device)

        def _run_graph_body():
            d = StandardDispatchOutput(
                hidden_states=g_x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=g_w,
                    topk_ids=g_ids,
                    router_logits=g_logits,
                ),
            )
            return w8_method.forward_npu(w8_layer, d).hidden_states

        # Warmup before capture
        _ = _run_graph_body()
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            g_out = _run_graph_body()
        torch.npu.synchronize()

        # Mutate BOTH activations and routing before replay
        x2_cpu, ids2_cpu, w2_r_cpu, d2 = _make_dispatch(
            m, hidden_size, num_experts, top_k, dtype, device, seed=500 + m
        )
        eager_out2 = w8_method.forward_npu(w8_layer, d2).hidden_states
        torch.npu.synchronize()

        g_x.copy_(x2_cpu.to(device))
        g_w.copy_(w2_r_cpu.to(device))
        g_ids.copy_(ids2_cpu.to(device))
        g.replay()
        torch.npu.synchronize()

        # Exact bit-for-bit match between NPUGraph replay and eager execution
        torch.testing.assert_close(g_out.cpu(), eager_out2.cpu(), atol=0, rtol=0)

        # Latency benchmarks (eager & graph replay)
        w8_eager_us = _bench_fn_us(
            lambda d=dispatch: w8_method.forward_npu(w8_layer, d)
        )
        w8_graph_us = _bench_fn_us(g.replay)
        del g

        print(
            f"\n[{name} ({src_kind}) M={m}] "
            f"rel_l2={rel_l2:.5f} cos_sim={cos_sim:.6f} cos_npu={cos_vs_bf16_npu:.6f} | "
            f"HBM: BF16={bf16_tensor_bytes / (1024**2):.1f} MiB -> "
            f"W8A16={w8_tensor_bytes / (1024**2):.1f} MiB "
            f"(saved {hbm_saved_mib:.1f} MiB / {hbm_saved_pct:.2f}%, "
            f"alloc_delta BF16={(bf16_mem_after - bf16_mem_before) / (1024**2):.1f} -> "
            f"W8A16={(w8_mem_after - w8_mem_before) / (1024**2):.1f} MiB) | "
            f"Eager: BF16={bf16_eager_us[m]:.1f}us vs W8A16={w8_eager_us:.1f}us "
            f"({bf16_eager_us[m] / w8_eager_us:.2f}x) | "
            f"NPUGraph: BF16={bf16_graph_us[m]:.1f}us vs W8A16={w8_graph_us:.1f}us "
            f"({bf16_graph_us[m] / w8_graph_us:.2f}x)"
        )

    w8_method = w8_layer = None
    gc.collect()
    torch.npu.empty_cache()


def test_w8a16_i640_fp16_and_empty_rows():
    """Verify non-256-aligned I=640 works in FP16 and handles 0-row edge case cleanly."""
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
        NPUW8A16G256MoEKernel,
    )

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    e, h, inter, top_k = 16, 2560, 640, 4
    w13_cpu, w2_cpu, _ = _load_or_synth_mtp_experts(
        "", e, h, inter, torch.float16, seed=777
    )
    method, layer = _build_w8a16_moe_layer(w13_cpu, w2_cpu, top_k, device)
    assert tuple(layer.w2_weight.shape) == (e, h // 16, 768, 16)

    x_cpu, topk_ids_cpu, topk_w_cpu, dispatch = _make_dispatch(
        4, h, e, top_k, torch.float16, device, seed=778
    )
    out = method.forward_npu(layer, dispatch).hidden_states.cpu().float()
    ref = _ref_bf16_moe_fp32(x_cpu, w13_cpu, w2_cpu, topk_ids_cpu, topk_w_cpu)
    cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
    assert cos > 0.9995, f"FP16 I=640 cos={cos}"

    # Verify empty-row path on padded w2 kernel directly
    empty_x = torch.empty((0, inter), dtype=torch.float16, device=device)
    zero_tokens = torch.zeros((e,), dtype=torch.int64, device=device)
    empty_out = layer.w2_kernel.apply(
        layer, empty_x, zero_tokens, None, torch.float16, "w2", 1
    )
    assert tuple(empty_out.shape) == (0, h)
    assert isinstance(layer.w2_kernel, NPUW8A16G256MoEKernel)


@pytest.mark.parametrize(
    "model_path,hidden_size,inter,expected_interleaved,shared_down_quantized",
    [
        (QWEN4_35B_G32_DIR, 2048, 512, True, True),
        (QWEN38_NEXT_G32_DIR, 2560, 640, False, False),
    ],
)
def test_quarot_g32_and_draft_model_config_mtp_routing(
    monkeypatch,
    model_path,
    hidden_size,
    inter,
    expected_interleaved,
    shared_down_quantized,
):
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.hardware_backend.npu.quantization.quarot_g32 import (
        NPUQuaRotG32MoEMethod,
        QuaRotG32Config,
    )
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.linear import (
        NPUW8A16G256LinearMethod,
    )
    from sglang.srt.hardware_backend.npu.quantization.w8a16_g256.moe import (
        NPUW8A16G256OnlineMoEMethod,
    )
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.quantization.npu_w8a16_g256 import NpuW8A16G256Config
    from sglang.srt.layers.quantization.unquant import (
        UnquantizedFusedMoEMethod,
        UnquantizedLinearMethod,
    )
    from sglang.srt.model_loader.loader import built_quant_config

    if not Path(model_path, "config.json").is_file():
        pytest.skip(f"{model_path} not present")

    def _make_moe():
        moe = object.__new__(FusedMoE)
        moe.hidden_size = hidden_size
        moe.intermediate_size_per_partition = inter
        moe.with_bias = False
        moe.use_flashinfer_trtllm_moe = False
        return moe

    def _lin_method(qc, k, n, prefix):
        return ReplicatedLinear(
            k, n, bias=False, params_dtype=torch.bfloat16, quant_config=qc, prefix=prefix
        ).quant_method

    # 1) Default (flagless): SGLANG_QUAROT_G32_MTP_W8A16 defaults to enabled ("1")
    monkeypatch.delenv("SGLANG_QUAROT_G32_MTP_W8A16", raising=False)
    mc_draft = ModelConfig(
        model_path=model_path, trust_remote_code=True, is_draft_model=True
    )
    assert mc_draft.hf_config.architectures[0] == "Qwen4ExpForCausalLMMTP"
    assert mc_draft.quantization == "quarot_g32"

    qc_default = built_quant_config(mc_draft, LoadConfig())
    assert isinstance(qc_default, QuaRotG32Config)
    assert qc_default.interleaved is expected_interleaved
    assert qc_default.mtp_w8a16 is True

    moe = _make_moe()
    assert isinstance(
        qc_default.get_quant_method(moe, "mtp.layers.0.mlp.experts"),
        NPUW8A16G256OnlineMoEMethod,
    )
    # Target model layers remain QuaRot G32 W4A8
    assert isinstance(
        qc_default.get_quant_method(moe, "model.layers.0.mlp.experts"),
        NPUQuaRotG32MoEMethod,
    )
    # MTP compatible dense layers use W8A16; skipped / unaligned layers remain BF16
    assert isinstance(
        _lin_method(
            qc_default,
            hidden_size,
            2 * inter,
            "mtp.layers.0.mlp.shared_expert.gate_up_proj",
        ),
        NPUW8A16G256LinearMethod,
    )
    assert isinstance(
        _lin_method(
            qc_default,
            inter,
            hidden_size,
            "mtp.layers.0.mlp.shared_expert.down_proj",
        ),
        NPUW8A16G256LinearMethod if shared_down_quantized else UnquantizedLinearMethod,
    )
    assert isinstance(
        _lin_method(qc_default, hidden_size, 256, "mtp.layers.0.mlp.gate"),
        UnquantizedLinearMethod,
    )
    assert isinstance(
        _lin_method(qc_default, hidden_size, hidden_size, "mtp.fc_hidden"),
        UnquantizedLinearMethod,
    )

    # 2) Clean BF16 ablation via SGLANG_QUAROT_G32_MTP_W8A16=0
    monkeypatch.setenv("SGLANG_QUAROT_G32_MTP_W8A16", "0")
    qc_ablation = built_quant_config(mc_draft, LoadConfig())
    assert isinstance(qc_ablation, QuaRotG32Config)
    assert qc_ablation.mtp_w8a16 is False
    assert isinstance(
        qc_ablation.get_quant_method(moe, "mtp.layers.0.mlp.experts"),
        UnquantizedFusedMoEMethod,
    )
    assert isinstance(
        _lin_method(
            qc_ablation,
            hidden_size,
            2 * inter,
            "mtp.layers.0.mlp.shared_expert.gate_up_proj",
        ),
        UnquantizedLinearMethod,
    )
    # Target model layers still stay QuaRot G32 W4A8
    assert isinstance(
        qc_ablation.get_quant_method(moe, "model.layers.0.mlp.experts"),
        NPUQuaRotG32MoEMethod,
    )

    # 3) Explicit --speculative-draft-model-quantization w8a16_g256
    mc_draft_w8 = ModelConfig(
        model_path=model_path,
        trust_remote_code=True,
        is_draft_model=True,
        quantization="w8a16_g256",
        is_draft_quantization_explicit=True,
    )
    assert mc_draft_w8.quantization == "w8a16_g256"
    qc_w8 = built_quant_config(mc_draft_w8, LoadConfig())
    assert isinstance(qc_w8, NpuW8A16G256Config)
    assert isinstance(
        qc_w8.get_quant_method(moe, "mtp.layers.0.mlp.experts"),
        NPUW8A16G256OnlineMoEMethod,
    )

    # 4) Explicit --speculative-draft-model-quantization unquant opt-out
    mc_draft_unquant = ModelConfig(
        model_path=model_path,
        trust_remote_code=True,
        is_draft_model=True,
        quantization=None,
        is_draft_quantization_explicit=True,
    )
    assert mc_draft_unquant.quantization is None
    assert built_quant_config(mc_draft_unquant, LoadConfig()) is None
