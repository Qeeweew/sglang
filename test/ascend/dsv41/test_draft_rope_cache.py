"""Verify DSpark draft RoPE deduplication, native gather_cos_sin, zero-launch compact carriers, and NPU Graph mutated replay."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401


def _reference_gather_rope(freqs_cis: torch.Tensor, positions: torch.Tensor):
    """Unfused Torch reference matching the pre-optimization 7-op gather_rope."""
    from sglang.srt.hardware_backend.npu.dsv41.kernels.ops.position_quant import (
        RopeTables,
    )

    table = torch.view_as_real(freqs_cis).flatten(-2)
    limit = table.shape[0]
    half = table.shape[1] // 2
    cos_pad = torch.cat((table[:, 0::2], table.new_ones((1, half))), dim=0).contiguous()
    sin_pad = torch.cat((table[:, 1::2], table.new_zeros((1, half))), dim=0).contiguous()
    pos = positions.long().reshape(-1)
    valid = (pos >= 0) & (pos < limit)
    idx = torch.where(valid, pos, limit)
    return RopeTables(
        cos_pad.index_select(0, idx),
        sin_pad.index_select(0, idx),
        valid.int(),
        None,
    )


def _make_freqs(limit: int, device: torch.device, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    phase = torch.randn((limit, 32), generator=g, dtype=torch.float32)
    return torch.polar(torch.ones_like(phase), phase).to(device)


class _DummyStageAttn(torch.nn.Module):
    def __init__(self, layer_id: int, freqs_cis: torch.Tensor, heads: int, device: torch.device):
        super().__init__()
        self.layer_id = layer_id
        self.is_dsv41 = True
        self.n_local_heads = heads
        self.n_local_groups = 2
        self.head_dim = 512
        self.o_lora_rank = 64
        self.qk_nope_head_dim = 448
        self.q_head_norm = True
        self.eps = 1e-6
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.register_buffer(
            "_q_post_norm_weight",
            torch.ones(self.head_dim, dtype=torch.bfloat16, device=device),
            persistent=False,
        )
        g = torch.Generator().manual_seed(100 + layer_id)
        self._wkv_w = (torch.randn((64, 512), generator=g) * 0.125).bfloat16().to(device)
        self._wqa_w = (torch.randn((64, 64), generator=g) * 0.125).bfloat16().to(device)
        self._wqb_w = (
            (torch.randn((64, heads * 512), generator=g) * 0.05).bfloat16().to(device)
        )
        self._woa_w = (
            (torch.randn((2, 64, (heads // 2) * 512), generator=g) * 0.05)
            .bfloat16()
            .to(device)
        )
        self._wob_w = (torch.randn((128, 64), generator=g) * 0.05).bfloat16().to(device)
        self.wo_a = SimpleNamespace(weight=self._woa_w)
        self.attn = SimpleNamespace(layer_id=layer_id)
        self._sink = torch.zeros(heads, dtype=torch.float32, device=device)

    def wkv(self, x):
        return (x @ self._wkv_w, None)

    def kv_norm(self, kv):
        return torch.nn.functional.rms_norm(kv, (512,), eps=self.eps)

    def wq_a(self, x):
        return (x @ self._wqa_w, None)

    def q_norm(self, low):
        return torch.nn.functional.rms_norm(low, (64,), eps=self.eps)

    def wq_b(self, low):
        return (low @ self._wqb_w, None)

    def wo_b(self, value):
        return (value @ self._wob_w, None)

    def _local_attn_sink(self, *, kernel_num_heads):
        assert kernel_num_heads == self.n_local_heads
        return self._sink


class _DummyDraftModel(torch.nn.Module):
    def __init__(self, freqs_list, heads: int, device: torch.device, model_type="deepseek_v41"):
        super().__init__()
        self.config = SimpleNamespace(model_type=model_type)
        self.stages = torch.nn.ModuleList(
            [
                torch.nn.Module()
                for _ in range(len(freqs_list))
            ]
        )
        for i, freqs in enumerate(freqs_list):
            self.stages[i].self_attn = _DummyStageAttn(i, freqs, heads, device)
        g = torch.Generator().manual_seed(909)
        self._proj_w = (torch.randn((64, 64), generator=g) * 0.2).bfloat16().to(device)

    def project_target_hidden(self, main_hidden):
        return main_hidden @ self._proj_w


class _RecordingBackend:
    """Deterministic attention backend that records rotated KV/Q and returns a fresh O."""

    def __init__(self):
        self.stored_kv = {}
        self.seen_q = {}

    def store_cache(self, *, layer_id, swa_k, forward_batch):
        self.stored_kv[layer_id] = swa_k.clone()

    def forward(self, q, k, v, layer, forward_batch, *, attn_sink, **kwargs):
        self.seen_q[layer.layer_id] = q.clone()
        # Deterministic linear combination of Q and K (fresh tensor, like DraftAttention).
        return (q * 0.5 + k.unsqueeze(1) * 0.25).to(q.dtype).contiguous()


@unittest.skipUnless(
    torch.npu.is_available(),
    "requires a visible Ascend NPU",
)
class TestDraftRopeCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.environ import envs

        os.environ["SGLANG_DSV41_910B"] = "1"
        cls._cp2_override = envs.SGLANG_OPT_DSV41_GROUP_CP2_DP2.override("0")
        cls._cp2_override.__enter__()
        cls.device = torch.device("npu:0")
        torch.npu.set_device(cls.device)

    @classmethod
    def tearDownClass(cls):
        cls._cp2_override.__exit__(None, None, None)

    @torch.inference_mode()
    def test_deduplicate_and_compact_rope_storage(self):
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
        from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
            compact_rope_storage,
        )

        base = _make_freqs(128, self.device, seed=1)
        other = _make_freqs(128, self.device, seed=2)
        # 3 draft stages with 3 distinct clones of the same RoPE table + 1 distinct table
        model = _DummyDraftModel(
            [base.clone(), base.clone(), base.clone()], heads=16, device=self.device
        )
        # Register a legacy Dsv4NpuRoPE entry on a duplicate to ensure cleanup
        dup_id = id(model.stages[1].self_attn.freqs_cis)
        Dsv4NpuRoPE.for_freqs(model.stages[1].self_attn.freqs_cis)
        self.assertIn(dup_id, Dsv4NpuRoPE._instances)

        # Also add a module with a distinct table and a module with a read-only property
        class _DistinctModule(torch.nn.Module):
            def __init__(self, f):
                super().__init__()
                self.register_buffer("freqs_cis", f, persistent=False)

        class _PropModule(torch.nn.Module):
            @property
            def freqs_cis(self):
                return other

        model.extra_distinct = _DistinctModule(other.clone())
        model.extra_prop = _PropModule()

        self.assertEqual(
            len({id(s.self_attn.freqs_cis) for s in model.stages}),
            3,
        )
        compact_rope_storage(model)
        self.assertEqual(
            len({id(s.self_attn.freqs_cis) for s in model.stages}),
            1,
        )
        # Distinct table stays distinct; duplicate Dsv4NpuRoPE instance popped.
        self.assertNotEqual(
            id(model.extra_distinct.freqs_cis),
            id(model.stages[0].self_attn.freqs_cis),
        )
        self.assertNotIn(dup_id, Dsv4NpuRoPE._instances)
        # Compact native table was warmed on canonical freqs_cis.
        self.assertTrue(hasattr(model.stages[0].self_attn.freqs_cis, "_dsv41_cos_sin_padded"))

    @torch.inference_mode()
    def test_gather_rope_bitwise_parity_edges(self):
        from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
            gather_rope,
        )

        for limit in (0, 17, 256):
            freqs = _make_freqs(limit, self.device, seed=11 + limit)
            for m in (0, 1, 7, 16, 33, 128, 257):
                g = torch.Generator().manual_seed(1000 + limit * 10 + m)
                raw = torch.randint(-4, limit + 5, (m,), generator=g, dtype=torch.int64)
                for dtype in (torch.int64, torch.int32):
                    pos = raw.to(dtype=dtype, device=self.device)
                    actual = gather_rope(freqs, pos)
                    expected = _reference_gather_rope(freqs, pos)
                    self.assertTrue(torch.equal(actual.cos.cpu(), expected.cos.cpu()))
                    self.assertTrue(torch.equal(actual.sin.cpu(), expected.sin.cpu()))
                    self.assertTrue(torch.equal(actual.valid.cpu(), expected.valid.cpu()))
                    self.assertIsNone(actual.slots)

            # Non-contiguous 1D and 2D positions
            base_pos = torch.arange(-2, 30, dtype=torch.int64, device=self.device)
            for pos in (base_pos[::2], base_pos[:12].view(3, 4)):
                actual = gather_rope(freqs, pos)
                expected = _reference_gather_rope(freqs, pos)
                self.assertTrue(torch.equal(actual.cos.cpu(), expected.cos.cpu()))
                self.assertTrue(torch.equal(actual.sin.cpu(), expected.sin.cpu()))
                self.assertTrue(torch.equal(actual.valid.cpu(), expected.valid.cpu()))

        # CPU fallback path
        freqs_cpu = _make_freqs(32, torch.device("cpu"), seed=55)
        pos_cpu = torch.tensor([-1, 0, 15, 31, 32], dtype=torch.int32)
        actual_cpu = gather_rope(freqs_cpu, pos_cpu)
        expected_cpu = _reference_gather_rope(freqs_cpu, pos_cpu)
        self.assertTrue(torch.equal(actual_cpu.cos, expected_cpu.cos))
        self.assertTrue(torch.equal(actual_cpu.sin, expected_cpu.sin))
        self.assertTrue(torch.equal(actual_cpu.valid, expected_cpu.valid))

    @torch.inference_mode()
    def test_target_rope_position_cache_and_adapt_rotary_forward_inverse(self):
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj

        freqs = _make_freqs(256, self.device, seed=31)
        layer = SimpleNamespace(is_dsv41=True, freqs_cis=freqs)
        get_cache = proj.adapt_rope_positions(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )
        rotary = proj.adapt_rotary(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )

        m = 37
        pos = torch.randint(-2, 260, (m,), dtype=torch.int64, device=self.device)
        fb = SimpleNamespace()
        calls = []
        real_gather = proj.gather_rope

        def spy_gather(f, p):
            calls.append(p)
            return real_gather(f, p)

        with patch.object(proj, "gather_rope", side_effect=spy_gather):
            proj.prime_rope([layer, layer], fb, pos)
            self.assertEqual(len(calls), 1)
            # Verify 3-tuple memo contract required by backend.py CED tail narrowing
            for key, (_, trig, _) in fb._dsv41_rope_memo.items():
                self.assertEqual(key, id(freqs))
                self.assertEqual(tuple(trig.cos.shape), (m, 32))

            q_base = torch.randn((m, 16, 512), dtype=torch.bfloat16, device=self.device)
            kv_base = torch.randn((m, 1, 512), dtype=torch.bfloat16, device=self.device)
            ref_trig = _reference_gather_rope(freqs, pos)
            op = proj.position_operator(self.device)

            for inverse in (False, True):
                cos4, sin4 = get_cache(layer, fb, pos, torch.bfloat16, inverse=inverse)
                # Zero-launch carrier (not a materialized 64-lane tensor)
                self.assertNotIsInstance(cos4, torch.Tensor)
                self.assertEqual(cos4.shape, (m, 1, 1, 64))
                self.assertEqual(len(calls), 1)

                q_act, kv_act = q_base.clone(), kv_base.clone()
                rotary(q_act, kv_act, cos4, sin4, qk_nope_dim=448)

                q_ref = op.rope(q_base.clone(), ref_trig.cos, ref_trig.sin, inverse=inverse)
                kv_ref = op.rope(kv_base.clone(), ref_trig.cos, ref_trig.sin, inverse=inverse)
                self.assertTrue(torch.equal(q_act.cpu(), q_ref.cpu()))
                self.assertTrue(torch.equal(kv_act.cpu(), kv_ref.cpu()))

            # Plain 64-lane tensor fallback through adapt_rotary still works bit-exact
            cos64 = ref_trig.cos.repeat_interleave(2, dim=-1).view(m, 1, 1, 64)
            sin64 = ref_trig.sin.repeat_interleave(2, dim=-1).view(m, 1, 1, 64)
            q_plain = q_base.clone()
            rotary(q_plain, None, cos64, sin64, qk_nope_dim=448)
            q_ref_fwd = op.rope(q_base.clone(), ref_trig.cos, ref_trig.sin, inverse=False)
            self.assertTrue(torch.equal(q_plain.cpu(), q_ref_fwd.cpu()))

    @torch.inference_mode()
    def test_draft_forward_gather_count_and_exact_parity(self):
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj
        from sglang.srt.hardware_backend.npu.dsv41.dspark import draft
        from sglang.srt.model_executor.forward_mode import ForwardMode

        base = _make_freqs(256, self.device, seed=41)
        model = _DummyDraftModel(
            [base.clone(), base.clone(), base.clone()], heads=16, device=self.device
        )
        proj.compact_rope_storage(model)

        attn_forward = draft.adapt_forward(
            lambda *args, **kwargs: self.fail("unexpected attention fallback")
        )
        model_forward = draft.adapt_model_forward(
            lambda m, ids, pos, batch, embeds: SimpleNamespace(
                hidden_states=self._run_stages(attn_forward, m, pos, embeds, batch)
            )
        )

        m = 24
        hidden = torch.randn((m, 64), dtype=torch.bfloat16, device=self.device)
        input_ids = torch.arange(m, dtype=torch.int64, device=self.device)

        for pos_dtype in (torch.int64, torch.int32):
            positions = torch.randint(0, 256, (m,), dtype=pos_dtype, device=self.device)
            batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            backend = _RecordingBackend()
            calls = []
            real_gather = proj.gather_rope

            def spy_gather(f, p):
                calls.append((id(f), p))
                return real_gather(f, p)

            with (
                patch.object(proj, "gather_rope", side_effect=spy_gather),
                patch(
                    "sglang.srt.model_executor.forward_context.get_attn_backend",
                    return_value=backend,
                ),
            ):
                out = model_forward(model, input_ids, positions, batch, hidden.clone())

            # 3 stages x 3 rotates (kv, q, o_inv) = 9 uses, but only 1 gather_rope!
            self.assertEqual(len(calls), 1, f"expected 1 gather_rope for {pos_dtype}")

            # Independent baseline reference using unfused _reference_gather_rope
            ref_backend = _RecordingBackend()
            ref_out = self._run_stages_reference(model, positions, hidden.clone(), ref_backend)
            self.assertTrue(torch.equal(out.hidden_states.cpu(), ref_out.cpu()))
            for i in range(3):
                self.assertTrue(
                    torch.equal(backend.stored_kv[i].cpu(), ref_backend.stored_kv[i].cpu())
                )
                self.assertTrue(
                    torch.equal(backend.seen_q[i].cpu(), ref_backend.seen_q[i].cpu())
                )

        # Idle mode must skip prime_rope completely (0 gather_rope calls)
        idle_calls = []
        idle_batch = SimpleNamespace(forward_mode=ForwardMode.IDLE)
        with (
            patch.object(proj, "gather_rope", side_effect=lambda *a: idle_calls.append(a)),
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=_RecordingBackend(),
            ),
        ):
            idle_out = model_forward(
                model,
                input_ids,
                torch.zeros(m, dtype=torch.int64, device=self.device),
                idle_batch,
                hidden.clone(),
            )
        self.assertEqual(len(idle_calls), 0)
        self.assertEqual(torch.count_nonzero(idle_out.hidden_states.cpu()).item(), 0)

        # Non-deepseek_v41 skips prime_rope completely
        other_model = _DummyDraftModel([base.clone()], heads=16, device=self.device, model_type="deepseek_v4")
        other_calls = []
        delegated = []
        other_fwd = draft.adapt_model_forward(lambda *args: (delegated.append(args), "ok")[1])
        with patch.object(proj, "gather_rope", side_effect=lambda *a: other_calls.append(a)):
            res = other_fwd(
                other_model,
                input_ids,
                torch.zeros(m, dtype=torch.int64, device=self.device),
                SimpleNamespace(forward_mode=ForwardMode.DECODE),
                hidden,
            )
        self.assertEqual(res, "ok")
        self.assertEqual(len(delegated), 1)
        self.assertEqual(len(other_calls), 0)

    @torch.inference_mode()
    def test_draft_forward_group_cp2_dp2_primes_sliced_positions(self):
        from sglang.srt.hardware_backend.npu.dsv41 import group_cp2_dp2
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj
        from sglang.srt.hardware_backend.npu.dsv41.dspark import draft
        from sglang.srt.model_executor.forward_mode import ForwardMode

        base = _make_freqs(256, self.device, seed=51)
        model = _DummyDraftModel(
            [base.clone(), base.clone(), base.clone()], heads=16, device=self.device
        )
        proj.compact_rope_storage(model)

        m = 12
        half = 6
        hidden = torch.randn((m, 64), dtype=torch.bfloat16, device=self.device)
        input_ids = torch.arange(m, dtype=torch.int64, device=self.device)
        positions = torch.randint(0, 256, (m,), dtype=torch.int64, device=self.device)

        class _FakeShape:
            width = 6

            def slice(self, x, *, role):
                return x[:half].contiguous()

            def gather(self, x, *, role):
                return x

        class _FakeGroupedBackend(draft.DSV41DraftBackend):
            def __init__(self):
                self.forward_metadata = SimpleNamespace(group_decode=_FakeShape())
                self.stored_kv = {}
                self.seen_q = {}
                self.mirrored = False

            def store_cache(self, *, layer_id, swa_k, forward_batch):
                self.stored_kv[layer_id] = swa_k.clone()

            def forward(self, q, k, v, layer, forward_batch, *, attn_sink, **kwargs):
                self.seen_q[layer.layer_id] = q.clone()
                return (q * 0.5 + k.unsqueeze(1) * 0.25).to(q.dtype).contiguous()

            def mirror_group_swa(self, stages):
                self.mirrored = True

        backend = _FakeGroupedBackend()
        attn_forward = draft.adapt_forward(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )
        model_forward = draft.adapt_model_forward(
            lambda mdl, ids, pos, batch, embeds: SimpleNamespace(
                hidden_states=self._run_stages(attn_forward, mdl, pos, embeds, batch)
            )
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            batch_size=2,
            spec_info=SimpleNamespace(num_tokens_per_req=6),
        )
        calls = []
        real_gather = proj.gather_rope

        def spy_gather(f, p):
            calls.append(p.shape)
            return real_gather(f, p)

        with (
            patch.object(group_cp2_dp2, "decode_step", return_value=True),
            patch.object(group_cp2_dp2, "prepare_moe_rows", lambda *a, **kw: None),
            patch.object(proj, "gather_rope", side_effect=spy_gather),
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
        ):
            out = model_forward(model, input_ids, positions, batch, hidden.clone())

        self.assertTrue(backend.mirrored)
        # Only 1 gather_rope call, on the sliced length (half=6)!
        self.assertEqual(calls, [(half,)])
        ref_backend = _RecordingBackend()
        ref_out = self._run_stages_reference(
            model, positions[:half].contiguous(), hidden[:half].clone(), ref_backend
        )
        self.assertTrue(torch.equal(out.hidden_states.cpu(), ref_out.cpu()))

    @torch.inference_mode()
    def test_draft_inject_gather_count_and_exact_parity(self):
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj
        from sglang.srt.hardware_backend.npu.dsv41.dspark import draft

        base = _make_freqs(256, self.device, seed=61)
        model = _DummyDraftModel(
            [base.clone(), base.clone(), base.clone()], heads=16, device=self.device
        )
        proj.compact_rope_storage(model)
        inject = draft.adapt_inject(lambda *a, **kw: self.fail("unexpected fallback"))

        rows = 31
        main_hidden = torch.randn((rows, 64), dtype=torch.bfloat16, device=self.device)
        positions = torch.randint(-2, 260, (rows,), dtype=torch.int64, device=self.device)
        swa_loc = torch.arange(rows, dtype=torch.int64, device=self.device)
        swa_loc[1::4] = -1

        actual_buf = torch.full((3, rows + 2, 1, 512), -7.0, dtype=torch.bfloat16, device=self.device)
        calls = []
        real_gather = proj.gather_rope

        def spy_gather(f, p):
            calls.append(id(f))
            return real_gather(f, p)

        with patch.object(proj, "gather_rope", side_effect=spy_gather):
            inject(
                model,
                main_hidden=main_hidden,
                swa_loc=swa_loc,
                positions=positions,
                pool=SimpleNamespace(get_swa_buffer=actual_buf.__getitem__),
            )
        # 3 stages share one freqs_cis -> 3 -> 1 gather_rope!
        self.assertEqual(len(calls), 1)

        # Compare bitwise against unfused reference per stage
        op = proj.position_operator(self.device)
        expected_buf = torch.full_like(actual_buf, -7.0)
        main = model.project_target_hidden(main_hidden)
        for stage in model.stages:
            layer = stage.self_attn
            trig = _reference_gather_rope(layer.freqs_cis, positions)
            kv = layer.kv_norm(layer.wkv(main)[0]).contiguous()
            kv = op.rope(kv, trig.cos, trig.sin)
            op.scatter_bf16(kv, swa_loc, expected_buf[layer.layer_id].squeeze(2))
        self.assertTrue(torch.equal(actual_buf.cpu(), expected_buf.cpu()))

        # Distinct freqs_cis across stages still computes each unique table accurately (2 calls)
        model.stages[2].self_attn.freqs_cis = _make_freqs(256, self.device, seed=62)
        calls.clear()
        actual_buf.fill_(-7.0)
        with patch.object(proj, "gather_rope", side_effect=spy_gather):
            inject(
                model,
                main_hidden=main_hidden,
                swa_loc=swa_loc,
                positions=positions,
                pool=SimpleNamespace(get_swa_buffer=actual_buf.__getitem__),
            )
        self.assertEqual(len(calls), 2)
        expected_buf.fill_(-7.0)
        for stage in model.stages:
            layer = stage.self_attn
            trig = _reference_gather_rope(layer.freqs_cis, positions)
            kv = layer.kv_norm(layer.wkv(main)[0]).contiguous()
            kv = op.rope(kv, trig.cos, trig.sin)
            op.scatter_bf16(kv, swa_loc, expected_buf[layer.layer_id].squeeze(2))
        self.assertTrue(torch.equal(actual_buf.cpu(), expected_buf.cpu()))

    @torch.inference_mode()
    def test_npu_graph_capture_and_mutated_positions_replay(self):
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj
        from sglang.srt.hardware_backend.npu.dsv41.dspark import draft
        from sglang.srt.model_executor.forward_mode import ForwardMode

        base = _make_freqs(512, self.device, seed=71)
        model = _DummyDraftModel(
            [base.clone(), base.clone(), base.clone()], heads=16, device=self.device
        )
        # compact_rope_storage deduplicates and pre-warms native gather_cos_sin!
        proj.compact_rope_storage(model)

        attn_forward = draft.adapt_forward(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )
        model_forward = draft.adapt_model_forward(
            lambda mdl, ids, pos, batch, embeds: SimpleNamespace(
                hidden_states=self._run_stages(attn_forward, mdl, pos, embeds, batch)
            )
        )
        get_cache = proj.adapt_rope_positions(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )
        rotary = proj.adapt_rotary(
            lambda *args, **kwargs: self.fail("unexpected fallback")
        )
        target_layer = SimpleNamespace(is_dsv41=True, freqs_cis=model.stages[0].self_attn.freqs_cis)

        # Fixed Graph I/O buffers at a batch size M=18 (distinct from the 1-row prepare!)
        m = 18
        input_ids = torch.arange(m, dtype=torch.int64, device=self.device)
        positions = torch.arange(m, dtype=torch.int64, device=self.device)
        hidden = torch.randn((m, 64), dtype=torch.bfloat16, device=self.device)
        target_q_in = torch.randn((m, 16, 512), dtype=torch.bfloat16, device=self.device)
        target_q_fwd = torch.empty_like(target_q_in)
        target_q_inv = torch.empty_like(target_q_in)
        draft_out = torch.empty_like(hidden)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        class _GraphBackend:
            def store_cache(self, *, layer_id, swa_k, forward_batch):
                pass

            def forward(self, q, k, v, layer, forward_batch, *, attn_sink, **kwargs):
                return (q * 0.5 + k.unsqueeze(1) * 0.25).to(q.dtype).contiguous()

        backend = _GraphBackend()

        def step():
            res = model_forward(model, input_ids, positions, batch, hidden)
            draft_out.copy_(res.hidden_states)
            # Also exercise target _get_npu_rope_position_cache + adapt_rotary (fwd & inv)
            cos_f, sin_f = get_cache(target_layer, batch, positions, torch.bfloat16, inverse=False)
            target_q_fwd.copy_(target_q_in)
            rotary(target_q_fwd, None, cos_f, sin_f, qk_nope_dim=448)
            cos_i, sin_i = get_cache(target_layer, batch, positions, torch.bfloat16, inverse=True)
            target_q_inv.copy_(target_q_in)
            rotary(target_q_inv, None, cos_i, sin_i, qk_nope_dim=448)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with (
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=backend,
            ),
            torch.npu.stream(stream),
        ):
            for _ in range(2):
                step()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                step()

        op = proj.position_operator(self.device)
        # Replay with 3 distinct mutated position batches (including OOB & negative positions!)
        pos_batches = [
            torch.tensor(
                [0, 5, 17, 100, 511, -1, 512, 42, 9, 10, 11, 12, 300, 250, 77, 88, 99, 1],
                dtype=torch.int64,
            ),
            torch.tensor(
                [511, 510, 3, 2, 1, 0, -5, 600, 200, 199, 198, 197, 50, 51, 52, 53, 54, 55],
                dtype=torch.int64,
            ),
            torch.tensor(
                [-1, -2, 512, 999, 123, 234, 345, 456, 12, 23, 34, 45, 56, 67, 78, 89, 90, 0],
                dtype=torch.int64,
            ),
        ]
        prev_out = None
        for step_idx, new_pos in enumerate(pos_batches):
            g = torch.Generator().manual_seed(500 + step_idx)
            new_hidden = torch.randn((m, 64), generator=g).bfloat16()
            new_q = torch.randn((m, 16, 512), generator=g).bfloat16()
            positions.copy_(new_pos)
            hidden.copy_(new_hidden)
            target_q_in.copy_(new_q)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()

            ref_backend = _RecordingBackend()
            ref_draft = self._run_stages_reference(model, positions, hidden.clone(), ref_backend)
            self.assertTrue(
                torch.equal(draft_out.cpu(), ref_draft.cpu()),
                f"draft graph replay mismatch at step {step_idx}",
            )
            ref_trig = _reference_gather_rope(target_layer.freqs_cis, positions)
            ref_q_fwd = op.rope(target_q_in.clone(), ref_trig.cos, ref_trig.sin, inverse=False)
            ref_q_inv = op.rope(target_q_in.clone(), ref_trig.cos, ref_trig.sin, inverse=True)
            self.assertTrue(
                torch.equal(target_q_fwd.cpu(), ref_q_fwd.cpu()),
                f"target fwd graph replay mismatch at step {step_idx}",
            )
            self.assertTrue(
                torch.equal(target_q_inv.cpu(), ref_q_inv.cpu()),
                f"target inv graph replay mismatch at step {step_idx}",
            )
            if prev_out is not None:
                self.assertFalse(torch.equal(draft_out.cpu(), prev_out))
            prev_out = draft_out.cpu().clone()


    @torch.inference_mode()
    def test_npu_graph_capture_cold_batch_size_after_compact_prepare(self):
        """compact_rope_storage warms gather_cos_sin so capture works at any new batch size."""
        from sglang.srt.hardware_backend.npu.dsv41.attention import projections as proj

        # Fresh table length never seen before in this process (limit=313)
        limit = 313
        freqs = _make_freqs(limit, self.device, seed=81)
        model = _DummyDraftModel(
            [freqs.clone(), freqs.clone(), freqs.clone()], heads=16, device=self.device
        )
        # Only compact_rope_storage runs before Graph capture (NO eager gather_rope at M=29!)
        proj.compact_rope_storage(model)
        shared = model.stages[0].self_attn.freqs_cis

        m = 29
        positions = torch.arange(m, dtype=torch.int64, device=self.device)
        cos_out = torch.empty((m, 32), dtype=torch.float32, device=self.device)
        sin_out = torch.empty((m, 32), dtype=torch.float32, device=self.device)
        valid_out = torch.empty((m,), dtype=torch.int32, device=self.device)
        fb = SimpleNamespace()
        attns = [s.self_attn for s in model.stages]

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        with torch.npu.stream(stream):
            with torch.npu.graph(graph, stream=stream):
                proj.prime_rope(attns, fb, positions)
                trig = proj.cached_rope(shared, positions, fb)
                cos_out.copy_(trig.cos)
                sin_out.copy_(trig.sin)
                valid_out.copy_(trig.valid)

        for seed in (1, 2):
            g = torch.Generator().manual_seed(900 + seed)
            new_pos = torch.randint(-3, limit + 5, (m,), generator=g, dtype=torch.int64)
            positions.copy_(new_pos)
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            ref = _reference_gather_rope(shared, positions)
            self.assertTrue(torch.equal(cos_out.cpu(), ref.cos.cpu()))
            self.assertTrue(torch.equal(sin_out.cpu(), ref.sin.cpu()))
            self.assertTrue(torch.equal(valid_out.cpu(), ref.valid.cpu()))

    def _run_stages(self, attn_forward, model, positions, x, batch):
        for stage in model.stages:
            x = attn_forward(stage.self_attn, positions, x, batch)
        return x

    def _run_stages_reference(self, model, positions, x, backend):
        from sglang.srt.hardware_backend.npu.dsv41.attention.projections import (
            position_operator,
        )
        from sglang.srt.models.deepseek_v4 import _apply_wo_a_bf16_matmul

        op = position_operator(x.device)
        for stage in model.stages:
            layer = stage.self_attn
            trig = _reference_gather_rope(layer.freqs_cis, positions)
            kv, _ = layer.wkv(x)
            kv = op.rope(layer.kv_norm(kv).contiguous(), trig.cos, trig.sin)
            backend.store_cache(layer_id=layer.layer_id, swa_k=kv, forward_batch=None)
            low = layer.q_norm(layer.wq_a(x)[0])
            q = layer.wq_b(low)[0].view(-1, layer.n_local_heads, layer.head_dim)
            if layer.q_head_norm:
                q = torch_npu.npu_rms_norm(q, layer._q_post_norm_weight, layer.eps)[0]
            q = op.rope(q.contiguous(), trig.cos, trig.sin)
            o = backend.forward(
                q, kv, kv, layer.attn, None, attn_sink=layer._local_attn_sink(kernel_num_heads=layer.n_local_heads)
            )
            o = op.rope(o.contiguous(), trig.cos, trig.sin, inverse=True)
            grouped = o.view(o.shape[0], layer.n_local_groups, -1)
            weight = layer.wo_a.weight.view(layer.n_local_groups, layer.o_lora_rank, -1)
            o = _apply_wo_a_bf16_matmul(
                grouped, weight, is_decode=True, is_target_verify=False
            )
            x = layer.wo_b(o.reshape(o.shape[0], -1))[0]
        return x


if __name__ == "__main__":
    unittest.main()
