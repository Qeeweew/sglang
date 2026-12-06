"""Unit & simulation tests for Heterogeneous MoE Adaptive Speculative Step Control.

Covers:
  1. Shared zero-dependency telemetry bridge (HeteroMoETelemetry).
  2. Unbiased right-censored position-wise acceptance estimation.
  3. Active-expert fan-out prior matching empirical 3.66-3.79x at M=6, E=384, k=6.
  4. Online latency model refinement, global scaling, hit-rate delta, c_cpu calibration.
  5. Optimal step convergence across alpha in {0.25, 0.55, 0.85} (pure-NPU & offload).
  6. Domain-shift recovery (0.25 -> 0.85 -> 0.25) with periodic upward probing.
  7. CPU-offload vs pure-NPU divergence: default heuristic vs hetero_moe TPS win.
  8. DeepSeek V4.1 DSpark planner & dsv41/dspark/worker pure-NPU invariance + offload trimming.
  9. SGLang AdaptiveController / adaptive_unsupported_reason / NEXTN / zero-recapture wiring.
"""

from __future__ import annotations

import json
import os
import random
import threading
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import (
    AdaptiveSpeculativeParams,
    adaptive_unsupported_reason,
    create_adaptive_spec_policy,
    resolve_candidate_steps_from_config,
)
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
    HeteroMoEDSparkCostModel,
    compute_verify_token_budget,
)
from sglang.srt.speculative.dspark_components.dspark_sps import (
    SpsCostTable,
    build_uninitialized_sps_table,
)
from sglang.srt.speculative.hetero_adaptive_policy import (
    HeteroMoEAdaptivePolicy,
    HeteroMoELatencyModel,
    RightCensoredAcceptanceEstimator,
    estimate_active_experts,
)
from sglang.srt.speculative.hetero_moe_telemetry import (
    HeteroMoETelemetry,
    clear_synthetic_profile,
    report_cache_metrics,
    reset_hetero_moe_telemetry,
    set_synthetic_profile,
    snapshot,
)


def _sample_geom_accepts(rng: random.Random, bs: int, s: int, alpha: float) -> list[int]:
    """Sample right-censored geometric draft acceptance counts c_i in {0..s}."""
    out: list[int] = []
    for _ in range(bs):
        c = 0
        while c < s and rng.random() < alpha:
            c += 1
        out.append(c)
    return out


def _sample_per_pos_accepts(
    rng: random.Random, bs: int, alphas: list[float]
) -> list[int]:
    out: list[int] = []
    for _ in range(bs):
        c = 0
        for a in alphas:
            if rng.random() < a:
                c += 1
            else:
                break
        out.append(c)
    return out


def _true_expected_tokens(alpha: float, s: int) -> float:
    total = 1.0
    surv = 1.0
    for _ in range(s):
        surv *= alpha
        total += surv
    return total


def _true_offload_step_ms(
    bs: int,
    s: int,
    *,
    offload_enabled: bool,
    hit_rate: float,
    num_experts: int = 384,
    top_k: int = 6,
    gamma_skew: float = 0.56,
    c_cpu_ms: float = 2.5,
    beta: float = 1.05,
    t_base_0_ms: float = 12.0,
    t_tok_ms: float = 0.75,
    t_draft_0_ms: float = 1.8,
) -> float:
    m = bs * (s + 1)
    ms = t_base_0_ms + t_tok_ms * m + s * (t_draft_0_ms + 0.08 * bs)
    if offload_enabled:
        e_act = estimate_active_experts(m, num_experts, top_k, gamma_skew=gamma_skew)
        ms += c_cpu_ms * (1.0 - hit_rate) * (e_act**beta)
    return ms


@pytest.fixture(autouse=True)
def _clean_telemetry_and_env(monkeypatch):
    reset_hetero_moe_telemetry()
    for key in (
        "SGLANG_ADAPTIVE_SPEC_POLICY",
        "SGLANG_ADAPTIVE_SPEC_CANDIDATE_STEPS",
        "SGLANG_ADAPTIVE_SPEC_TRACE_PATH",
        "SGLANG_HETERO_MOE_PROFILE",
        "SGLANG_HETERO_MOE_OFFLOAD",
        "SGLANG_HETERO_MOE_HIT_RATE",
        "SGLANG_HETERO_MOE_ACTIVE_EXPERTS",
        "SGLANG_HETERO_MOE_CPU_BRANCH_MS",
        "SGLANG_HETERO_MOE_NUM_EXPERTS",
        "SGLANG_HETERO_MOE_TOP_K",
        "SGLANG_DSPARK_HETERO_ADAPTIVE",
        "SGLANG_DSPARK_HETERO_CANDIDATE_STEPS",
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    reset_hetero_moe_telemetry()


# ---------------------------------------------------------------------------
# 1. Shared Lightweight Telemetry Bridge
# ---------------------------------------------------------------------------


def test_telemetry_bridge_basic_and_env_overrides(monkeypatch):
    snap0 = snapshot()
    assert snap0.offload_enabled is False
    assert snap0.hit_rate == pytest.approx(1.0)
    assert snap0.source == "default"

    report_cache_metrics(
        hit_rate=0.62,
        active_experts_mean=22.4,
        offload_enabled=True,
        cpu_branch_ms=14.8,
        num_experts=384,
        top_k=6,
    )
    snap1 = snapshot()
    assert snap1.offload_enabled is True
    assert snap1.hit_rate == pytest.approx(0.62)
    assert snap1.miss_rate == pytest.approx(0.38)
    assert snap1.active_experts_mean == pytest.approx(22.4)
    assert snap1.cpu_branch_ms == pytest.approx(14.8)
    assert snap1.num_experts == 384
    assert snap1.top_k == 6
    assert snap1.report_count == 1
    assert snap1.source == "runtime"

    # Clamping out-of-range values
    report_cache_metrics(hit_rate=1.8, active_experts_mean=-5.0, cpu_branch_ms=-1.0)
    snap_clamp = snapshot()
    assert snap_clamp.hit_rate == pytest.approx(1.0)
    assert snap_clamp.active_experts_mean == pytest.approx(0.0)
    assert snap_clamp.cpu_branch_ms == pytest.approx(0.0)

    # Environment profile override
    monkeypatch.setenv("SGLANG_HETERO_MOE_PROFILE", "dsv41_offload")
    snap_env = snapshot()
    assert snap_env.source == "env_override"
    assert snap_env.offload_enabled is True
    assert snap_env.hit_rate == pytest.approx(0.40)
    assert snap_env.num_experts == 384
    assert snap_env.top_k == 6

    # Individual env var overrides profile
    monkeypatch.setenv("SGLANG_HETERO_MOE_HIT_RATE", "0.22")
    assert snapshot().hit_rate == pytest.approx(0.22)

    # Programmatic synthetic profile takes highest precedence
    set_synthetic_profile(hit_rate=0.77, offload_enabled=True, cpu_branch_ms=9.5)
    snap_syn = snapshot()
    assert snap_syn.source == "synthetic"
    assert snap_syn.hit_rate == pytest.approx(0.77)
    assert snap_syn.cpu_branch_ms == pytest.approx(9.5)

    clear_synthetic_profile()
    assert snapshot().source == "env_override"


def test_telemetry_thread_safety():
    tel = HeteroMoETelemetry()
    errors: list[Exception] = []

    def writer(tid: int):
        try:
            for i in range(200):
                tel.report_cache_metrics(
                    hit_rate=((tid * 17 + i) % 100) / 100.0,
                    active_experts_mean=6.0 + (i % 20),
                    offload_enabled=(i % 2 == 0),
                    cpu_branch_ms=float(i % 15),
                )
        except Exception as e:
            errors.append(e)

    def reader():
        try:
            for _ in range(200):
                s = tel.snapshot()
                assert 0.0 <= s.hit_rate <= 1.0
                assert s.active_experts_mean >= 0.0
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(4)] + [
        threading.Thread(target=reader) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert tel.snapshot().report_count == 800


# ---------------------------------------------------------------------------
# 2. Right-Censored Acceptance Estimation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("true_alpha", [0.25, 0.55, 0.85])
@pytest.mark.parametrize("censored_step", [1, 2, 3])
def test_right_censored_acceptance_unbiased_recovery(true_alpha, censored_step):
    rng = random.Random(1000 + int(true_alpha * 100) + censored_step)
    est = RightCensoredAcceptanceEstimator(
        max_steps=5, ema_alpha=0.05, init_alpha=0.5, prior_weight=0.1
    )
    for _ in range(300):
        batch = _sample_geom_accepts(rng, bs=32, s=censored_step, alpha=true_alpha)
        est.observe(batch, executed_steps=censored_step)

    assert abs(est.alpha_geom - true_alpha) < 0.03, (
        f"alpha_geom={est.alpha_geom:.4f} vs true={true_alpha} at s={censored_step}"
    )
    # Extrapolation to unobserved s=5 must match the true geometric expectation.
    pred_e5 = est.predict_expected_tokens(5)
    true_e5 = _true_expected_tokens(true_alpha, 5)
    assert abs(pred_e5 - true_e5) / true_e5 < 0.06, (
        f"pred E_tok(5)={pred_e5:.3f} vs true={true_e5:.3f} (censored at s={censored_step})"
    )


def test_per_position_decay_and_staleness_blending():
    rng = random.Random(42)
    alphas = [0.90, 0.65, 0.35]
    est = RightCensoredAcceptanceEstimator(max_steps=3, ema_alpha=0.08, prior_weight=0.1)
    for _ in range(250):
        est.observe(_sample_per_pos_accepts(rng, bs=32, alphas=alphas), executed_steps=3)

    # Check per-position differentiation: pos 1 > pos 2 > pos 3
    a1 = est.alpha_for_position(1)
    a2 = est.alpha_for_position(2)
    a3 = est.alpha_for_position(3)
    assert a1 > a2 > a3
    assert abs(a1 - 0.90) < 0.05
    assert abs(a2 - 0.65) < 0.06

    # Drop to s=1 under a sudden regime shift to alpha=0.20: stale pos 2 & 3 must
    # decay smoothly toward the live right-censored alpha_geom (~0.20).
    for _ in range(80):
        est.observe(_sample_geom_accepts(rng, bs=32, s=1, alpha=0.20), executed_steps=1)
    assert est.alpha_for_position(2) < 0.30
    assert est.alpha_for_position(3) < 0.30


# ---------------------------------------------------------------------------
# 3. Active-Expert Fan-Out Prior
# ---------------------------------------------------------------------------


def test_active_expert_fanout_matches_empirical_dsv41():
    e1 = estimate_active_experts(1, num_experts=384, top_k=6, gamma_skew=0.56)
    e6 = estimate_active_experts(6, num_experts=384, top_k=6, gamma_skew=0.56)
    ratio = e6 / e1
    assert e1 == pytest.approx(6.0, abs=1e-9)
    assert 3.66 <= ratio <= 3.79, f"Expected empirical 3.66-3.79x, got {ratio:.3f}x"

    # Boundary & monotonicity checks
    assert estimate_active_experts(0, 384, 6) == 0.0
    assert estimate_active_experts(1, 256, 8, gamma_skew=0.0) == pytest.approx(8.0)
    assert estimate_active_experts(10, 256, 8, gamma_skew=0.0) == pytest.approx(8.0)
    e_unif = estimate_active_experts(6, 384, 6, gamma_skew=1.0)
    expected_unif = 384.0 * (1.0 - (1.0 - 6.0 / 384.0) ** 6)
    assert e_unif == pytest.approx(expected_unif, rel=1e-9)

    vals = [estimate_active_experts(m, 256, 8) for m in (1, 2, 4, 8, 16, 64)]
    assert all(vals[i] < vals[i + 1] <= 256.0 for i in range(len(vals) - 1))

    # Flat offload penalty when offload_enabled=False
    lm = HeteroMoELatencyModel(num_experts=384, top_k=6)
    pure_snap = snapshot()
    assert pure_snap.offload_enabled is False
    assert lm.predict_offload_ms(1, 5, pure_snap) == 0.0


# ---------------------------------------------------------------------------
# 4. Online Latency Model Refinement
# ---------------------------------------------------------------------------


def test_online_latency_refinement_and_hit_rate_compensation():
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(hit_rate=0.90, offload_enabled=True)
    snap_hi = tel.snapshot()

    lm = HeteroMoELatencyModel(num_experts=256, top_k=8, c_cpu_ms=2.2)
    # Feed observed wall-clock latency ~2x higher than prior at (B=1, s=3)
    true_ms_hi = 42.0
    for _ in range(25):
        lm.observe_step_latency(1, 3, true_ms_hi, snap_hi)

    pred_hi = lm.predict_step_ms(1, 3, snap_hi)
    assert abs(pred_hi - true_ms_hi) / true_ms_hi < 0.08

    # Unvisited step s=2 should also scale up via global calibration factor
    assert lm._global_scale > 1.2

    # Sudden cache hit-rate drop (0.90 -> 0.20): predicted latency must jump immediately!
    tel.report_cache_metrics(hit_rate=0.20, offload_enabled=True)
    snap_lo = tel.snapshot()
    pred_lo = lm.predict_step_ms(1, 3, snap_lo)
    assert pred_lo > pred_hi + 20.0

    # Online c_cpu_ms self-calibration from reported cpu_branch_ms
    c_before = lm.c_cpu_ms
    tel.report_cache_metrics(
        hit_rate=0.40,
        active_experts_mean=20.0,
        offload_enabled=True,
        cpu_branch_ms=60.0,
    )
    snap_cpu = tel.snapshot()
    for _ in range(10):
        lm.observe_step_latency(1, 3, 80.0, snap_cpu)
    assert lm.c_cpu_ms > c_before


# ---------------------------------------------------------------------------
# 5. Optimal Step Convergence across Low / Medium / High Acceptance Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "offload,hit_rate,alpha,expected_steps",
    [
        # Pure NPU (fast verify, small incremental token cost)
        (False, 1.0, 0.25, {0, 1}),
        (False, 1.0, 0.55, {1, 2}),
        (False, 1.0, 0.85, {3}),
        # CPU Offload (large active-expert fan-out penalty!)
        (True, 0.45, 0.25, {0}),
        (True, 0.45, 0.55, {1}),
        (True, 0.45, 0.85, {2, 3}),
    ],
)
def test_optimal_step_convergence_regimes(offload, hit_rate, alpha, expected_steps):
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(
        hit_rate=hit_rate, offload_enabled=offload, num_experts=256, top_k=8
    )
    policy = HeteroMoEAdaptivePolicy(
        initial_steps=2,
        cfg_dict={
            "policy": "hetero_moe",
            "num_experts": 256,
            "top_k": 8,
            "warmup_batches": 4,
            "update_interval": 4,
            "min_rel_gain": 0.04,
            "probe_interval": 100,  # disable probe noise during steady-state convergence check
            "1": {"candidate_steps": [0, 1, 2, 3]},
        },
        telemetry=tel,
    )
    rng = random.Random(2026 + int(alpha * 100) + int(offload))
    bs = 1
    for _ in range(60):
        cur_s = policy.get_steps_for_batch(bs)
        step_ms = _true_offload_step_ms(
            bs,
            cur_s,
            offload_enabled=offload,
            hit_rate=hit_rate,
            num_experts=256,
            top_k=8,
            c_cpu_ms=2.2,
        )
        policy.observe_step_latency(bs, cur_s, step_ms)
        accepts = _sample_geom_accepts(rng, bs=8, s=cur_s, alpha=alpha)
        policy.on_verify_complete_with_steps(accepts, batch_size=bs, executed_steps=cur_s)

    final_step = policy.get_steps_for_batch(bs)
    assert final_step in expected_steps, (
        f"offload={offload}, alpha={alpha}: expected step in {expected_steps}, got {final_step}"
    )


# ---------------------------------------------------------------------------
# 6. Domain-Shift Recovery (0.25 -> 0.85 -> 0.25) with Periodic Upward Probe
# ---------------------------------------------------------------------------


def test_domain_shift_recovery_and_history_export(tmp_path):
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(
        hit_rate=0.45, offload_enabled=True, num_experts=256, top_k=8
    )
    trace_file = tmp_path / "trace.jsonl"
    policy = HeteroMoEAdaptivePolicy(
        initial_steps=3,
        cfg_dict={
            "policy": "hetero_moe",
            "num_experts": 256,
            "top_k": 8,
            "warmup_batches": 3,
            "update_interval": 3,
            "min_rel_gain": 0.04,
            "probe_interval": 10,
            "probe_duration": 2,
            "probe_ema_alpha": 0.6,
            "1": {"candidate_steps": [0, 1, 2, 3]},
        },
        telemetry=tel,
        trace_path=str(trace_file),
    )

    rng = random.Random(777)
    bs = 1

    def run_phase(alpha: float, n_steps: int) -> list[int]:
        steps_seen: list[int] = []
        for _ in range(n_steps):
            s = policy.get_steps_for_batch(bs)
            steps_seen.append(s)
            ms = _true_offload_step_ms(
                bs, s, offload_enabled=True, hit_rate=0.45, num_experts=256, top_k=8, c_cpu_ms=2.2
            )
            policy.observe_step_latency(bs, s, ms)
            accepts = _sample_geom_accepts(rng, bs=8, s=s, alpha=alpha)
            policy.on_verify_complete_with_steps(accepts, batch_size=bs, executed_steps=s)
        return steps_seen

    p1 = run_phase(0.25, 30)
    p2 = run_phase(0.85, 50)
    p3 = run_phase(0.25, 35)

    # Phase 1: hard math -> drops to s=0 (with brief periodic probe_duration=2 probes)
    assert p1[10:].count(0) >= 14, f"Phase 1 did not stay predominantly at 0: {p1}"
    # Phase 2: easy code -> periodic probe escapes s=0 and climbs to s >= 2!
    assert max(p2[-20:]) >= 2, f"Phase 2 failed to recover via probe: {p2}"
    # Phase 3: hard math returns -> drops cleanly back to s=0!
    assert p3[12:].count(0) >= 15, f"Phase 3 failed to return to 0: {p3}"

    # Verify structured history and trace JSONL export
    hist = policy.get_history()
    assert len(hist) == 115
    reasons = {rec["reason"] for rec in hist}
    assert "probe" in reasons
    assert "tps_optimal" in reasons

    out_json = tmp_path / "summary.json"
    policy.dump_history_json(str(out_json))
    dumped = json.loads(out_json.read_text(encoding="utf-8"))
    assert dumped["summary"]["total_steps"] == 115
    assert dumped["summary"]["num_switches"] >= 3
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 115


# ---------------------------------------------------------------------------
# 7. CPU-Offload vs Pure-NPU Divergence: Default Heuristic vs HeteroMoE
# ---------------------------------------------------------------------------


def test_cpu_offload_throughput_win_vs_default_heuristic(tmp_path):
    """Demonstrates why default acceptance-only heuristic stays at s=3/5 and loses
    throughput under CPU offload while hetero_moe drops to s=0/1 and wins."""
    cfg_path = tmp_path / "adaptive_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "warmup_batches": 4,
                "update_interval": 4,
                "1": {
                    "candidate_steps": [0, 1, 3, 5],
                    "up_hysteresis": 0.0,
                    "down_hysteresis": -0.25,
                },
            }
        ),
        encoding="utf-8",
    )

    # Empirical CPU-offloaded DeepSeek-style MoE (E=384, k=6, 3.72x fan-out at M=6)
    # under low-medium cache hit rate (0.30) and alpha=0.45:
    #   - SGLang's default AdaptiveSpeculativeParams drops from s=3 to s=1 only
    #     when ema_accept_len <= 1 - 0.5 - 0.25 = 0.25, so at alpha=0.45
    #     (E[c] ~ 0.74) it stays locked at s=3 and suffers severe CPU offload cost!
    #   - HeteroMoEAdaptivePolicy models the active-expert fan-out latency jump,
    #     drops cleanly to s=0/1, and achieves >25% higher realized TPS!
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(
        hit_rate=0.30, offload_enabled=True, num_experts=384, top_k=6
    )

    default_policy = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=str(cfg_path))
    hetero_policy = HeteroMoEAdaptivePolicy(
        initial_steps=3,
        cfg_dict={
            "policy": "hetero_moe",
            "num_experts": 384,
            "top_k": 6,
            "c_cpu_ms": 4.5,
            "warmup_batches": 4,
            "update_interval": 4,
            "probe_interval": 50,
            "1": {"candidate_steps": [0, 1, 3, 5]},
        },
        telemetry=tel,
    )

    def simulate(policy, *, is_hetero: bool, seed: int = 123, alpha: float = 0.45):
        rng = random.Random(seed)
        total_tokens = 0
        total_ms = 0.0
        steps_hist: list[int] = []
        for idx in range(120):
            s = policy.get_steps_for_batch(1)
            accepts = _sample_geom_accepts(rng, bs=1, s=s, alpha=alpha)
            step_ms = _true_offload_step_ms(
                1,
                s,
                offload_enabled=True,
                hit_rate=0.30,
                num_experts=384,
                top_k=6,
                c_cpu_ms=4.5,
            )
            if idx >= 15:
                total_tokens += 1 + accepts[0]
                total_ms += step_ms
                steps_hist.append(s)
            if is_hetero:
                policy.observe_step_latency(1, s, step_ms)
                policy.on_verify_complete_with_steps(
                    accepts, batch_size=1, executed_steps=s
                )
            else:
                policy.on_verify_complete(accepts, batch_size=1)
        return total_tokens / (total_ms / 1000.0), sum(steps_hist) / len(steps_hist)

    def_tps, def_mean_s = simulate(default_policy, is_hetero=False, alpha=0.45)
    het_tps, het_mean_s = simulate(hetero_policy, is_hetero=True, alpha=0.45)

    assert def_mean_s >= 2.4, f"Expected default heuristic to stay high (s~3), got {def_mean_s:.2f}"
    assert het_mean_s <= 1.0, f"Expected hetero_moe to drop to s=0/1, got {het_mean_s:.2f}"
    assert het_tps > def_tps * 1.25, (
        f"Expected hetero_moe TPS ({het_tps:.1f}) > 1.25x default ({def_tps:.1f})"
    )


# ---------------------------------------------------------------------------
# 8. DeepSeek V4.1 DSpark Integration
# ---------------------------------------------------------------------------


def test_dspark_pure_npu_invariance_and_offload_budget_trimming():
    from sglang.srt.hardware_backend.npu.dsv41.dspark.worker import (
        resolve_dspark_hetero_max_verify_len,
        set_active_hetero_cost_model,
    )

    tel = HeteroMoETelemetry()
    cost_model = HeteroMoEDSparkCostModel(gamma=5, telemetry=tel)
    cfg = DSparkScheduleConfig(gamma=5, min_verify_len=1, max_verify_len=6)

    # Profiled pure-NPU SPS table (mild token slope)
    sps_table = SpsCostTable(
        sample_batch_tokens=[1, 2, 4, 6, 12],
        sample_steps_per_sec=[70.0, 66.0, 60.0, 55.0, 45.0],
        max_batch_tokens=12,
    )
    # Low-medium survival probabilities for B=2 requests
    low_survival = torch.tensor(
        [
            [0.40, 0.16, 0.06, 0.02, 0.01, 0.005],
            [0.35, 0.12, 0.04, 0.01, 0.005, 0.002],
        ],
        dtype=torch.float32,
    )

    # 8A. Pure-NPU invariance: offload_enabled=False -> identical to stock!
    assert cost_model.is_active() is False
    stock_dec = compute_verify_token_budget(
        history_survival_probs=low_survival,
        sps_table=sps_table,
        cfg=cfg,
        hetero_cost_model=None,
    )
    pure_dec = compute_verify_token_budget(
        history_survival_probs=low_survival,
        sps_table=sps_table,
        cfg=cfg,
        hetero_cost_model=cost_model,
    )
    assert pure_dec.budget == stock_dec.budget
    assert pure_dec.predicted_theta == pytest.approx(stock_dec.predicted_theta)

    set_active_hetero_cost_model(cost_model)
    try:
        assert resolve_dspark_hetero_max_verify_len(rows=2, cfg=cfg) == 6

        # 8B. CPU offload enabled (low hit rate) -> trims verify budget sharply!
        tel.report_cache_metrics(
            hit_rate=0.25, offload_enabled=True, num_experts=384, top_k=6
        )
        assert cost_model.is_active() is True
        offload_dec = compute_verify_token_budget(
            history_survival_probs=low_survival,
            sps_table=sps_table,
            cfg=cfg,
            hetero_cost_model=cost_model,
        )
        assert offload_dec.budget < stock_dec.budget

        # Even with an uninitialized flat SPS table, offload trims low-survival batches
        uninit_table = build_uninitialized_sps_table(max_batch_tokens=12)
        uninit_offload_dec = compute_verify_token_budget(
            history_survival_probs=low_survival,
            sps_table=uninit_table,
            cfg=cfg,
            hetero_cost_model=cost_model,
        )
        assert uninit_offload_dec.budget <= 1

        # High survival under offload still admits deeper verify budget
        high_survival = torch.tensor(
            [
                [0.92, 0.85, 0.78, 0.72, 0.66, 0.60],
                [0.90, 0.81, 0.73, 0.66, 0.59, 0.53],
            ],
            dtype=torch.float32,
        )
        high_offload_dec = compute_verify_token_budget(
            history_survival_probs=high_survival,
            sps_table=uninit_table,
            cfg=cfg,
            hetero_cost_model=cost_model,
        )
        assert high_offload_dec.budget > uninit_offload_dec.budget

        # Online observation drives recommended_max_verify_len down under low acceptance
        for _ in range(25):
            cost_model.observe_step(
                batch_size=1,
                total_verify_tokens=6,
                step_ms=75.0,
                num_correct_drafts_per_req=[0],
            )
        eff_max = resolve_dspark_hetero_max_verify_len(rows=1, cfg=cfg)
        assert eff_max < 6, f"Expected DSpark hetero cap < 6 under 0-accept offload, got {eff_max}"
    finally:
        set_active_hetero_cost_model(None)


# ---------------------------------------------------------------------------
# 9. SGLang Wiring: NEXTN Support, Factory & Zero Graph Recapture
# ---------------------------------------------------------------------------


def test_adaptive_unsupported_reason_allows_nextn_and_factory(monkeypatch):
    from sglang.srt.server_args import ServerArgs

    for algo in ("NEXTN", "EAGLE", "EAGLE3"):
        sa = SimpleNamespace(
            speculative_algorithm=algo,
            speculative_eagle_topk=1,
            enable_dp_attention=False,
            attn_dp_size=1,
            enable_multi_layer_eagle=False,
            enable_two_batch_overlap=False,
        )
        # Patch resolving_view/resolved_view lightly by using real ServerArgs
        # or validating helper via minimal ServerArgs instance:
        real_args = ServerArgs(
            model_path="/mnt/models/Qwen4-35B-A3B",
            speculative_algorithm=algo,
            speculative_eagle_topk=1,
            skip_server_warmup=True,
        )
        reason = adaptive_unsupported_reason(real_args)
        assert reason is None, f"{algo} unexpectedly rejected: {reason}"

    monkeypatch.setenv("SGLANG_ADAPTIVE_SPEC_POLICY", "hetero_moe")
    assert resolve_candidate_steps_from_config() == [0, 1, 2, 3]
    policy = create_adaptive_spec_policy(initial_steps=3)
    assert isinstance(policy, HeteroMoEAdaptivePolicy)

    monkeypatch.setenv("SGLANG_ADAPTIVE_SPEC_CANDIDATE_STEPS", "0,1,3")
    assert resolve_candidate_steps_from_config() == [0, 1, 3]


def test_adaptive_controller_zero_recapture_across_switches():
    class MockWorker:
        def __init__(self, initial_steps: int = 3):
            self.speculative_num_steps = initial_steps
            self.speculative_num_draft_tokens = initial_steps + 1
            self.build_calls: list[int] = []
            self.apply_calls: list[int] = []

        def build_adaptive_runtime_state(
            self,
            speculative_num_steps: int,
            speculative_num_draft_tokens: int,
            cuda_graph_bs=None,
        ) -> SpecRuntimeState:
            self.build_calls.append(speculative_num_steps)
            return SpecRuntimeState(
                speculative_num_steps=speculative_num_steps,
                speculative_num_draft_tokens=speculative_num_draft_tokens,
                draft_attn_backend=f"draft_attn_{speculative_num_steps}",
                cuda_graph_runner=f"draft_graph_{speculative_num_steps}"
                if speculative_num_steps > 1
                else None,
                target_attn_backend=f"target_attn_{speculative_num_steps}",
                target_graph_runner=f"target_graph_{speculative_num_steps}",
                draft_extend_attn_backend=f"extend_attn_{speculative_num_steps}",
                cuda_graph_runner_for_draft_extend=f"extend_graph_{speculative_num_steps}",
            )

        def apply_runtime_state(self, state: SpecRuntimeState) -> None:
            self.speculative_num_steps = state.speculative_num_steps
            self.speculative_num_draft_tokens = state.speculative_num_draft_tokens
            self.apply_calls.append(state.speculative_num_steps)

    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(hit_rate=0.4, offload_enabled=True, num_experts=256, top_k=8)
    policy = HeteroMoEAdaptivePolicy(
        initial_steps=3,
        cfg_dict={
            "policy": "hetero_moe",
            "warmup_batches": 2,
            "update_interval": 2,
            "probe_interval": 8,
            "probe_duration": 2,
            "1": {"candidate_steps": [0, 1, 2, 3]},
        },
        telemetry=tel,
    )
    worker = MockWorker(initial_steps=3)
    ctrl = AdaptiveController(worker, policy)
    ctrl.register(worker.build_adaptive_runtime_state(3, 4))
    ctrl.init_states(cuda_graph_bs=[1, 2, 4, 8])

    # Startup built each state in [0, 1, 2, 3] exactly once!
    assert sorted(worker.build_calls) == [0, 1, 2, 3]
    assert len(worker.build_calls) == 4
    builds_after_init = len(worker.build_calls)

    # Trigger multiple runtime transitions: 3 -> 0 (then periodic probe -> revert to 0)
    seen_low: list[int] = []
    for _ in range(15):
        s = worker.speculative_num_steps
        seen_low.append(s)
        ctrl.observe_step_latency(1, s, _true_offload_step_ms(1, s, offload_enabled=True, hit_rate=0.4))
        ctrl.on_verify_complete([0], batch_size=1, executed_steps=s)
    assert 0 in seen_low
    assert worker.speculative_num_steps == 0

    for _ in range(20):
        s = worker.speculative_num_steps
        ctrl.observe_step_latency(1, s, _true_offload_step_ms(1, s, offload_enabled=True, hit_rate=0.4))
        ctrl.on_verify_complete([s], batch_size=1, executed_steps=s)
    assert worker.speculative_num_steps >= 2

    # ZERO graph recaptures after init_states!
    assert len(worker.build_calls) == builds_after_init
    assert ctrl.switch_count >= 2


def test_ascend_gdn_adaptive_commit_view_and_conv_shift(monkeypatch):
    """Verify _commit_ascend_gdn_adaptive_verify re-views intermediate_ssm to
    packed stride `draft_token_num` and shifts non-negative conv rollback steps
    by `max_draft_tokens - draft_token_num`."""
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
    from sglang.srt.speculative import spec_utils

    # Create a mock AscendHybridLinearAttnBackend with max_W=4, L=2, pool=8, bs=2
    L, max_bs, max_w, hv, dv, dk = 2, 4, 4, 2, 4, 4
    inter_ssm = torch.zeros((L, max_bs, max_w, hv, dv, dk), dtype=torch.float32)
    temporal = torch.zeros((L, 8, hv, dv, dk), dtype=torch.float32)
    conv = (torch.zeros((L, 8, 6, 16), dtype=torch.bfloat16),)
    caches = SimpleNamespace(conv=conv, temporal=temporal, intermediate_ssm=inter_ssm)

    calls = {}

    class AscendHybridLinearAttnBackend:
        def __init__(self):
            self.linear_attn_backend = SimpleNamespace(
                state_pool=SimpleNamespace(
                    get_speculative_mamba2_params_all_layers=lambda: caches
                )
            )

        def _update_ple_state_after_mtp_verify(
            self, state_idx, last_steps, track_idx, track_steps, src_raw
        ):
            calls["ple_last_steps"] = last_steps.tolist()

    def fake_move(dst, src, dst_idx, src_idx, step_idx):
        calls.setdefault("move_shapes", []).append(tuple(src.shape))
        calls.setdefault("move_strides", []).append(tuple(src.stride()))

    def fake_rollback(conv_states, slot_idx, last_steps, dtn):
        calls.setdefault("rollback_steps", []).append(last_steps.tolist())
        calls.setdefault("rollback_dtn", []).append(dtn)

    def fake_copy(conv_states, dst_idx, src_idx, step_idx):
        calls["copy_called"] = True

    import sglang.srt.hardware_backend.npu.qwen4.gdn as qwen4_gdn

    monkeypatch.setattr(qwen4_gdn, "gdn_move_intermediate_cache", fake_move)
    monkeypatch.setattr(qwen4_gdn, "gdn_conv_state_rollback", fake_rollback)
    monkeypatch.setattr(qwen4_gdn, "gdn_copy_slots", fake_copy)

    backend = AscendHybridLinearAttnBackend()
    slots = ForwardStateSlots(
        working=torch.tensor([3, 5], dtype=torch.int64),
        track=torch.tensor([6, 7], dtype=torch.int64),
    )

    # Full width (actual_w == max_w == 4): returns False (falls through to stock)
    assert (
        spec_utils._commit_ascend_gdn_adaptive_verify(
            attn_backend=backend,
            last_correct_step_indices=torch.tensor([1, 3], dtype=torch.int64),
            mamba_track_indices=None,
            mamba_steps_to_track=None,
            draft_token_num=4,
            state_slots=slots,
        )
        is False
    )

    # Adaptive narrower width (actual_w=2 < max_w=4 -> delta=2, bs=2):
    handled = spec_utils._commit_ascend_gdn_adaptive_verify(
        attn_backend=backend,
        last_correct_step_indices=torch.tensor([0, 1], dtype=torch.int64),
        mamba_track_indices=torch.tensor([6, 7], dtype=torch.int64),
        mamba_steps_to_track=torch.tensor([-1, 0], dtype=torch.int64),
        draft_token_num=2,
        state_slots=slots,
    )
    assert handled is True
    # Packed intermediate SSM view has shape (L=2, bs=2, actual_w=2, hv=2, dv=4, dk=4)
    assert calls["move_shapes"][0] == (L, 2, 2, hv, dv, dk)
    assert calls["move_strides"][0][1] == 2 * hv * dv * dk
    # Conv rollback shifts non-negative indices by delta=4-2=2 and preserves -1!
    assert calls["rollback_steps"][0] == [2, 3]
    assert calls["rollback_steps"][1] == [-1, 2]
    assert calls["rollback_dtn"] == [4, 4]
    # PLE still receives unshifted last_correct_step_indices [0, 1]
    assert calls["ple_last_steps"] == [0, 1]


# ---------------------------------------------------------------------------
# 10. Zero Exploration Tax, Agent Phase Transitions & Outlier Immunity
# ---------------------------------------------------------------------------


def _run_bs1_token_stream(
    phases: list[tuple[float, int]],
    curve: dict[int, float],
    *,
    fixed_s: int | None = None,
    policy: HeteroMoEAdaptivePolicy | None = None,
    seed: int = 42,
    spike_steps: dict[int, float] | None = None,
    prefill_between_phases: bool = False,
) -> tuple[float, dict[int, int]]:
    """Simulate a BS=1 multi-phase token stream under fixed or adaptive steps."""
    rng = random.Random(seed)
    tot_tokens = 0
    tot_ms = 0.0
    step_counts: dict[int, int] = {}
    step_num = 0
    for phase_idx, (alpha, target_tokens) in enumerate(phases):
        if prefill_between_phases and phase_idx > 0 and policy is not None:
            policy.on_prefill()
        produced = 0
        while produced < target_tokens:
            s = fixed_s if fixed_s is not None else policy.get_steps_for_batch(1)
            step_counts[s] = step_counts.get(s, 0) + 1
            c = _sample_geom_accepts(rng, bs=1, s=s, alpha=alpha)[0]
            true_ms = curve[s]
            if policy is not None:
                obs_ms = (
                    spike_steps[step_num]
                    if spike_steps is not None and step_num in spike_steps
                    else true_ms * rng.uniform(0.96, 1.04)
                )
                policy.observe_step_latency(1, s, obs_ms)
                policy.on_verify_complete_with_steps([c], batch_size=1, executed_steps=s)
            produced += 1 + c
            tot_tokens += 1 + c
            tot_ms += true_ms
            step_num += 1
    return tot_tokens / (tot_ms / 1000.0), step_counts


def test_zero_exploration_tax_at_high_acceptance():
    """High-acceptance BS=1 stream (alpha=0.85) stays within <= 1.5% of oracle s=3."""
    q38_curve = {0: 36.9, 1: 48.0, 2: 56.5, 3: 63.6}
    seeds = [11, 22, 33, 44, 55, 66]
    fixed3_scores: list[float] = []
    adapt_scores: list[float] = []
    total_switches = 0

    for seed in seeds:
        tel = HeteroMoETelemetry()
        tel.report_cache_metrics(
            hit_rate=0.33, offload_enabled=True, num_experts=512, top_k=10
        )
        mcfg = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_experts=512, num_experts_per_tok=10, num_hidden_layers=48
            )
        )
        pol = HeteroMoEAdaptivePolicy(initial_steps=3, telemetry=tel, model_config=mcfg)
        f3, _ = _run_bs1_token_stream([(0.85, 512)], q38_curve, fixed_s=3, seed=seed)
        ad, counts = _run_bs1_token_stream([(0.85, 512)], q38_curve, policy=pol, seed=seed)
        fixed3_scores.append(f3)
        adapt_scores.append(ad)
        total_switches += pol.summary()["num_switches"]
        assert counts.get(0, 0) == 0, f"Unexpected s=0 excursion at alpha=0.85: {counts}"

    mean_f3 = sum(fixed3_scores) / len(fixed3_scores)
    mean_ad = sum(adapt_scores) / len(adapt_scores)
    rel_gap = (mean_f3 - mean_ad) / mean_f3
    assert rel_gap <= 0.015, (
        f"Exploration tax too high at alpha=0.85: adaptive={mean_ad:.2f} vs "
        f"fixed_s3={mean_f3:.2f} (gap={rel_gap * 100:.2f}%)"
    )
    assert total_switches <= len(seeds), f"Too many switches at alpha=0.85: {total_switches} across {len(seeds)} runs"


@pytest.mark.parametrize(
    "curve,num_experts,top_k,hit_rate,alpha,min_gain_pct",
    [
        # Qwen3.8 empirical cache=6144 curve at low acceptance (<think> reasoning)
        ({0: 36.9, 1: 48.0, 2: 56.5, 3: 63.6}, 512, 10, 0.33, 0.25, 25.0),
        # Heavy offload (low-cache / DSV4.1-like fan-out) at alpha=0.30
        ({0: 40.0, 1: 62.0, 2: 83.0, 3: 102.0}, 384, 6, 0.30, 0.30, 50.0),
    ],
)
def test_low_acceptance_offload_beats_fixed_max(
    curve, num_experts, top_k, hit_rate, alpha, min_gain_pct
):
    """Low-acceptance BS=1 stream (alpha=0.25-0.30) beats fixed s=3 by >= 25%."""
    seeds = [101, 202, 303, 404]
    f3_list: list[float] = []
    ad_list: list[float] = []
    for seed in seeds:
        tel = HeteroMoETelemetry()
        tel.report_cache_metrics(
            hit_rate=hit_rate, offload_enabled=True, num_experts=num_experts, top_k=top_k
        )
        mcfg = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_experts=num_experts, num_experts_per_tok=top_k, num_hidden_layers=48
            )
        )
        pol = HeteroMoEAdaptivePolicy(initial_steps=3, telemetry=tel, model_config=mcfg)
        f3, _ = _run_bs1_token_stream([(alpha, 512)], curve, fixed_s=3, seed=seed)
        ad, counts = _run_bs1_token_stream([(alpha, 512)], curve, policy=pol, seed=seed)
        f3_list.append(f3)
        ad_list.append(ad)
        assert counts.get(0, 0) > counts.get(3, 0)

    gain_pct = (sum(ad_list) / sum(f3_list) - 1.0) * 100.0
    assert gain_pct >= min_gain_pct, (
        f"Expected >= {min_gain_pct:.1f}% gain over fixed s=3 at alpha={alpha}, "
        f"got {gain_pct:.2f}%"
    )


@pytest.mark.parametrize(
    "curve,num_experts,top_k,hit_rate",
    [
        # Qwen3.8 empirical cache=6144 curve
        ({0: 36.9, 1: 48.0, 2: 56.5, 3: 63.6}, 512, 10, 0.33),
        # Heavy offload curve (384E/top6)
        ({0: 40.0, 1: 62.0, 2: 83.0, 3: 102.0}, 384, 6, 0.30),
    ],
)
def test_agent_phase_transitions_beat_both_fixed_baselines(
    curve, num_experts, top_k, hit_rate
):
    """Agent 4-phase (<think> 0.30 -> tool_calls 0.88 -> <think> 0.35 -> code 0.85)
    beats BOTH fixed s=0 AND fixed s=3."""
    phases = [(0.30, 256), (0.88, 256), (0.35, 256), (0.85, 256)]
    seeds = [11, 22, 33, 44, 55, 66]
    f0_list: list[float] = []
    f3_list: list[float] = []
    ad_list: list[float] = []

    for seed in seeds:
        tel = HeteroMoETelemetry()
        tel.report_cache_metrics(
            hit_rate=hit_rate, offload_enabled=True, num_experts=num_experts, top_k=top_k
        )
        mcfg = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_experts=num_experts, num_experts_per_tok=top_k, num_hidden_layers=48
            )
        )
        pol = HeteroMoEAdaptivePolicy(initial_steps=3, telemetry=tel, model_config=mcfg)
        f0, _ = _run_bs1_token_stream(phases, curve, fixed_s=0, seed=seed)
        f3, _ = _run_bs1_token_stream(phases, curve, fixed_s=3, seed=seed)
        ad, counts = _run_bs1_token_stream(phases, curve, policy=pol, seed=seed)
        f0_list.append(f0)
        f3_list.append(f3)
        ad_list.append(ad)
        # Must actively exploit both s=0 during <think> and s=3 during tool_calls/code.
        assert counts.get(0, 0) >= 80, f"Did not downshift to s=0 during <think>: {counts}"
        assert counts.get(3, 0) >= 50, f"Did not upshift to s=3 during tool_calls: {counts}"

    mean_f0 = sum(f0_list) / len(f0_list)
    mean_f3 = sum(f3_list) / len(f3_list)
    mean_ad = sum(ad_list) / len(ad_list)
    assert mean_ad > mean_f0 * 1.04, (
        f"Adaptive ({mean_ad:.2f}) did not clearly beat fixed s=0 ({mean_f0:.2f})"
    )
    assert mean_ad > mean_f3 * 1.08, (
        f"Adaptive ({mean_ad:.2f}) did not clearly beat fixed s=3 ({mean_f3:.2f})"
    )


def test_outlier_spike_and_drain_glitch_immunity():
    """First-decode 64K prefill TTFT spike, mid-stream 3.8s spikes, async 2-11ms
    drain glitches, and cold-start stale-bucket drift must never poison EMA."""
    q38_curve = {0: 36.9, 1: 48.0, 2: 56.5, 3: 63.6}
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(
        hit_rate=0.33, offload_enabled=True, num_experts=512, top_k=10
    )
    mcfg = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            num_experts=512, num_experts_per_tok=10, num_hidden_layers=48
        )
    )
    pol = HeteroMoEAdaptivePolicy(initial_steps=3, telemetry=tel, model_config=mcfg)

    # Step 0 receives a 62,000 ms 64K prefill TTFT leak -> must be rejected!
    assert pol.observe_step_latency(1, 3, 62000.0) is False
    assert pol.latency_model._global_obs_count == 0

    # Establish steady state around 63.6 ms
    for _ in range(6):
        assert pol.observe_step_latency(1, 3, 63.6) is True
    scale_before = pol.latency_model._global_scale
    ema_before = pol.latency_model.get_observed_bucket(1, 3)[0]

    # Inject mid-stream 3850 ms prefill overlap leak and 10.5 ms async drain glitch
    assert pol.observe_step_latency(1, 3, 3850.0) is False
    assert pol.observe_step_latency(1, 3, 10.5) is False
    assert pol.observe_step_latency(1, 3, 2.5) is False
    assert pol.latency_model._global_scale == pytest.approx(scale_before)
    assert pol.latency_model.get_observed_bucket(1, 3)[0] == pytest.approx(ema_before)

    # Full stream with injected spikes stays within 1.5% of oracle s=3 with zero s=0 drop
    spikes = {0: 62000.0, 4: 3850.0, 9: 11.0, 20: 3900.0, 35: 9.5}
    pol2 = HeteroMoEAdaptivePolicy(initial_steps=3, telemetry=tel, model_config=mcfg)
    f3, _ = _run_bs1_token_stream([(0.85, 512)], q38_curve, fixed_s=3, seed=77)
    ad, counts = _run_bs1_token_stream(
        [(0.85, 512)], q38_curve, policy=pol2, seed=77, spike_steps=spikes
    )
    assert counts.get(0, 0) == 0
    assert (f3 - ad) / f3 <= 0.015

    # Verify DSpark cost model avoids double-observing latency_model and rejects spikes
    dspark_cm = HeteroMoEDSparkCostModel(gamma=5, telemetry=tel)
    for _ in range(5):
        dspark_cm.observe_step(
            batch_size=1,
            total_verify_tokens=6,
            step_ms=70.0,
            num_correct_drafts_per_req=[4],
        )
    assert dspark_cm.latency_model._global_obs_count == 5
    dspark_cm.observe_step(
        batch_size=1,
        total_verify_tokens=6,
        step_ms=4200.0,
        num_correct_drafts_per_req=[4],
    )
    # Spike rejected: obs count unchanged and token bucket not poisoned
    assert dspark_cm.latency_model._global_obs_count == 5
    assert dspark_cm._token_buckets[(1, 6)][0] == pytest.approx(70.0, rel=0.05)


def test_prefill_boundary_soft_reset_and_cold_bucket_drift_recovery():
    """on_prefill() clears cross-request stale low-alpha bias while preserving
    latency calibration, and cold-start stale buckets rescale under speed drift."""
    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(
        hit_rate=0.30, offload_enabled=True, num_experts=256, top_k=8
    )
    pol = HeteroMoEAdaptivePolicy(
        initial_steps=3,
        cfg_dict={
            "policy": "hetero_moe",
            "num_experts": 256,
            "top_k": 8,
            "warmup_batches": 2,
            "update_interval": 2,
            "1": {"candidate_steps": [0, 1, 2, 3]},
        },
        telemetry=tel,
    )

    # Request 1: cold-start slow s=3 (95ms) + terrible acceptance -> drops to s=0
    for _ in range(8):
        s = pol.get_steps_for_batch(1)
        pol.observe_step_latency(1, s, 95.0 if s == 3 else 45.0)
        pol.on_verify_complete_with_steps([0], batch_size=1, executed_steps=s)
    assert pol.get_steps_for_batch(1) == 0

    # Chunked prefill boundary (3 chunks -> idempotent): resets to initial_steps=3
    # without wiping latency calibration.
    scale_before_prefill = pol.latency_model._global_scale
    pol.on_prefill()
    pol.on_prefill()
    pol.on_prefill()
    assert pol.get_steps_for_batch(1) == 3
    assert pol.latency_model._global_scale == pytest.approx(scale_before_prefill)
    assert pol._slots[1].estimator.alpha_geom > 0.25

    # Now hardware warms up 2x faster (s=2 runs at 35ms while old s=3 bucket had 95ms).
    # Verify stale s=3 bucket rescales down instead of staying poisoned near 95ms!
    for _ in range(25):
        pol.observe_step_latency(1, 2, 35.0)
    pred_s3 = pol.latency_model.predict_step_ms(1, 3, tel.snapshot())
    assert pred_s3 < 55.0, f"Stale cold-start s=3 bucket stayed poisoned at {pred_s3:.1f}ms"
