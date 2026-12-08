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


# ---------------------------------------------------------------------------
# 11. Route 1: Multi-Width Static Folded Verify Graph Switching for DSpark
# ---------------------------------------------------------------------------


def test_dspark_hetero_env_tristate_semantics(monkeypatch):
    """SGLANG_DSPARK_HETERO_ADAPTIVE tri-state: explicit 0 disables even under
    offload_enabled=True; explicit 1 enables even on pure NPU; unset falls back
    to telemetry.offload_enabled."""
    tel = HeteroMoETelemetry()
    cm = HeteroMoEDSparkCostModel(gamma=5, telemetry=tel)

    # Unset + offload=False -> inactive (pure-NPU invariance)
    assert cm.is_active() is False

    # Unset + offload=True -> active
    tel.report_cache_metrics(hit_rate=0.35, offload_enabled=True, num_experts=384, top_k=6)
    assert cm.is_active() is True

    # Explicit disable values override offload_enabled=True
    for val in ("0", "false", "FALSE", "no", "off"):
        monkeypatch.setenv("SGLANG_DSPARK_HETERO_ADAPTIVE", val)
        assert cm.is_active() is False, f"Expected inactive for {val!r}"

    # Explicit enable values override offload_enabled=False
    tel.report_cache_metrics(hit_rate=1.0, offload_enabled=False, num_experts=384, top_k=6)
    for val in ("1", "true", "YES", "on"):
        monkeypatch.setenv("SGLANG_DSPARK_HETERO_ADAPTIVE", val)
        assert cm.is_active() is True, f"Expected active for {val!r}"

    # Empty string behaves as unset -> falls back to telemetry
    monkeypatch.setenv("SGLANG_DSPARK_HETERO_ADAPTIVE", "")
    assert cm.is_active() is False
    tel.report_cache_metrics(hit_rate=0.35, offload_enabled=True, num_experts=384, top_k=6)
    assert cm.is_active() is True


def test_dspark_planner_prefill_reset_and_static_adaptive_steps(monkeypatch):
    """DSparkVerifyPlanner.note_non_decode_step() soft-resets acceptance bias
    while preserving latency calibration; static_adaptive_candidate_steps() and
    select_static_verify_steps() adapt across {0, 1, 3, 5} when active and stay
    pinned at gamma when inactive."""
    from sglang.srt.speculative.dspark_components.dspark_planner import (
        DSparkVerifyPlanner,
    )

    tel = HeteroMoETelemetry()
    cm = HeteroMoEDSparkCostModel(gamma=5, telemetry=tel)

    planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
    planner.gamma = 5
    planner.verify_num_draft_tokens = 6
    planner._budget_planner = None
    planner._hetero_cost_model = cm

    # Inactive (pure NPU or SGLANG_DSPARK_HETERO_ADAPTIVE=0): always [5] / 5
    assert planner.static_adaptive_candidate_steps() == [5]
    assert planner.select_static_verify_steps(batch_size=1) == 5

    # Active under offload: default candidates [0, 1, 3, 5]
    tel.report_cache_metrics(hit_rate=0.25, offload_enabled=True, num_experts=384, top_k=6)
    assert planner.static_adaptive_candidate_steps() == [0, 1, 3, 5]

    # Explicit disable returns [5] / 5 even with offload_enabled=True
    monkeypatch.setenv("SGLANG_DSPARK_HETERO_ADAPTIVE", "0")
    assert planner.static_adaptive_candidate_steps() == [5]
    assert planner.select_static_verify_steps(batch_size=1) == 5
    monkeypatch.delenv("SGLANG_DSPARK_HETERO_ADAPTIVE")

    # Low acceptance under heavy offload drives static verify steps down
    curve = {0: 38.0, 1: 58.0, 3: 85.0, 5: 112.0}
    for _ in range(18):
        s = planner.select_static_verify_steps(batch_size=1)
        planner.observe_verify_complete(
            [0], batch_size=1, total_verify_tokens=s + 1, step_ms=curve[s]
        )
    low_s = planner.select_static_verify_steps(batch_size=1)
    assert low_s == 0, f"Expected downshift to s=0 under 0-accept offload, got {low_s}"
    scale_before = cm.latency_model._global_scale
    assert cm.latency_model._global_obs_count > 0

    # Prefill boundary resets step & acceptance bias while preserving latency calibration
    planner.note_non_decode_step()
    assert planner.select_static_verify_steps(batch_size=1) == 5
    assert cm.latency_model._global_scale == pytest.approx(scale_before)
    assert cm.policy._slots[1].estimator.alpha_geom > 0.25

    # High acceptance keeps static verify steps at max (s=5)
    for _ in range(18):
        s = planner.select_static_verify_steps(batch_size=1)
        planner.observe_verify_complete(
            [s], batch_size=1, total_verify_tokens=s + 1, step_ms=curve[s]
        )
    assert planner.select_static_verify_steps(batch_size=1) == 5


def test_dspark_width1_and_multiwidth_accept_epilogue_and_dflash():
    """Verify build_block_accept, DsparkVerifyEpilogue._accept (shared draft_tokens_buf
    + width=1 fast path), and compute_dflash_correct_drafts_and_bonus across
    widths {1, 2, 4, 6}."""
    from sglang.kernels.ops.speculative.dflash import (
        compute_dflash_correct_drafts_and_bonus,
    )
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
        build_block_accept,
    )
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    class _NoopTpSync:
        def __init__(self):
            self.synced_sites: list[SpecTpSyncSite] = []

        def enabled(self, site: SpecTpSyncSite) -> bool:
            return False

        def sync(self, site: SpecTpSyncSite, values: torch.Tensor) -> torch.Tensor:
            self.synced_sites.append(site)
            return values

    # 1. compute_dflash_correct_drafts_and_bonus for block_size in {1, 2, 4, 6}
    for block_size in (1, 2, 4, 6):
        bs = 2
        candidates = torch.arange(bs * block_size, dtype=torch.int64).view(bs, block_size)
        # Row 0 matches all drafts (when block_size > 1), row 1 mismatches at pos 0
        target_predict = torch.full((bs, block_size), 99, dtype=torch.int64)
        if block_size > 1:
            target_predict[0, :-1] = candidates[0, 1:]
            target_predict[0, -1] = 777
            target_predict[1, 0] = 888
        else:
            target_predict[0, 0] = 777
            target_predict[1, 0] = 888
        correct_len, bonus = compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )
        assert correct_len.dtype == torch.int32
        assert bonus.dtype == torch.int64
        assert correct_len.tolist() == [block_size - 1, 0]
        assert bonus.tolist() == [777, 888]

    # 2. build_block_accept for verify_num_draft_tokens=1, gamma=0
    tp_sync = _NoopTpSync()
    prefix_lens = torch.tensor([10, 25], dtype=torch.int64)
    bonus_in = torch.tensor([42, 7], dtype=torch.int64)
    acc1 = build_block_accept(
        correct_len=torch.zeros(2, dtype=torch.int64),
        bonus=bonus_in,
        cap_trim_lens=torch.zeros(2, dtype=torch.int32),
        prefix_lens=prefix_lens,
        draft_tokens=None,
        gamma=0,
        verify_num_draft_tokens=1,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_GREEDY,
    )
    assert acc1.num_correct_drafts.tolist() == [0, 0]
    assert acc1.cap_trim_lens.tolist() == [0, 0]
    assert acc1.accept_lens.tolist() == [1, 1]
    assert acc1.new_seq_lens.tolist() == [11, 26]
    assert acc1.bonus_tokens.tolist() == [42, 7]
    assert acc1.tokens.shape == (2, 1)
    assert acc1.tokens.squeeze(-1).tolist() == [42, 7]
    assert len(tp_sync.synced_sites) == 3

    # 3. DsparkVerifyEpilogue across widths {6, 4, 2, 1} sharing draft_tokens_buf
    ep6 = DsparkVerifyEpilogue(
        max_bs=4,
        verify_num_draft_tokens=6,
        device="cpu",
        tp_sync=_NoopTpSync(),
    )
    epilogues = {6: ep6}
    for w in (4, 2, 1):
        ep = DsparkVerifyEpilogue(
            max_bs=4,
            verify_num_draft_tokens=w,
            device="cpu",
            tp_sync=_NoopTpSync(),
            draft_tokens_buf=ep6.draft_tokens_buf,
        )
        assert ep.draft_tokens_buf is ep6.draft_tokens_buf
        epilogues[w] = ep

    assert epilogues[1]._serves_accept_tail(1) is False

    vocab = 32
    for w, ep in epilogues.items():
        bs = 2
        candidates = torch.tensor(
            [[10 + j for j in range(w)], [20 + j for j in range(w)]],
            dtype=torch.int64,
        )
        logits = torch.full((bs * w, vocab), -10.0, dtype=torch.float32)
        # Row 0 matches all drafts (if w > 1) and predicts bonus=5 at final position
        for j in range(w - 1):
            logits[j, candidates[0, j + 1]] = 10.0
        logits[w - 1, 5] = 10.0
        # Row 1 predicts bonus=9 at position 0 (0 drafts accepted)
        logits[w, 9] = 10.0

        seq_lens = torch.tensor([100, 200], dtype=torch.int64)
        accept_lens = ep._accept(
            candidates=candidates,
            logits=logits,
            draft_tokens=None if w == 1 else candidates[:, 1:].contiguous(),
            seq_lens=seq_lens,
        )
        assert accept_lens.tolist() == [w, 1]
        read = ep.read_accept(bs)
        assert read.num_correct_drafts.tolist() == [w - 1, 0]
        assert read.bonus_tokens.tolist() == [5, 9]
        assert read.new_seq_lens.tolist() == [100 + w, 201]
        assert read.tokens.shape == (bs, w)
        assert read.tokens[0, w - 1].item() == 5
        assert read.tokens[1, 0].item() == 9


def test_dspark_executor_accept_width1_and_sliced_multiwidth(monkeypatch):
    """TargetVerifyExecutor.accept_and_finalize supports eager width=1 (greedy
    and non-greedy sampling) as well as narrower multi-width slicing (w=4 from
    gamma=5 draft block)."""
    from sglang.srt.layers import sampling_renorm
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )

    monkeypatch.setattr(sampling_renorm, "renorm_deterministic", lambda: False)

    class _NoopTpSync:
        def enabled(self, site) -> bool:
            return False

        def sync(self, site, values: torch.Tensor) -> torch.Tensor:
            return values

    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor._target_is_dsv41 = False
    executor.gamma = 5
    executor.verify_num_draft_tokens = 6
    executor.verify_epilogue = None
    executor._tp_sync = _NoopTpSync()
    executor._block_verification = False
    executor._rejection_noise = None
    executor._simulated_num_correct_drafts = None
    executor._simulated_bonus_seed = None

    bs, vocab = 2, 16
    prefix_lens = torch.tensor([50, 60], dtype=torch.int64)
    draft_input = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)

    # 1. Width=1 greedy
    logits_w1 = torch.full((bs, vocab), -20.0, dtype=torch.float32)
    logits_w1[0, 3] = 20.0
    logits_w1[1, 11] = 20.0
    greedy_info = SimpleNamespace(
        facts=SamplingFacts.from_top_ks(1, 1, need_top_p=False, need_min_p=False),
        temperatures=torch.ones((bs, 1), dtype=torch.float32),
        top_ks=torch.ones(bs, dtype=torch.int32),
    )
    acc_w1_greedy = executor.accept_and_finalize(
        folded_accept=False,
        bs=bs,
        verify_ids_2d=torch.tensor([[1], [2]], dtype=torch.int64),
        target_logits=logits_w1,
        draft_block=None,
        sampling_info=greedy_info,
        draft_input=draft_input,
        layout=None,
        prefix_lens=prefix_lens,
        draft_tokens=None,
        verify_num_draft_tokens=1,
    )
    assert acc_w1_greedy.accept_lens.tolist() == [1, 1]
    assert acc_w1_greedy.bonus_tokens.tolist() == [3, 11]
    assert acc_w1_greedy.tokens.shape == (bs, 1)

    # 2. Width=1 non-greedy (sharp peak -> deterministic multinomial outcome)
    sample_info = SimpleNamespace(
        facts=SamplingFacts.from_top_ks(vocab, vocab, need_top_p=False, need_min_p=False),
        temperatures=torch.ones((bs, 1), dtype=torch.float32),
        top_ks=torch.full((bs,), vocab, dtype=torch.int32),
    )
    acc_w1_sample = executor.accept_and_finalize(
        folded_accept=False,
        bs=bs,
        verify_ids_2d=torch.tensor([[1], [2]], dtype=torch.int64),
        target_logits=logits_w1,
        draft_block=None,
        sampling_info=sample_info,
        draft_input=draft_input,
        layout=None,
        prefix_lens=prefix_lens,
        draft_tokens=None,
        verify_num_draft_tokens=1,
    )
    assert acc_w1_sample.accept_lens.tolist() == [1, 1]
    assert acc_w1_sample.bonus_tokens.tolist() == [3, 11]

    # 3. Width=4 sliced from full gamma=5 draft_block (greedy)
    full_draft_tokens = torch.tensor(
        [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.int64
    )
    full_draft_block = DraftBlockResult(
        draft_tokens=full_draft_tokens,
        corrected_logits=torch.zeros((bs, 5, vocab), dtype=torch.float32),
        greedy_mask=torch.ones(bs, dtype=torch.bool),
        temperatures=torch.ones(bs, dtype=torch.float32),
        greedy_draft=True,
    )
    verify_ids_w4 = torch.tensor([[0, 1, 2, 3], [0, 6, 7, 8]], dtype=torch.int64)
    logits_w4 = torch.full((bs * 4, vocab), -20.0, dtype=torch.float32)
    # Row 0 matches 2 drafts (1, 2) then predicts bonus=14 at pos 2
    logits_w4[0, 1] = 20.0
    logits_w4[1, 2] = 20.0
    logits_w4[2, 14] = 20.0
    logits_w4[3, 0] = 20.0
    # Row 1 matches all 3 drafts (6, 7, 8) then predicts bonus=15 at pos 3
    logits_w4[4, 6] = 20.0
    logits_w4[5, 7] = 20.0
    logits_w4[6, 8] = 20.0
    logits_w4[7, 15] = 20.0

    acc_w4 = executor.accept_and_finalize(
        folded_accept=False,
        bs=bs,
        verify_ids_2d=verify_ids_w4,
        target_logits=logits_w4,
        draft_block=full_draft_block,
        sampling_info=greedy_info,
        draft_input=draft_input,
        layout=None,
        prefix_lens=prefix_lens,
        draft_tokens=full_draft_tokens,
        verify_num_draft_tokens=4,
    )
    assert acc_w4.num_correct_drafts.tolist() == [2, 3]
    assert acc_w4.accept_lens.tolist() == [3, 4]
    assert acc_w4.bonus_tokens.tolist() == [14, 15]
    assert acc_w4.tokens.shape == (bs, 4)


def test_dspark_worker_on_verify_complete_cpu_epoch_and_switch_guard(monkeypatch):
    """Step switches, BS changes, and prefill/idle epoch boundaries must NOT
    pollute _token_buckets or latency_model; only consecutive steady-state
    completions with matching (epoch, bs, exec_steps) record step_ms."""
    from collections import deque
    from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dw_mod
    from sglang.srt.speculative.dspark_components.dspark_planner import (
        DSparkVerifyPlanner,
    )

    tel = HeteroMoETelemetry()
    tel.report_cache_metrics(hit_rate=0.35, offload_enabled=True, num_experts=384, top_k=6)
    cm = HeteroMoEDSparkCostModel(gamma=5, telemetry=tel)
    planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
    planner.gamma = 5
    planner.verify_num_draft_tokens = 6
    planner._budget_planner = None
    planner._hetero_cost_model = cm

    worker = dw_mod.DSparkWorkerV2.__new__(dw_mod.DSparkWorkerV2)
    worker._hosts_draft = True
    worker.gamma = 5
    worker.verify_num_draft_tokens = 6
    worker._verify_planner = planner
    worker._pending_decode_verify = deque()
    worker._decode_step_epoch = 0
    worker._last_decode_complete_ts = None
    worker._last_decode_complete_steps = None
    worker._last_decode_complete_bs = None
    worker._last_decode_complete_epoch = -1

    fake_clock = [100.0]
    monkeypatch.setattr(dw_mod.time, "perf_counter", lambda: fake_clock[0])

    # Step 1 (first decode, s=5): establishes baseline ts, no delta recorded
    worker._pending_decode_verify.append((1, 6, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([3], batch_size=1)
    assert cm.latency_model._global_obs_count == 0
    assert (1, 6) not in cm._token_buckets

    # Step 2 (consecutive s=5, +0.080s = 80ms): MUST record into (1, 5) / (1, 6)
    fake_clock[0] += 0.080
    worker._pending_decode_verify.append((1, 6, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([3], batch_size=1)
    assert cm.latency_model._global_obs_count == 1
    assert cm._token_buckets[(1, 6)][0] == pytest.approx(80.0, rel=1e-3)

    # Step 3 (step switch s=5 -> s=0, +0.150s): MUST NOT pollute (1, 0) or (1, 1)!
    fake_clock[0] += 0.150
    worker._pending_decode_verify.append((1, 1, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([0], batch_size=1)
    assert cm.latency_model._global_obs_count == 1
    assert (1, 1) not in cm._token_buckets

    # Step 4 (consecutive s=0, +0.032s = 32ms): MUST record cleanly into (1, 0) / (1, 1)
    fake_clock[0] += 0.032
    worker._pending_decode_verify.append((1, 1, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([0], batch_size=1)
    assert cm.latency_model._global_obs_count == 2
    assert cm._token_buckets[(1, 1)][0] == pytest.approx(32.0, rel=1e-3)

    # Prefill intervenes (+1.200s TTFT): epoch increments & timing resets
    worker._reset_decode_timing_epoch()
    fake_clock[0] += 1.200
    worker._pending_decode_verify.append((1, 1, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([0], batch_size=1)
    assert cm.latency_model._global_obs_count == 2
    assert cm._token_buckets[(1, 1)][0] == pytest.approx(32.0, rel=1e-3)

    # BS change (bs=1 -> bs=2 at same s=0): MUST NOT pollute (2, 2)
    fake_clock[0] += 0.095
    worker._pending_decode_verify.append((2, 2, worker._decode_step_epoch))
    worker.on_verify_complete_cpu([0, 0], batch_size=2)
    assert cm.latency_model._global_obs_count == 2
    assert (2, 2) not in cm._token_buckets


def test_dspark_worker_capture_verify_epilogue_hook_dispatch():
    """Single dispatcher hook routes exclusively by runner.captured_req_width
    so capturing w in {6, 4, 2, 1} fires only that width's epilogue."""
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

    calls: list[int] = []

    def _make_fake_ep(w: int):
        return SimpleNamespace(
            stride=w,
            capture_hook=lambda runner, out, fb, nt, _w=w: calls.append(_w),
        )

    worker = DSparkWorkerV2.__new__(DSparkWorkerV2)
    worker.verify_num_draft_tokens = 6
    worker._verify_epilogues = {w: _make_fake_ep(w) for w in (1, 2, 4, 6)}
    worker._verify_epilogue = worker._verify_epilogues[6]

    verify_fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    decode_fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

    for w in (6, 4, 2, 1):
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=False,
            captured_req_width=w,
        )
        worker._capture_verify_epilogue_hook(runner, "out", verify_fb, w)
    assert calls == [6, 4, 2, 1]

    # Draft worker, non-target-verify mode, and unknown width must be no-ops
    calls.clear()
    worker._capture_verify_epilogue_hook(
        SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=True),
            ragged_verify_mode=False,
            captured_req_width=6,
        ),
        "out",
        verify_fb,
        6,
    )
    worker._capture_verify_epilogue_hook(
        SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=False,
            captured_req_width=6,
        ),
        "out",
        decode_fb,
        6,
    )
    worker._capture_verify_epilogue_hook(
        SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=False,
            captured_req_width=3,
        ),
        "out",
        verify_fb,
        3,
    )
    assert calls == []


def test_dspark_verify_multiwidth_backend_pool_and_commit_hidden(monkeypatch):
    """Verify NPU graph pool sharing, DSV4.1 verify backend width relaxation,
    and TargetVerifyExecutor.commit_hidden column slicing when window_w > verify_w."""
    from sglang.srt.hardware_backend.npu.dsv41.dspark import verify as dsv41_verify
    from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
        NPUCudaGraphBackend,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        TargetVerifyExecutor,
    )

    if not hasattr(torch, "npu"):
        monkeypatch.setattr(
            torch,
            "npu",
            SimpleNamespace(is_current_stream_capturing=lambda: False),
            raising=False,
        )

    fake_runner = SimpleNamespace(
        _shared_graph_pool="SHARED_POOL_HANDLE",
        device_module=SimpleNamespace(current_device=lambda: 0, set_device=lambda x: None),
        model_runner=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="deepseek_v41")
            )
        ),
    )
    with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
        backend = NPUCudaGraphBackend(fake_runner)
        try:
            assert backend._pool == "SHARED_POOL_HANDLE"
        finally:
            backend.cleanup()

    class _FakeVerifyBackend:
        device = torch.device("cpu")
        invalid_requests: set[int] = set()
        ced_enabled = False

        def _bucket(self, batch, rows, mode, with_queries=True):
            return SimpleNamespace(
                batch=batch,
                rows=rows,
                full_slots=torch.zeros(rows, dtype=torch.int64),
                starts=torch.zeros(batch, dtype=torch.int64),
                verify_window=None,
            )

    fb_backend = _FakeVerifyBackend()
    monkeypatch.setattr(dsv41_verify.group_cp2_dp2, "decode_step", lambda _fb: False)
    for w in (6, 4, 2, 1):
        fb = SimpleNamespace(
            batch_size=2,
            input_ids=torch.zeros(2 * w, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=w, ragged_verify_layout=None),
            out_cache_loc=torch.arange(2 * w, dtype=torch.int64),
            req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
            positions=torch.arange(2 * w, dtype=torch.int64),
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
            global_num_tokens=None,
        )
        dsv41_verify._metadata(fb_backend, fb)
        assert fb_backend.forward_metadata.verify_width == w
        assert fb_backend.forward_metadata.starts.tolist() == [0, w]

    # Last _metadata call set _dsv41_verify_meta with verify_width=1:
    # count=2 must raise ValueError referencing 0..1; count=1 must commit cleanly.
    try:
        dsv41_verify._commit(fb_backend, torch.tensor([2, 1], dtype=torch.int32))
        raise AssertionError("count=2 with verify_width=1 should have raised ValueError")
    except ValueError as exc:
        assert "0..1" in str(exc)
    statuses = dsv41_verify._commit(fb_backend, torch.tensor([1, 1], dtype=torch.int32))
    assert statuses == {}

    try:
        bad_fb = SimpleNamespace(
            batch_size=2,
            input_ids=torch.zeros(2, dtype=torch.int64),
            spec_info=SimpleNamespace(draft_token_num=0, ragged_verify_layout=None),
            global_num_tokens=None,
        )
        dsv41_verify._metadata(fb_backend, bad_fb)
        raise AssertionError("width=0 should have raised ValueError")
    except ValueError as exc:
        assert ">= 1" in str(exc)

    recorded_inject: dict[str, object] = {}

    class _StubInjector:
        swa_ring_size = None

        def ids_for(self, iteration_ids, cols=None):
            if cols is None:
                return iteration_ids.reshape(-1)
            return iteration_ids[:, cols].reshape(-1)

        def inject_target_hidden(
            self,
            *,
            target_hidden,
            cache_loc,
            cache_loc_2d,
            positions,
            commit_lens,
            state_slot,
            iteration_ids,
            iteration_cols=None,
        ):
            recorded_inject["target_hidden_shape"] = tuple(target_hidden.shape)
            recorded_inject["cache_loc_2d_shape"] = tuple(cache_loc_2d.shape)
            recorded_inject["iteration_cols"] = iteration_cols

    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.kv_injector = _StubInjector()
    executor.gamma = 5
    executor.verify_num_draft_tokens = 6
    batch_stub = SimpleNamespace(
        batch_size=2, req_pool_indices=torch.tensor([0, 1], dtype=torch.int64)
    )
    window_stub = SimpleNamespace(
        verify_cache_loc_2d=torch.arange(4, dtype=torch.int64).view(2, 2),
        positions_2d=torch.arange(4, dtype=torch.int64).view(2, 2),
        iteration_ids=torch.arange(12, dtype=torch.int64).view(2, 6),
    )
    executor.commit_hidden(
        batch=batch_stub,
        layout=None,
        verify_window=window_stub,
        hidden_strided=None,
        logits_output=SimpleNamespace(hidden_states=torch.randn(4, 16)),
        commit_lens=torch.tensor([2, 1], dtype=torch.int32),
        bs=2,
        run_compact=False,
        verify_num_draft_tokens=2,
    )
    assert recorded_inject["target_hidden_shape"] == (4, 16)
    assert recorded_inject["cache_loc_2d_shape"] == (2, 2)
    assert recorded_inject["iteration_cols"] == slice(0, 2)
