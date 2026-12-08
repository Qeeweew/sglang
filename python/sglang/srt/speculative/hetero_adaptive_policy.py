"""Heterogeneous MoE Cost-Aware Adaptive Speculative Step Policy.

Designed for CPU+NPU heterogeneous MoE speculative decoding (e.g., Ascend 910B3
+ Kunpeng 920 running Qwen4 MTP or DeepSeek V4.1 DSpark), where verifying
``M = B * (s + 1)`` tokens causes per-layer unique active experts to fan out
sharply, amplifying CPU-offloaded MoE memory bandwidth and compute latency.

Core mathematical model (O(|S|) per verify step):
  1. **Right-Censored Position-Wise Acceptance Estimation**:
     Maintains per-position conditional acceptance EMAs ``alpha_hat[k]``
     (with sample-mean warmup) blended by freshness with the exact
     right-censored geometric MLE ``alpha_geom = sum(c_i) / sum(min(c_i + 1, s))``
     so that running at ``s < s_max`` remains unbiased for higher candidate steps:
         E_tok(s) = 1 + sum_{k=1}^{s} prod_{j=1}^{k} alpha_hat[j].
  2. **Heterogeneous MoE Active-Expert Fan-Out & Online Latency Model**:
         E_act(M) = E * (1 - (1 - k / E) ** (1 + (M - 1) * gamma_skew)),
         T_prior(B, s, h) = T_draft(B, s) + T_base(B, s)
                            + 1[offload] * c_cpu * (1 - h) * E_act(B*(s+1))**beta
     continuously refined online via per-(B, s) measured wall-clock step EMAs
     with two-sided outlier filtering & Winsorization, staleness decay so
     unvisited buckets never stay poisoned, hit-rate delta compensation,
     global hardware speed calibration, and monotonic step-latency projection.
  3. **Zero-Exploration-Tax Selection with Smart Probing**:
         s* = argmax_{s in S(B)} (B * E_tok(s)) / T_step(B, s, h)
     - At ``s = s_max`` with high acceptance (``alpha_geom >= 0.65``), never
       probes downward and applies anti-flapping hysteresis so high-acceptance
       streams incur zero exploration tax while low-acceptance drops (e.g.
       Agent ``<think>`` phases) downshift immediately.
     - At ``s = 0`` (blind state without draft feedback), uses order-independent
       probe-from-zero shrinkage to detect recovery (``<think>`` -> ``tool_calls``)
       and jump cleanly back to optimal depth.
     - At ``0 < s < s_max`` (live right-censored feedback already observed),
       only probes upward when the higher step is plausibly competitive or its
       latency estimate is stale, without corrupting acceptance EMA.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from sglang.srt.speculative.hetero_moe_telemetry import (
    HeteroMoESnapshot,
    HeteroMoETelemetry,
    get_hetero_moe_telemetry,
)
from sglang.srt.utils import log_info_on_rank0

logger = logging.getLogger(__name__)

__all__ = [
    "AdaptiveStepRecord",
    "DEFAULT_HETERO_ADAPTIVE_CONFIG",
    "HeteroMoEAdaptivePolicy",
    "HeteroMoELatencyModel",
    "HeteroStepSlot",
    "RightCensoredAcceptanceEstimator",
    "estimate_active_experts",
    "extract_moe_params_from_model_config",
]

DEFAULT_HETERO_ADAPTIVE_CONFIG: Dict[str, Any] = {
    "policy": "hetero_moe",
    "1": {
        "candidate_steps": [0, 1, 2, 3],
    },
    "8": {
        "candidate_steps": [0, 1, 2, 3],
    },
    "32": {
        "candidate_steps": [0, 1],
    },
    "64": {
        "candidate_steps": [0],
    },
}


def estimate_active_experts(
    num_tokens: float,
    num_experts: int,
    top_k: int,
    gamma_skew: float = 0.56,
) -> float:
    """Analytical prior for expected unique active experts per MoE layer.

    For ``M`` tokens routed to top-``k`` out of ``E`` experts with Zipfian
    inter-token locality parameter ``gamma_skew in [0, 1]``:
      - ``M <= 0`` -> ``0.0``
      - ``M == 1`` -> ``min(k, E)`` (exact single-token boundary condition)
      - ``M > 1``  -> ``E * (1 - (1 - k / E) ** (1 + (M - 1) * gamma_skew))``

    At ``gamma_skew = 1.0`` this reduces to the exact uniform coupon-collector
    expectation ``E * (1 - (1 - k / E) ** M)``. At ``gamma_skew = 0.56`` with
    ``E = 384, k = 6, M = 6`` it predicts ``22.31`` unique active experts
    (``3.72x`` vs ``M = 1``), matching empirical ``3.66-3.79x`` measurements.
    """
    m = float(num_tokens)
    e = int(num_experts)
    k = int(top_k)
    if m <= 0.0 or e <= 0 or k <= 0:
        return 0.0
    if k >= e:
        return float(e)
    g = max(0.0, min(1.0, float(gamma_skew)))
    m_eff = m if m <= 1.0 else (1.0 + (m - 1.0) * g)
    return float(e) * (1.0 - (1.0 - float(k) / float(e)) ** m_eff)


def extract_moe_params_from_model_config(
    model_config: Any,
    *,
    default_num_experts: int = 256,
    default_top_k: int = 8,
) -> Tuple[int, int]:
    """Best-effort extraction of ``(num_experts, top_k)`` from an SGLang ModelConfig."""
    if model_config is None:
        return default_num_experts, default_top_k

    cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if cfg is None:
        return default_num_experts, default_top_k

    num_experts = None
    for attr in (
        "num_experts",
        "n_routed_experts",
        "num_local_experts",
        "moe_num_experts",
    ):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            num_experts = val
            break

    top_k = None
    for attr in (
        "num_experts_per_tok",
        "moe_topk",
        "top_k",
        "router_topk",
    ):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            top_k = val
            break

    return (
        num_experts if num_experts is not None else default_num_experts,
        top_k if top_k is not None else default_top_k,
    )


def _extract_num_layers_from_model_config(model_config: Any) -> Optional[int]:
    if model_config is None:
        return None
    cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if cfg is None:
        return None
    for attr in ("num_hidden_layers", "num_layers", "n_layer"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


class RightCensoredAcceptanceEstimator:
    """Position-wise online acceptance estimator with right-censoring correction.

    Given verify outcomes ``c_i in {0, ..., s}`` (number of accepted drafts per
    request at speculation depth ``s``):
      - Position ``j in {1, ..., s}`` is graded for request ``i`` iff ``c_i >= j-1``
        and accepted iff ``c_i >= j``.
      - The right-censored geometric MLE across all graded trials in a batch is
            alpha_geom = sum_i c_i / sum_i min(c_i + 1, s),
        which is unbiased even when sequences are right-censored at ``c_i == s``.
      - Per-position conditional rates ``alpha_pos[j]`` use unbiased sample-mean
        warmup before transitioning to EMA and are blended with ``alpha_geom``
        using freshness decay so stale high-position estimates never poison
        extrapolation after step drops or domain shifts.
    """

    def __init__(
        self,
        max_steps: int,
        *,
        ema_alpha: float = 0.2,
        init_alpha: float = 0.5,
        prior_weight: float = 0.25,
        pos_prior_kappa: float = 2.0,
    ) -> None:
        self.max_steps = max(0, int(max_steps))
        self.ema_alpha = float(ema_alpha)
        self.init_alpha = max(0.0, min(1.0, float(init_alpha)))
        self.prior_weight = max(1e-6, float(prior_weight))
        self.pos_prior_kappa = max(1e-6, float(pos_prior_kappa))

        self._ema_geom_a: float = self.prior_weight * self.init_alpha
        self._ema_geom_n: float = self.prior_weight
        self._geom_obs_count: int = 0

        self._pos_ema_a: List[float] = [0.0] * self.max_steps
        self._pos_ema_n: List[float] = [0.0] * self.max_steps
        self._pos_obs_count: List[int] = [0] * self.max_steps
        self._pos_last_seen: List[int] = [-1] * self.max_steps
        self._step_idx: int = 0

        # Order-independent probe-from-zero accumulator state.
        self._probe_from_zero_active: bool = False
        self._probe_prior_a: float = 0.0
        self._probe_prior_n: float = 0.0
        self._probe_acc_a: float = 0.0
        self._probe_acc_n: float = 0.0

    @property
    def alpha_geom(self) -> float:
        if self._ema_geom_n <= 1e-12:
            return self.init_alpha
        return max(0.0, min(1.0, self._ema_geom_a / self._ema_geom_n))

    @property
    def observations(self) -> int:
        return self._geom_obs_count

    def begin_probe_from_zero(self, prior_n: float = 0.5) -> None:
        """Prepare an order-independent probe window when escaping ``s == 0``."""
        pn = max(0.05, float(prior_n))
        cur_alpha = self.alpha_geom
        self._probe_from_zero_active = True
        self._probe_prior_a = pn * cur_alpha
        self._probe_prior_n = pn
        self._probe_acc_a = 0.0
        self._probe_acc_n = 0.0
        # Advance step clock so stale pre-s=0 per-position rates yield to alpha_geom.
        self._step_idx += 12

    def end_probe_from_zero(self) -> None:
        """Finalize probe-from-zero window and normalize EMA scale cleanly."""
        if not self._probe_from_zero_active:
            return
        self._probe_from_zero_active = False
        alpha = self.alpha_geom
        # Normalize to moderate weight (~1.0) so subsequent normal EMA stays responsive.
        norm_n = min(1.25, max(0.5, self._probe_prior_n + self._probe_acc_n))
        self._ema_geom_a = alpha * norm_n
        self._ema_geom_n = norm_n

    def soft_reset_for_new_request(self, blend_prior: float = 0.5) -> None:
        """Softly decay cross-request acceptance bias on a new prefill boundary."""
        self._probe_from_zero_active = False
        cur = self.alpha_geom
        w = max(0.0, min(1.0, float(blend_prior)))
        blended = (1.0 - w) * cur + w * self.init_alpha
        self._ema_geom_a = self.prior_weight * blended
        self._ema_geom_n = self.prior_weight
        self._pos_ema_a = [0.0] * self.max_steps
        self._pos_ema_n = [0.0] * self.max_steps
        self._pos_obs_count = [0] * self.max_steps
        self._pos_last_seen = [-1] * self.max_steps

    def observe(
        self,
        num_correct_drafts_per_req: Sequence[int],
        executed_steps: int,
        *,
        ema_alpha_override: Optional[float] = None,
    ) -> None:
        """Ingest one verify batch observed at speculative depth ``executed_steps``."""
        s = int(executed_steps)
        if s <= 0 or not num_correct_drafts_per_req:
            return

        if s > self.max_steps:
            extra = s - self.max_steps
            self._pos_ema_a.extend([0.0] * extra)
            self._pos_ema_n.extend([0.0] * extra)
            self._pos_obs_count.extend([0] * extra)
            self._pos_last_seen.extend([-1] * extra)
            self.max_steps = s

        lam = (
            self.ema_alpha
            if ema_alpha_override is None
            else max(0.01, min(1.0, float(ema_alpha_override)))
        )

        self._step_idx += 1
        bs = len(num_correct_drafts_per_req)
        inv_bs = 1.0 / float(bs)

        total_accepts = 0
        total_trials = 0
        pos_accepts = [0] * s
        pos_trials = [0] * s

        for raw_c in num_correct_drafts_per_req:
            c = int(raw_c)
            if c < 0:
                c = 0
            elif c > s:
                c = s
            total_accepts += c
            total_trials += c + 1 if c < s else s
            for j in range(c):
                pos_trials[j] += 1
                pos_accepts[j] += 1
            if c < s:
                pos_trials[c] += 1

        if total_trials > 0:
            batch_a = total_accepts * inv_bs
            batch_n = total_trials * inv_bs
            if self._probe_from_zero_active:
                self._probe_acc_a += batch_a
                self._probe_acc_n += batch_n
                self._ema_geom_a = self._probe_prior_a + self._probe_acc_a
                self._ema_geom_n = self._probe_prior_n + self._probe_acc_n
            else:
                self._ema_geom_a = (1.0 - lam) * self._ema_geom_a + lam * batch_a
                self._ema_geom_n = (1.0 - lam) * self._ema_geom_n + lam * batch_n
            self._geom_obs_count += 1

        for j in range(s):
            if pos_trials[j] <= 0:
                continue
            pa = pos_accepts[j] * inv_bs
            pn = pos_trials[j] * inv_bs
            if self._pos_obs_count[j] == 0:
                self._pos_ema_a[j] = pa
                self._pos_ema_n[j] = pn
            else:
                # Unbiased sample-mean warmup for early observations avoids
                # giving step 1 disproportionate weight over steps 2..5.
                eff_lam = (
                    max(lam, 1.0 / float(self._pos_obs_count[j] + 1))
                    if ema_alpha_override is None
                    else lam
                )
                self._pos_ema_a[j] = (1.0 - eff_lam) * self._pos_ema_a[j] + eff_lam * pa
                self._pos_ema_n[j] = (1.0 - eff_lam) * self._pos_ema_n[j] + eff_lam * pn
            self._pos_obs_count[j] += 1
            self._pos_last_seen[j] = self._step_idx

    def alpha_for_position(self, pos_1based: int) -> float:
        """Estimated conditional acceptance probability at 1-based draft position."""
        geom = self.alpha_geom
        idx = int(pos_1based) - 1
        if idx < 0 or idx >= self.max_steps:
            return geom
        if self._pos_obs_count[idx] <= 0 or self._pos_ema_n[idx] <= 1e-12:
            return geom
        pos_alpha = max(0.0, min(1.0, self._pos_ema_a[idx] / self._pos_ema_n[idx]))
        staleness = max(0, self._step_idx - self._pos_last_seen[idx])
        freshness = (1.0 - self.ema_alpha) ** staleness
        eff_obs = min(50.0, float(self._pos_obs_count[idx]) * self._pos_ema_n[idx])
        weight = (eff_obs / (eff_obs + self.pos_prior_kappa)) * freshness
        return weight * pos_alpha + (1.0 - weight) * geom

    def per_position_alphas(self, max_s: Optional[int] = None) -> List[float]:
        limit = self.max_steps if max_s is None else max(0, int(max_s))
        return [self.alpha_for_position(k) for k in range(1, limit + 1)]

    def predict_expected_tokens(self, steps: int) -> float:
        """Predict expected committed tokens E_tok(s) = 1 + sum_{k=1}^s prod_{j=1}^k a_j."""
        s = int(steps)
        if s <= 0:
            return 1.0
        total = 1.0
        survival = 1.0
        for k in range(1, s + 1):
            survival *= self.alpha_for_position(k)
            total += survival
        return total


@dataclass
class _ObservedLatencyBucket:
    ema_ms: float
    ema_offload_ms: float
    obs_count: int = 0
    last_seen: int = 0
    ema_global_scale: float = 1.0


class HeteroMoELatencyModel:
    """Analytical + online-calibrated step latency model for heterogeneous MoE.

    Analytical prior::

        T_prior(B, s, h) = T_draft(B, s) + T_base(B, s)
                           + 1[offload] * c_cpu * (1 - h) * E_act(B * (s + 1)) ** beta

    Refined online by observed wall-clock step timings ``(B, s) -> step_ms``,
    with:
      - two-sided outlier rejection (both prefill/JIT high spikes and async
        host-drain low glitches) plus moderate-jitter Winsorization;
      - per-bucket staleness decay so unvisited buckets smoothly re-anchor to
        the live-scaled prior instead of staying poisoned after warmup/cache shifts;
      - global multiplicative calibration ``kappa_lat`` for unvisited steps;
      - hit-rate delta compensation so sudden cache pressure shifts take effect
        immediately even on previously measured ``(B, s)`` buckets;
      - online ``c_cpu`` self-calibration whenever ``cpu_branch_ms > 0`` is
        reported via ``HeteroMoETelemetry``.
    """

    def __init__(
        self,
        *,
        num_experts: int = 256,
        top_k: int = 8,
        gamma_skew: float = 0.56,
        t_base_0_ms: float = 13.0,
        t_tok_ms: float = 0.75,
        t_draft_0_ms: float = 1.8,
        t_draft_b_ms: float = 0.08,
        draft_is_parallel: bool = False,
        c_cpu_ms: float = 2.0,
        beta: float = 0.96,
        lat_ema_alpha: float = 0.2,
        lat_prior_weight: float = 3.0,
        bucket_stale_decay: float = 0.05,
    ) -> None:
        self.num_experts = max(1, int(num_experts))
        self.top_k = max(1, int(top_k))
        self.gamma_skew = max(0.0, min(1.0, float(gamma_skew)))
        self.t_base_0_ms = max(0.1, float(t_base_0_ms))
        self.t_tok_ms = max(0.0, float(t_tok_ms))
        self.t_draft_0_ms = max(0.0, float(t_draft_0_ms))
        self.t_draft_b_ms = max(0.0, float(t_draft_b_ms))
        self.draft_is_parallel = bool(draft_is_parallel)
        self.c_cpu_ms = max(0.0, float(c_cpu_ms))
        self.beta = max(0.1, float(beta))
        self.lat_ema_alpha = max(0.01, min(1.0, float(lat_ema_alpha)))
        self.lat_prior_weight = max(0.1, float(lat_prior_weight))
        self.bucket_stale_decay = max(0.0, min(0.5, float(bucket_stale_decay)))

        self._global_scale: float = 1.0
        self._global_obs_count: int = 0
        self._obs_step: int = 0
        self._buckets: Dict[Tuple[int, int], _ObservedLatencyBucket] = {}

    def _resolve_moe_shape(self, snap: HeteroMoESnapshot) -> Tuple[int, int]:
        e = snap.num_experts if snap.num_experts > 0 else self.num_experts
        k = snap.top_k if snap.top_k > 0 else self.top_k
        return e, k

    def predict_active_experts(
        self, num_tokens: float, snap: Optional[HeteroMoESnapshot] = None
    ) -> float:
        e, k = (
            self._resolve_moe_shape(snap)
            if snap is not None
            else (self.num_experts, self.top_k)
        )
        return estimate_active_experts(num_tokens, e, k, gamma_skew=self.gamma_skew)

    def predict_draft_ms(self, batch_size: int, steps: int) -> float:
        s = max(0, int(steps))
        if s == 0:
            return 0.0
        per_unit = self.t_draft_0_ms + self.t_draft_b_ms * max(1, int(batch_size))
        return per_unit if self.draft_is_parallel else (s * per_unit)

    def predict_base_ms(self, batch_size: int, total_verify_tokens: int) -> float:
        del batch_size
        return self.t_base_0_ms + self.t_tok_ms * max(1, int(total_verify_tokens))

    def predict_offload_ms_for_tokens(
        self, total_verify_tokens: float, snap: HeteroMoESnapshot
    ) -> float:
        if not snap.offload_enabled:
            return 0.0
        miss = snap.miss_rate
        if miss <= 1e-9 or self.c_cpu_ms <= 0.0:
            return 0.0
        e_act = self.predict_active_experts(total_verify_tokens, snap)
        if e_act <= 0.0:
            return 0.0
        return self.c_cpu_ms * miss * (e_act**self.beta)

    def predict_offload_ms(
        self, batch_size: int, steps: int, snap: HeteroMoESnapshot
    ) -> float:
        m = max(1, int(batch_size)) * (max(0, int(steps)) + 1)
        return self.predict_offload_ms_for_tokens(m, snap)

    def predict_prior_ms(
        self, batch_size: int, steps: int, snap: HeteroMoESnapshot
    ) -> float:
        m = max(1, int(batch_size)) * (max(0, int(steps)) + 1)
        return (
            self.predict_draft_ms(batch_size, steps)
            + self.predict_base_ms(batch_size, m)
            + self.predict_offload_ms_for_tokens(m, snap)
        )

    def predict_scaled_prior_ms(
        self, batch_size: int, steps: int, snap: HeteroMoESnapshot
    ) -> float:
        bs = max(1, int(batch_size))
        s = max(0, int(steps))
        return max(0.1, self.predict_prior_ms(bs, s, snap) * self._global_scale)

    def bucket_freshness(self, batch_size: int, steps: int) -> float:
        bucket = self._buckets.get((max(1, int(batch_size)), max(0, int(steps))))
        if bucket is None or bucket.obs_count <= 0:
            return 0.0
        if self.bucket_stale_decay <= 0.0:
            return 1.0
        staleness = max(0, self._obs_step - bucket.last_seen)
        return (1.0 - self.bucket_stale_decay) ** staleness

    def is_valid_step_latency(
        self,
        batch_size: int,
        steps: int,
        step_ms: float,
        snap: HeteroMoESnapshot,
    ) -> bool:
        """Return False if ``step_ms`` is a clear prefill/JIT spike or drain glitch."""
        ms = float(step_ms)
        if not math.isfinite(ms) or ms <= 0.0:
            return False
        bs = max(1, int(batch_size))
        s = max(0, int(steps))
        prior_ms = max(0.1, self.predict_prior_ms(bs, s, snap))
        expected_ms = max(0.1, self.predict_step_ms(bs, s, snap))

        # Guard step 0 against catastrophic TTFT / graph-capture leaks (e.g., 3.8s-60s).
        if self._global_obs_count == 0:
            if ms > max(1500.0, 10.0 * prior_ms):
                return False
            return True

        # Guard against high spikes once at least one baseline step exists.
        if self._global_obs_count >= 3:
            if ms > 150.0 and ms > 3.0 * expected_ms:
                return False
        else:
            if ms > 250.0 and ms > 4.0 * expected_ms:
                return False

        # Guard against sub-physical async host-drain glitches (e.g., 2.5-12ms on 65ms step).
        if self._global_obs_count >= 2 and ms < 0.35 * expected_ms:
            return False

        return True

    def observe_step_latency(
        self,
        batch_size: int,
        steps: int,
        step_ms: float,
        snap: HeteroMoESnapshot,
    ) -> bool:
        """Refine online latency model from a measured wall-clock verify step.

        Returns ``True`` if the observation was accepted, ``False`` if rejected as
        an outlier spike or host-drain glitch.
        """
        ms = float(step_ms)
        if not self.is_valid_step_latency(batch_size, steps, ms, snap):
            return False

        bs = max(1, int(batch_size))
        s = max(0, int(steps))
        m = bs * (s + 1)

        # Online self-calibration of CPU offload penalty coefficient when the
        # heterogeneous MoE runtime reports actual cpu_branch_ms.
        if (
            snap.offload_enabled
            and snap.cpu_branch_ms > 0.0
            and snap.miss_rate > 0.01
        ):
            e_act = (
                snap.active_experts_mean
                if snap.active_experts_mean > 0.0
                else self.predict_active_experts(m, snap)
            )
            denom = snap.miss_rate * (max(e_act, 1e-6) ** self.beta)
            implied_c = max(0.05, min(50.0, snap.cpu_branch_ms / denom))
            self.c_cpu_ms = 0.85 * self.c_cpu_ms + 0.15 * implied_c

        prior_ms = max(0.1, self.predict_prior_ms(bs, s, snap))
        expected_ms = max(0.1, self.predict_step_ms(bs, s, snap))

        key = (bs, s)
        bucket = self._buckets.get(key)
        # Winsorize moderate single-step jitter once steady state is established
        # so one noisy step cannot skew EMA, while persistent shifts still adapt.
        ms_eff = ms
        if bucket is not None and bucket.obs_count >= 2:
            ms_eff = max(0.50 * expected_ms, min(2.0 * expected_ms, ms))

        ratio = max(0.1, min(10.0, ms_eff / prior_ms))
        if self._global_obs_count == 0:
            self._global_scale = ratio
        else:
            self._global_scale = (
                (1.0 - self.lat_ema_alpha) * self._global_scale
                + self.lat_ema_alpha * ratio
            )
        self._global_obs_count += 1
        self._obs_step += 1

        offload_ms = self.predict_offload_ms_for_tokens(m, snap)
        if bucket is None:
            self._buckets[key] = _ObservedLatencyBucket(
                ema_ms=ms_eff,
                ema_offload_ms=offload_ms,
                obs_count=1,
                last_seen=self._obs_step,
                ema_global_scale=self._global_scale,
            )
        else:
            # If the bucket was stale, let the fresh observation pull it faster.
            staleness = max(0, self._obs_step - bucket.last_seen)
            eff_alpha = (
                min(0.65, self.lat_ema_alpha * (1.0 + 0.08 * staleness))
                if staleness > 5
                else self.lat_ema_alpha
            )
            bucket.ema_ms = (1.0 - eff_alpha) * bucket.ema_ms + eff_alpha * ms_eff
            bucket.ema_offload_ms = (
                (1.0 - eff_alpha) * bucket.ema_offload_ms + eff_alpha * offload_ms
            )
            bucket.ema_global_scale = (
                (1.0 - eff_alpha) * bucket.ema_global_scale
                + eff_alpha * self._global_scale
            )
            bucket.obs_count += 1
            bucket.last_seen = self._obs_step
        return True

    def predict_step_ms(
        self, batch_size: int, steps: int, snap: HeteroMoESnapshot
    ) -> float:
        """Predict step wall-clock latency in ms for ``(batch_size, steps)``."""
        bs = max(1, int(batch_size))
        s = max(0, int(steps))
        prior_ms = self.predict_prior_ms(bs, s, snap)
        scaled_prior = max(0.1, prior_ms * self._global_scale)

        bucket = self._buckets.get((bs, s))
        if bucket is None or bucket.obs_count <= 0:
            return scaled_prior

        cur_offload = self.predict_offload_ms(bs, s, snap)
        delta_offload = cur_offload - bucket.ema_offload_ms
        staleness = max(0, self._obs_step - bucket.last_seen)
        scale_ratio = self._global_scale / max(bucket.ema_global_scale, 1e-3)
        scale_drift = abs(math.log(max(scale_ratio, 1e-3)))

        # If global hardware speed drifted significantly since this bucket was
        # last measured (e.g. cold-start -> steady-state warmup), rescale and
        # decay stale bucket weight quickly; under stationary speed, retain
        # well-measured bucket timings without forgetting.
        if scale_drift >= 0.22 and staleness > 5:
            drift_blend = min(1.0, staleness / 20.0)
            eff_scale_adj = 1.0 + drift_blend * (scale_ratio - 1.0)
            adj_obs_ms = max(0.1, bucket.ema_ms * eff_scale_adj + delta_offload)
            eff_decay = self.bucket_stale_decay
        else:
            adj_obs_ms = max(0.1, bucket.ema_ms + delta_offload)
            eff_decay = 0.0

        freshness = (1.0 - eff_decay) ** staleness if eff_decay > 0.0 else 1.0
        w_obs = (
            float(bucket.obs_count)
            / (float(bucket.obs_count) + self.lat_prior_weight)
        ) * freshness
        return max(0.1, (1.0 - w_obs) * scaled_prior + w_obs * adj_obs_ms)

    def observe_tokens_latency(
        self,
        batch_size: int,
        total_verify_tokens: int,
        step_ms: float,
        snap: HeteroMoESnapshot,
    ) -> bool:
        """DSpark helper: observe latency indexed by ``(batch_size, total_verify_tokens)``."""
        bs = max(1, int(batch_size))
        m = max(bs, int(total_verify_tokens))
        approx_s = max(0, round(m / bs) - 1)
        return self.observe_step_latency(bs, approx_s, step_ms, snap)

    def get_observed_bucket(
        self, batch_size: int, steps: int
    ) -> Optional[Tuple[float, int]]:
        bucket = self._buckets.get((max(1, int(batch_size)), max(0, int(steps))))
        if bucket is None:
            return None
        return bucket.ema_ms, bucket.obs_count


@dataclass
class AdaptiveStepRecord:
    """Structured telemetry record emitted per verify step for thesis plots."""

    step_idx: int
    batch_size: int
    bs_slot: int
    current_steps: int
    next_steps: int
    switched: bool
    reason: str
    batch_mean_accept: float
    ema_alpha_geom: float
    ema_alpha_per_pos: List[float]
    predicted_e_tok: Dict[int, float]
    predicted_step_ms: Dict[int, float]
    predicted_tps: Dict[int, float]
    observed_step_ms: Optional[float]
    observed_tps: Optional[float]
    offload_enabled: bool
    cache_hit_rate: float
    active_experts_est: float
    timestamp_s: float
    executed_steps: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _project_monotonic_step_ms(
    candidate_steps: Sequence[int],
    raw_ms: Dict[int, float],
    anchor_step: int,
) -> Dict[int, float]:
    """Project step latencies monotonically around the live-measured ``anchor_step``."""
    steps = list(candidate_steps)
    out = dict(raw_ms)
    if len(steps) <= 1:
        return out
    try:
        anchor_idx = steps.index(anchor_step)
    except ValueError:
        anchor_idx = len(steps) - 1

    # Going downward from anchor: smaller steps cannot take longer than larger steps.
    for i in range(anchor_idx - 1, -1, -1):
        s_lo = steps[i]
        s_hi = steps[i + 1]
        if out[s_lo] > out[s_hi]:
            out[s_lo] = out[s_hi]

    # Going upward from anchor: larger steps cannot be faster than smaller steps.
    for i in range(anchor_idx + 1, len(steps)):
        s_prev = steps[i - 1]
        s_cur = steps[i]
        if out[s_cur] < out[s_prev]:
            out[s_cur] = out[s_prev]

    return out


class HeteroStepSlot:
    """Per-BS-bucket heterogeneous MoE cost-aware adaptive step controller."""

    def __init__(
        self,
        *,
        bs_slot: int,
        initial_steps: int,
        cfg: Dict[str, Any],
        latency_model: HeteroMoELatencyModel,
    ) -> None:
        candidates = sorted(set(int(s) for s in cfg["candidate_steps"]))
        if not candidates or any(s < 0 for s in candidates):
            raise ValueError(
                f"candidate_steps must be non-empty non-negative ints, got {candidates!r}"
            )
        self.bs_slot = int(bs_slot)
        self.candidate_steps: List[int] = candidates
        self.latency_model = latency_model

        self.ema_alpha = float(cfg.get("ema_alpha", 0.2))
        self.update_interval = max(1, int(cfg.get("update_interval", 4)))
        self.warmup_batches = max(0, int(cfg.get("warmup_batches", 4)))
        self.min_rel_gain = max(0.0, float(cfg.get("min_rel_gain", 0.05)))
        self.probe_interval = max(0, int(cfg.get("probe_interval", 16)))
        self.nospec_probe_interval = max(
            0, int(cfg.get("nospec_probe_interval", min(self.probe_interval, 12)))
        )
        self.probe_duration = max(1, int(cfg.get("probe_duration", 2)))
        self.probe_ema_alpha = max(
            self.ema_alpha, float(cfg.get("probe_ema_alpha", 0.55))
        )
        self.high_alpha_guard = max(0.0, min(1.0, float(cfg.get("high_alpha_guard", 0.65))))
        self.high_alpha_min_rel_gain = max(
            self.min_rel_gain, float(cfg.get("high_alpha_min_rel_gain", 0.08))
        )
        self.probe_tps_margin = max(0.0, float(cfg.get("probe_tps_margin", 0.10)))
        self.request_gap_s = max(0.0, float(cfg.get("request_gap_s", 5.0)))

        if initial_steps in self.candidate_steps:
            self.initial_steps = initial_steps
        else:
            self.initial_steps = self.candidate_steps[len(self.candidate_steps) // 2]
        self.current_steps = self.initial_steps

        self.estimator = RightCensoredAcceptanceEstimator(
            max_steps=max(self.candidate_steps),
            ema_alpha=self.ema_alpha,
            init_alpha=float(cfg.get("init_alpha", 0.55)),
            prior_weight=float(cfg.get("prior_weight", 0.25)),
            pos_prior_kappa=float(cfg.get("pos_prior_kappa", 2.0)),
        )

        self._total_steps: int = 0
        self._steps_at_current: int = 0
        self._steps_since_decision: int = 0
        self._probe_remaining: int = 0
        self._pre_probe_steps: int = self.current_steps
        self._nospec_probe_reverts: int = 0
        self._probe_accepts_seen: float = 0.0
        self._downshift_confirm_count: int = 0
        self._last_observed_step_ms: Optional[float] = None
        self._last_observed_steps: Optional[int] = None
        self._last_observed_bs: Optional[int] = None
        self._last_update_monotonic_s: Optional[float] = None
        self._dirty_since_prefill: bool = False

    def on_prefill(self) -> None:
        """Reset stale cross-request state on a prefill boundary while keeping latency calibration."""
        if not self._dirty_since_prefill:
            return
        self._dirty_since_prefill = False
        self.estimator.soft_reset_for_new_request(blend_prior=0.5)
        self._probe_remaining = 0
        self._nospec_probe_reverts = 0
        self._downshift_confirm_count = 0
        self._steps_at_current = 0
        self._steps_since_decision = 0
        self._last_observed_step_ms = None
        self._last_observed_steps = None
        self._last_observed_bs = None
        self._last_update_monotonic_s = None
        # Restart fresh requests at initial_steps (typically max_steps) so a prior
        # request's hard thinking phase does not penalize a new request's cold start.
        self.current_steps = self.initial_steps
        self._pre_probe_steps = self.current_steps

    def observe_step_latency(
        self, batch_size: int, steps: int, step_ms: float, snap: HeteroMoESnapshot
    ) -> bool:
        accepted = self.latency_model.observe_step_latency(batch_size, steps, step_ms, snap)
        if accepted:
            self._last_observed_step_ms = float(step_ms)
            self._last_observed_steps = int(steps)
            self._last_observed_bs = int(batch_size)
        return accepted

    def _should_probe_upward(
        self,
        old_steps: int,
        bs: int,
        snap: HeteroMoESnapshot,
        pred_e_tok: Dict[int, float],
        pred_tps: Dict[int, float],
    ) -> bool:
        if old_steps >= self.candidate_steps[-1]:
            return False

        # Blind state (s == 0): periodic probing is required because no draft
        # acceptance feedback is available while drafting is disabled. Apply
        # mild capped exponential backoff on consecutive reverted probes so long
        # low-acceptance <think> blocks pay minimal probe overhead while still
        # recovering rapidly when acceptance rises (e.g. tool_calls / code).
        if old_steps == 0:
            base = self.nospec_probe_interval
            if base <= 0:
                return False
            max_interval = max(base, min(28, base * 2))
            eff_interval = min(
                max_interval,
                int(round(base * (1.5 ** min(self._nospec_probe_reverts, 3)))),
            )
            return self._steps_at_current >= eff_interval

        # Partial-observation state (0 < s < max_steps): we already observe live
        # unbiased right-censored alpha_geom every step. Only probe upward when
        # the next higher step is plausibly competitive or has a stale latency
        # estimate that could be masking a throughput win.
        if self.probe_interval <= 0 or self._steps_at_current < self.probe_interval:
            return False
        if self.estimator.alpha_geom < 0.50:
            return False

        cur_idx = self.candidate_steps.index(old_steps)
        probe_s = self.candidate_steps[cur_idx + 1]
        cur_tps = pred_tps[old_steps]
        if pred_tps[probe_s] >= cur_tps * (1.0 - self.probe_tps_margin):
            return True

        # Also allow probing if probe_s's latency bucket is stale/unobserved and
        # the live-scaled analytical prior predicts it is competitive.
        if self.latency_model.bucket_freshness(bs, probe_s) < 0.45:
            prior_ms = self.latency_model.predict_scaled_prior_ms(bs, probe_s, snap)
            prior_tps = (bs * pred_e_tok[probe_s]) / (prior_ms / 1000.0)
            if prior_tps >= cur_tps * (1.0 - self.probe_tps_margin):
                return True
        return False

    def update(
        self,
        num_correct_drafts_per_req: Sequence[int],
        *,
        batch_size: int,
        snap: HeteroMoESnapshot,
        executed_steps: Optional[int] = None,
    ) -> Tuple[bool, AdaptiveStepRecord]:
        """Update online estimators and decide next speculative step depth."""
        now_s = time.monotonic()
        if (
            self.request_gap_s > 0.0
            and self._last_update_monotonic_s is not None
            and (now_s - self._last_update_monotonic_s) > self.request_gap_s
        ):
            self.on_prefill()
        self._last_update_monotonic_s = now_s
        self._dirty_since_prefill = True

        bs = max(1, int(batch_size or len(num_correct_drafts_per_req) or 1))
        eff_steps = (
            self.current_steps if executed_steps is None else max(0, int(executed_steps))
        )
        old_steps = self.current_steps

        self._total_steps += 1
        self._steps_at_current += 1

        batch_mean_accept = (
            float(sum(num_correct_drafts_per_req)) / float(len(num_correct_drafts_per_req))
            if num_correct_drafts_per_req
            else 0.0
        )

        # Ingest acceptance feedback. Never boost ema_alpha when probing between
        # non-zero steps (where single-step BS=1 noise would destabilize alpha);
        # probe-from-zero uses order-independent accumulator shrinkage instead.
        if eff_steps > 0 and num_correct_drafts_per_req:
            self.estimator.observe(
                num_correct_drafts_per_req,
                eff_steps,
                ema_alpha_override=None,
            )

        pred_e_tok: Dict[int, float] = {}
        raw_pred_ms: Dict[int, float] = {}
        for s in self.candidate_steps:
            pred_e_tok[s] = self.estimator.predict_expected_tokens(s)
            raw_pred_ms[s] = self.latency_model.predict_step_ms(bs, s, snap)

        pred_ms = _project_monotonic_step_ms(
            self.candidate_steps, raw_pred_ms, anchor_step=eff_steps
        )
        pred_tps: Dict[int, float] = {
            s: (bs * pred_e_tok[s]) / (pred_ms[s] / 1000.0) for s in self.candidate_steps
        }

        next_steps = old_steps
        switched = False
        reason = "hold"
        max_cand = self.candidate_steps[-1]

        if self._probe_remaining > 0:
            self._probe_accepts_seen += batch_mean_accept
            self._probe_remaining -= 1
            if self._probe_remaining > 0:
                reason = "probing"
            else:
                was_from_zero = self._pre_probe_steps == 0
                if was_from_zero:
                    self.estimator.end_probe_from_zero()
                    # Recompute predictions with finalized probe-from-zero alpha.
                    for s in self.candidate_steps:
                        pred_e_tok[s] = self.estimator.predict_expected_tokens(s)
                        pred_tps[s] = (bs * pred_e_tok[s]) / (pred_ms[s] / 1000.0)

                best_s = max(self.candidate_steps, key=lambda s: pred_tps[s])
                pre_s = self._pre_probe_steps
                if best_s == old_steps:
                    if (
                        pre_s in pred_tps
                        and pre_s != old_steps
                        and pred_tps[old_steps]
                        <= pred_tps[pre_s] * (1.0 + self.min_rel_gain)
                    ):
                        next_steps = pre_s
                        switched = True
                        reason = "probe_reverted"
                    else:
                        reason = "probe_accepted"
                elif best_s == pre_s:
                    next_steps = pre_s
                    switched = True
                    reason = "probe_reverted"
                else:
                    if pred_tps[best_s] > pred_tps[old_steps] * (
                        1.0 + self.min_rel_gain
                    ):
                        next_steps = best_s
                        switched = True
                        reason = "tps_optimal"
                    elif (
                        pre_s in pred_tps
                        and pre_s != old_steps
                        and pred_tps[old_steps]
                        <= pred_tps[pre_s] * (1.0 + self.min_rel_gain)
                    ):
                        next_steps = pre_s
                        switched = True
                        reason = "probe_reverted"
                    else:
                        reason = "probe_accepted"
                self._steps_since_decision = 0
                self._downshift_confirm_count = 0
                if was_from_zero:
                    if reason == "probe_reverted" and self._probe_accepts_seen <= 0.0:
                        self._nospec_probe_reverts = min(self._nospec_probe_reverts + 1, 4)
                    else:
                        self._nospec_probe_reverts = 0
                self._probe_accepts_seen = 0.0
        elif self._total_steps <= self.warmup_batches:
            reason = "warmup"
        elif self._should_probe_upward(old_steps, bs, snap, pred_e_tok, pred_tps):
            cur_idx = self.candidate_steps.index(old_steps)
            probe_s = self.candidate_steps[cur_idx + 1]
            self._pre_probe_steps = old_steps
            self._probe_accepts_seen = 0.0
            if old_steps == 0:
                self.estimator.begin_probe_from_zero(prior_n=0.45)
            next_steps = probe_s
            switched = True
            self._probe_remaining = self.probe_duration
            self._steps_since_decision = 0
            self._downshift_confirm_count = 0
            reason = "probe"
        else:
            self._steps_since_decision += 1
            if self._steps_since_decision < self.update_interval:
                reason = "dwell"
            else:
                self._steps_since_decision = 0
                best_s = max(self.candidate_steps, key=lambda s: pred_tps[s])
                cur_tps = pred_tps[old_steps]
                best_tps = pred_tps[best_s]
                rel_gain = (best_tps - cur_tps) / max(cur_tps, 1e-9)

                # Anti-flapping protection when already at max_steps with high
                # acceptance: avoid costly downward excursions from transient
                # 1-2 step BS=1 variance, while allowing instant downshift when
                # acceptance genuinely drops (e.g., <think> reasoning phases).
                alpha_g = self.estimator.alpha_geom
                req_gain = self.min_rel_gain
                hold_for_confirm = False
                if (
                    old_steps == max_cand
                    and best_s < old_steps
                    and alpha_g >= self.high_alpha_guard
                ):
                    req_gain = self.high_alpha_min_rel_gain
                    if rel_gain > req_gain:
                        self._downshift_confirm_count += 1
                        if self._downshift_confirm_count < 2:
                            hold_for_confirm = True
                    else:
                        self._downshift_confirm_count = 0
                else:
                    self._downshift_confirm_count = 0

                if (
                    best_s != old_steps
                    and rel_gain > req_gain
                    and not hold_for_confirm
                ):
                    next_steps = best_s
                    switched = True
                    self._downshift_confirm_count = 0
                    reason = "tps_optimal"
                elif old_steps == 0:
                    reason = "nospec_wait_probe"
                elif best_s != old_steps:
                    reason = "hysteresis_hold"
                else:
                    reason = "hold"

        if switched:
            self.current_steps = next_steps
            self._steps_at_current = 0
            if next_steps == 0 and reason != "probe_reverted":
                self._nospec_probe_reverts = 0
            elif next_steps > 0 and reason not in ("probe", "probe_reverted"):
                self._nospec_probe_reverts = 0
            log_info_on_rank0(
                logger,
                f"HeteroMoE adaptive spec switch (bs={bs}, slot={self.bs_slot}): "
                f"steps {old_steps} -> {next_steps} [{reason}] "
                f"(alpha_geom={self.estimator.alpha_geom:.3f}, "
                f"offload={snap.offload_enabled}, hit={snap.hit_rate:.2f}, "
                f"pred_tps={pred_tps[old_steps]:.1f}->{pred_tps[next_steps]:.1f})",
            )

        obs_ms = self._last_observed_step_ms
        obs_tps = (
            (bs * (1.0 + batch_mean_accept)) / (obs_ms / 1000.0)
            if obs_ms is not None and obs_ms > 0.0
            else None
        )
        self._last_observed_step_ms = None

        active_experts_est = (
            snap.active_experts_mean
            if snap.active_experts_mean > 0.0
            else self.latency_model.predict_active_experts(bs * (eff_steps + 1), snap)
        )

        record = AdaptiveStepRecord(
            step_idx=self._total_steps,
            batch_size=bs,
            bs_slot=self.bs_slot,
            current_steps=old_steps,
            next_steps=self.current_steps,
            switched=switched,
            reason=reason,
            batch_mean_accept=batch_mean_accept,
            ema_alpha_geom=self.estimator.alpha_geom,
            ema_alpha_per_pos=self.estimator.per_position_alphas(
                max(self.candidate_steps)
            ),
            predicted_e_tok=pred_e_tok,
            predicted_step_ms=pred_ms,
            predicted_tps=pred_tps,
            observed_step_ms=obs_ms,
            observed_tps=obs_tps,
            offload_enabled=snap.offload_enabled,
            cache_hit_rate=snap.hit_rate,
            active_experts_est=active_experts_est,
            timestamp_s=now_s,
            executed_steps=eff_steps,
        )
        return switched, record


def _load_hetero_config(
    cfg_path: Optional[str] = None,
    cfg_dict: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[int, Dict[str, Any]]]:
    if cfg_dict is not None:
        cfg = dict(cfg_dict)
    elif cfg_path is not None:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in DEFAULT_HETERO_ADAPTIVE_CONFIG.items()
        }

    # Optional env override for quick candidate_steps sweeps without temp JSONs.
    env_steps_raw = os.environ.get("SGLANG_ADAPTIVE_SPEC_CANDIDATE_STEPS")
    if cfg_dict is None and cfg_path is None and env_steps_raw:
        parsed_steps = sorted(
            {int(tok.strip()) for tok in env_steps_raw.split(",") if tok.strip()}
        )
        if not parsed_steps or any(s < 0 for s in parsed_steps):
            raise ValueError(
                f"Invalid SGLANG_ADAPTIVE_SPEC_CANDIDATE_STEPS={env_steps_raw!r}"
            )
        cfg = {
            "policy": "hetero_moe",
            "1": {"candidate_steps": parsed_steps},
        }

    bs_entries: Dict[int, Dict[str, Any]] = {}
    for key, entry in cfg.items():
        if not str(key).isdigit():
            continue
        steps = entry.get("candidate_steps")
        if (
            not isinstance(steps, list)
            or not steps
            or not all(isinstance(s, int) and s >= 0 for s in steps)
        ):
            raise ValueError(
                f"BS {key}: candidate_steps must be a list of non-negative ints, "
                f"got {steps!r}"
            )
        bs_entries[int(key)] = entry

    if not bs_entries:
        raise ValueError(
            "HeteroMoE adaptive config requires at least one integer-string BS key, "
            f'e.g. {{"1": {{"candidate_steps": [0, 1, 2, 3]}}}}. Got keys: {list(cfg.keys())}'
        )
    return cfg, bs_entries


class HeteroMoEAdaptivePolicy:
    """SGLang ``AdaptiveSpecPolicy`` implementation for CPU+NPU heterogeneous MoE."""

    def __init__(
        self,
        initial_steps: int,
        cfg_path: Optional[str] = None,
        *,
        cfg_dict: Optional[Dict[str, Any]] = None,
        telemetry: Optional[HeteroMoETelemetry] = None,
        model_config: Any = None,
        draft_is_parallel: bool = False,
        max_history: int = 10000,
        trace_path: Optional[str] = None,
    ) -> None:
        cfg, bs_entries = _load_hetero_config(cfg_path=cfg_path, cfg_dict=cfg_dict)
        self._telemetry = (
            telemetry if telemetry is not None else get_hetero_moe_telemetry()
        )
        self._bs_list: List[int] = sorted(bs_entries)
        self._cuda_graph_bs: Optional[List[int]] = None

        default_e, default_k = extract_moe_params_from_model_config(model_config)
        num_layers = _extract_num_layers_from_model_config(model_config)
        default_t_base = (
            max(12.0, 0.35 * float(num_layers)) if num_layers is not None else 13.0
        )

        self.latency_model = HeteroMoELatencyModel(
            num_experts=int(cfg.get("num_experts", default_e)),
            top_k=int(cfg.get("top_k", default_k)),
            gamma_skew=float(cfg.get("gamma_skew", 0.56)),
            t_base_0_ms=float(cfg.get("t_base_0_ms", default_t_base)),
            t_tok_ms=float(cfg.get("t_tok_ms", 0.75)),
            t_draft_0_ms=float(cfg.get("t_draft_0_ms", 1.8)),
            t_draft_b_ms=float(cfg.get("t_draft_b_ms", 0.08)),
            draft_is_parallel=bool(cfg.get("draft_is_parallel", draft_is_parallel)),
            c_cpu_ms=float(cfg.get("c_cpu_ms", 2.0)),
            beta=float(cfg.get("beta", 0.96)),
            lat_ema_alpha=float(cfg.get("lat_ema_alpha", 0.2)),
            lat_prior_weight=float(cfg.get("lat_prior_weight", 3.0)),
            bucket_stale_decay=float(cfg.get("bucket_stale_decay", 0.05)),
        )

        self._slots: Dict[int, HeteroStepSlot] = {}
        for bs, entry in sorted(bs_entries.items()):
            merged = {**cfg, **entry}
            self._slots[bs] = HeteroStepSlot(
                bs_slot=bs,
                initial_steps=initial_steps,
                cfg=merged,
                latency_model=self.latency_model,
            )

        self._history: Deque[AdaptiveStepRecord] = deque(maxlen=max(1, int(max_history)))
        self._trace_path = trace_path or os.environ.get("SGLANG_ADAPTIVE_SPEC_TRACE_PATH")
        self._global_step_idx: int = 0

        first_slot = self._slots[self._bs_list[0]]
        log_info_on_rank0(
            logger,
            f"HeteroMoEAdaptivePolicy initialized: "
            f"steps={first_slot.current_steps}, "
            f"candidate_steps={self.candidate_steps}, "
            f"E={self.latency_model.num_experts}, top_k={self.latency_model.top_k}, "
            f"gamma_skew={self.latency_model.gamma_skew:.2f}, "
            f"beta={self.latency_model.beta:.2f}, c_cpu={self.latency_model.c_cpu_ms:.2f}",
        )

    @cached_property
    def candidate_steps(self) -> List[int]:
        """Union of all BS slots' candidate steps."""
        return sorted({s for slot in self._slots.values() for s in slot.candidate_steps})

    def set_cuda_graph_bs(self, cuda_graph_bs: Optional[List[int]]) -> None:
        self._cuda_graph_bs = sorted(cuda_graph_bs) if cuda_graph_bs else None

    def get_steps_for_batch(self, batch_size: int) -> int:
        return self._route(batch_size).current_steps

    def on_prefill(self) -> None:
        """Notify all slots of a prefill / new-request boundary."""
        for slot in self._slots.values():
            slot.on_prefill()

    def observe_step_latency(
        self, batch_size: int, steps: int, step_ms: float
    ) -> bool:
        """Feed measured wall-clock step latency ``(batch_size, steps) -> step_ms``."""
        snap = self._telemetry.snapshot()
        slot = self._route(batch_size)
        return slot.observe_step_latency(batch_size, steps, step_ms, snap)

    def on_verify_complete(
        self, num_correct_drafts_per_req: List[int], batch_size: int
    ) -> Optional[int]:
        """``AdaptiveSpecPolicy`` entrypoint called after each decode verify."""
        return self.on_verify_complete_with_steps(
            num_correct_drafts_per_req, batch_size=batch_size, executed_steps=None
        )

    def on_verify_complete_with_steps(
        self,
        num_correct_drafts_per_req: Sequence[int],
        *,
        batch_size: int,
        executed_steps: Optional[int] = None,
    ) -> Optional[int]:
        """Verify completion hook aware of the exact ``executed_steps`` under overlap."""
        eff_bs = max(1, int(batch_size or len(num_correct_drafts_per_req) or 1))
        slot = self._route(eff_bs)
        snap = self._telemetry.snapshot()
        switched, record = slot.update(
            num_correct_drafts_per_req,
            batch_size=eff_bs,
            snap=snap,
            executed_steps=executed_steps,
        )
        self._global_step_idx += 1
        record.step_idx = self._global_step_idx
        self._history.append(record)
        self._maybe_append_trace(record)
        return slot.current_steps if switched else None

    def cuda_graph_bs_for_step(self, step: int) -> Optional[List[int]]:
        """Return cuda_graph_bs values that can reach ``step`` at runtime."""
        if self._cuda_graph_bs is None:
            return None
        return [
            v
            for v in self._cuda_graph_bs
            if step in self._slots[self._find_closest_bs(v)].candidate_steps
        ]

    def get_history(self) -> List[Dict[str, Any]]:
        """Return structured telemetry records as plain JSON-serializable dicts."""
        return [rec.to_dict() for rec in self._history]

    def dump_history_json(self, path: str) -> None:
        """Write full structured telemetry history to a JSON file."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "summary": self.summary(),
                    "history": self.get_history(),
                },
                f,
                indent=2,
            )

    def summary(self) -> Dict[str, Any]:
        """Aggregate summary statistics across recorded history."""
        step_counts: Dict[int, int] = {}
        switches = 0
        for rec in self._history:
            step_counts[rec.current_steps] = step_counts.get(rec.current_steps, 0) + 1
            if rec.switched:
                switches += 1
        return {
            "total_steps": self._global_step_idx,
            "recorded_steps": len(self._history),
            "num_switches": switches,
            "step_distribution": step_counts,
            "candidate_steps": self.candidate_steps,
            "num_experts": self.latency_model.num_experts,
            "top_k": self.latency_model.top_k,
            "c_cpu_ms": self.latency_model.c_cpu_ms,
            "global_latency_scale": self.latency_model._global_scale,
        }

    def _maybe_append_trace(self, record: AdaptiveStepRecord) -> None:
        if not self._trace_path:
            return
        try:
            parent = os.path.dirname(os.path.abspath(self._trace_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(self._trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record.to_dict()) + "\n")
        except OSError as exc:
            logger.warning("Failed to append adaptive spec trace: %s", exc)

    def _route(self, batch_size: int) -> HeteroStepSlot:
        return self._slots[
            self._find_closest_bs(self._pad_to_cuda_graph_bs(batch_size))
        ]

    def _pad_to_cuda_graph_bs(self, batch_size: int) -> int:
        if self._cuda_graph_bs is None:
            return batch_size
        idx = bisect.bisect_left(self._cuda_graph_bs, batch_size)
        return (
            self._cuda_graph_bs[idx] if idx < len(self._cuda_graph_bs) else batch_size
        )

    def _find_closest_bs(self, target: int) -> int:
        idx = bisect.bisect_right(self._bs_list, target) - 1
        return self._bs_list[max(0, idx)]
