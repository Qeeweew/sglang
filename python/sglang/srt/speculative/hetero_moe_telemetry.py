"""Shared lightweight telemetry bridge for CPU+NPU heterogeneous MoE inference.

Zero external dependencies (Python standard library only) so that external
offload runtimes (e.g., ``MoE-Ascend-Opt``) and SGLang's adaptive speculative
decoding policies can exchange live cache hit-rate and active-expert telemetry
without circular imports or framework overhead.

Typical runtime producer usage (from ``MoE-Ascend-Opt``)::

    from sglang.srt.speculative.hetero_moe_telemetry import report_cache_metrics

    report_cache_metrics(
        hit_rate=0.62,
        active_experts_mean=22.4,
        offload_enabled=True,
        cpu_branch_ms=14.8,
    )

Typical policy consumer usage::

    from sglang.srt.speculative.hetero_moe_telemetry import snapshot

    snap = snapshot()
    if snap.offload_enabled:
        ...

Environment overrides for pure-NPU vs. CPU-offload ablation testing:
    - ``SGLANG_HETERO_MOE_PROFILE``: named preset (``pure_npu``,
      ``offload_high_hit``, ``offload_med_hit``, ``offload_low_hit``,
      ``qwen4_offload``, ``dsv41_offload``) or a JSON dict of snapshot fields.
    - ``SGLANG_HETERO_MOE_OFFLOAD``: ``0``/``1``/``false``/``true``.
    - ``SGLANG_HETERO_MOE_HIT_RATE``: float in ``[0.0, 1.0]``.
    - ``SGLANG_HETERO_MOE_ACTIVE_EXPERTS``: non-negative float.
    - ``SGLANG_HETERO_MOE_CPU_BRANCH_MS``: non-negative float.
    - ``SGLANG_HETERO_MOE_NUM_EXPERTS``: non-negative int.
    - ``SGLANG_HETERO_MOE_TOP_K``: non-negative int.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

__all__ = [
    "HeteroMoESnapshot",
    "HeteroMoETelemetry",
    "SYNTHETIC_PROFILES",
    "clear_synthetic_profile",
    "get_hetero_moe_telemetry",
    "report_cache_metrics",
    "reset_hetero_moe_telemetry",
    "set_synthetic_profile",
    "snapshot",
]


def _clamp_hit_rate(value: float) -> float:
    v = float(value)
    if not math.isfinite(v):
        return 1.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _clamp_nonneg(value: float) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        return 0.0
    return v


def _parse_bool_env(raw: str) -> bool:
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Invalid boolean environment value: {raw!r}")


@dataclass(frozen=True)
class HeteroMoESnapshot:
    """Immutable point-in-time view of heterogeneous CPU+NPU MoE metrics."""

    hit_rate: float = 1.0
    active_experts_mean: float = 0.0
    offload_enabled: bool = False
    cpu_branch_ms: float = 0.0
    num_experts: int = 0
    top_k: int = 0
    timestamp_s: float = 0.0
    report_count: int = 0
    source: str = "default"

    @property
    def miss_rate(self) -> float:
        return 1.0 - self.hit_rate

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hit_rate": self.hit_rate,
            "miss_rate": self.miss_rate,
            "active_experts_mean": self.active_experts_mean,
            "offload_enabled": self.offload_enabled,
            "cpu_branch_ms": self.cpu_branch_ms,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "timestamp_s": self.timestamp_s,
            "report_count": self.report_count,
            "source": self.source,
        }


SYNTHETIC_PROFILES: Dict[str, Dict[str, Any]] = {
    "pure_npu": {
        "offload_enabled": False,
        "hit_rate": 1.0,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
    },
    "offload_high_hit": {
        "offload_enabled": True,
        "hit_rate": 0.80,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
    },
    "offload_med_hit": {
        "offload_enabled": True,
        "hit_rate": 0.50,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
    },
    "offload_low_hit": {
        "offload_enabled": True,
        "hit_rate": 0.25,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
    },
    "qwen4_offload": {
        "offload_enabled": True,
        "hit_rate": 0.45,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
        "num_experts": 256,
        "top_k": 8,
    },
    "dsv41_offload": {
        "offload_enabled": True,
        "hit_rate": 0.40,
        "active_experts_mean": 0.0,
        "cpu_branch_ms": 0.0,
        "num_experts": 384,
        "top_k": 6,
    },
}


class HeteroMoETelemetry:
    """Thread-safe singleton telemetry bridge between MoE offload and spec decode."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._hit_rate: float = 1.0
        self._active_experts_mean: float = 0.0
        self._offload_enabled: bool = False
        self._cpu_branch_ms: float = 0.0
        self._num_experts: int = 0
        self._top_k: int = 0
        self._timestamp_s: float = 0.0
        self._report_count: int = 0
        self._synthetic_profile: Optional[HeteroMoESnapshot] = None

    def report_cache_metrics(
        self,
        hit_rate: float,
        active_experts_mean: float = 0.0,
        offload_enabled: bool = True,
        cpu_branch_ms: float = 0.0,
        *,
        num_experts: int = 0,
        top_k: int = 0,
    ) -> HeteroMoESnapshot:
        """Report live cache and CPU offload metrics from the MoE runtime."""
        now = time.monotonic()
        clamped_hit = _clamp_hit_rate(hit_rate)
        clamped_act = _clamp_nonneg(active_experts_mean)
        clamped_cpu = _clamp_nonneg(cpu_branch_ms)
        offload = bool(offload_enabled)
        ne = max(0, int(num_experts))
        tk = max(0, int(top_k))

        with self._lock:
            self._hit_rate = clamped_hit
            self._active_experts_mean = clamped_act
            self._offload_enabled = offload
            self._cpu_branch_ms = clamped_cpu
            if ne > 0:
                self._num_experts = ne
            if tk > 0:
                self._top_k = tk
            self._timestamp_s = now
            self._report_count += 1
            return HeteroMoESnapshot(
                hit_rate=self._hit_rate,
                active_experts_mean=self._active_experts_mean,
                offload_enabled=self._offload_enabled,
                cpu_branch_ms=self._cpu_branch_ms,
                num_experts=self._num_experts,
                top_k=self._top_k,
                timestamp_s=self._timestamp_s,
                report_count=self._report_count,
                source="runtime",
            )

    def set_synthetic_profile(
        self,
        *,
        hit_rate: float = 1.0,
        active_experts_mean: float = 0.0,
        offload_enabled: bool = True,
        cpu_branch_ms: float = 0.0,
        num_experts: int = 0,
        top_k: int = 0,
    ) -> HeteroMoESnapshot:
        """Install an in-process synthetic profile (highest precedence)."""
        snap = HeteroMoESnapshot(
            hit_rate=_clamp_hit_rate(hit_rate),
            active_experts_mean=_clamp_nonneg(active_experts_mean),
            offload_enabled=bool(offload_enabled),
            cpu_branch_ms=_clamp_nonneg(cpu_branch_ms),
            num_experts=max(0, int(num_experts)),
            top_k=max(0, int(top_k)),
            timestamp_s=time.monotonic(),
            report_count=0,
            source="synthetic",
        )
        with self._lock:
            self._synthetic_profile = snap
        return snap

    def clear_synthetic_profile(self) -> None:
        with self._lock:
            self._synthetic_profile = None

    def reset(self) -> None:
        """Reset live metrics and synthetic profile back to pure-NPU defaults."""
        with self._lock:
            self._hit_rate = 1.0
            self._active_experts_mean = 0.0
            self._offload_enabled = False
            self._cpu_branch_ms = 0.0
            self._num_experts = 0
            self._top_k = 0
            self._timestamp_s = 0.0
            self._report_count = 0
            self._synthetic_profile = None

    def snapshot(self) -> HeteroMoESnapshot:
        """Return the current heterogeneous MoE snapshot.

        Precedence:
          1. Programmatic synthetic profile (``set_synthetic_profile``).
          2. Environment variable overrides (``SGLANG_HETERO_MOE_*``).
          3. Live metrics reported via ``report_cache_metrics``.
          4. Pure-NPU default (``offload_enabled=False, hit_rate=1.0``).
        """
        with self._lock:
            if self._synthetic_profile is not None:
                return self._synthetic_profile
            base = HeteroMoESnapshot(
                hit_rate=self._hit_rate,
                active_experts_mean=self._active_experts_mean,
                offload_enabled=self._offload_enabled,
                cpu_branch_ms=self._cpu_branch_ms,
                num_experts=self._num_experts,
                top_k=self._top_k,
                timestamp_s=self._timestamp_s,
                report_count=self._report_count,
                source="runtime" if self._report_count > 0 else "default",
            )
        return self._apply_env_overrides(base)

    @staticmethod
    def _apply_env_overrides(base: HeteroMoESnapshot) -> HeteroMoESnapshot:
        profile_raw = os.environ.get("SGLANG_HETERO_MOE_PROFILE")
        offload_raw = os.environ.get("SGLANG_HETERO_MOE_OFFLOAD")
        hit_raw = os.environ.get("SGLANG_HETERO_MOE_HIT_RATE")
        act_raw = os.environ.get("SGLANG_HETERO_MOE_ACTIVE_EXPERTS")
        cpu_raw = os.environ.get("SGLANG_HETERO_MOE_CPU_BRANCH_MS")
        ne_raw = os.environ.get("SGLANG_HETERO_MOE_NUM_EXPERTS")
        tk_raw = os.environ.get("SGLANG_HETERO_MOE_TOP_K")

        if (
            profile_raw is None
            and offload_raw is None
            and hit_raw is None
            and act_raw is None
            and cpu_raw is None
            and ne_raw is None
            and tk_raw is None
        ):
            return base

        hit_rate = base.hit_rate
        active_experts_mean = base.active_experts_mean
        offload_enabled = base.offload_enabled
        cpu_branch_ms = base.cpu_branch_ms
        num_experts = base.num_experts
        top_k = base.top_k

        if profile_raw is not None and profile_raw.strip():
            key = profile_raw.strip()
            if key in SYNTHETIC_PROFILES:
                prof = SYNTHETIC_PROFILES[key]
            elif key.startswith("{"):
                prof = json.loads(key)
            else:
                raise ValueError(
                    f"Unknown SGLANG_HETERO_MOE_PROFILE={key!r}. "
                    f"Valid presets: {sorted(SYNTHETIC_PROFILES)} or JSON dict."
                )
            if "offload_enabled" in prof:
                offload_enabled = bool(prof["offload_enabled"])
            if "hit_rate" in prof:
                hit_rate = _clamp_hit_rate(prof["hit_rate"])
            if "active_experts_mean" in prof:
                active_experts_mean = _clamp_nonneg(prof["active_experts_mean"])
            if "cpu_branch_ms" in prof:
                cpu_branch_ms = _clamp_nonneg(prof["cpu_branch_ms"])
            if "num_experts" in prof:
                num_experts = max(0, int(prof["num_experts"]))
            if "top_k" in prof:
                top_k = max(0, int(prof["top_k"]))

        if offload_raw is not None:
            offload_enabled = _parse_bool_env(offload_raw)
            if not offload_enabled and hit_raw is None and profile_raw is None:
                hit_rate = 1.0
                cpu_branch_ms = 0.0
        if hit_raw is not None and hit_raw.strip():
            hit_rate = _clamp_hit_rate(float(hit_raw))
            if offload_raw is None and profile_raw is None and hit_rate < 1.0:
                offload_enabled = True
        if act_raw is not None and act_raw.strip():
            active_experts_mean = _clamp_nonneg(float(act_raw))
        if cpu_raw is not None and cpu_raw.strip():
            cpu_branch_ms = _clamp_nonneg(float(cpu_raw))
        if ne_raw is not None and ne_raw.strip():
            num_experts = max(0, int(ne_raw))
        if tk_raw is not None and tk_raw.strip():
            top_k = max(0, int(tk_raw))

        return HeteroMoESnapshot(
            hit_rate=hit_rate,
            active_experts_mean=active_experts_mean,
            offload_enabled=offload_enabled,
            cpu_branch_ms=cpu_branch_ms,
            num_experts=num_experts,
            top_k=top_k,
            timestamp_s=base.timestamp_s or time.monotonic(),
            report_count=base.report_count,
            source="env_override",
        )


_GLOBAL_TELEMETRY = HeteroMoETelemetry()


def get_hetero_moe_telemetry() -> HeteroMoETelemetry:
    """Return the process-wide HeteroMoETelemetry singleton."""
    return _GLOBAL_TELEMETRY


def report_cache_metrics(
    hit_rate: float,
    active_experts_mean: float = 0.0,
    offload_enabled: bool = True,
    cpu_branch_ms: float = 0.0,
    *,
    num_experts: int = 0,
    top_k: int = 0,
) -> HeteroMoESnapshot:
    """Convenience wrapper around ``get_hetero_moe_telemetry().report_cache_metrics``."""
    return _GLOBAL_TELEMETRY.report_cache_metrics(
        hit_rate=hit_rate,
        active_experts_mean=active_experts_mean,
        offload_enabled=offload_enabled,
        cpu_branch_ms=cpu_branch_ms,
        num_experts=num_experts,
        top_k=top_k,
    )


def snapshot() -> HeteroMoESnapshot:
    """Convenience wrapper around ``get_hetero_moe_telemetry().snapshot``."""
    return _GLOBAL_TELEMETRY.snapshot()


def set_synthetic_profile(
    *,
    hit_rate: float = 1.0,
    active_experts_mean: float = 0.0,
    offload_enabled: bool = True,
    cpu_branch_ms: float = 0.0,
    num_experts: int = 0,
    top_k: int = 0,
) -> HeteroMoESnapshot:
    return _GLOBAL_TELEMETRY.set_synthetic_profile(
        hit_rate=hit_rate,
        active_experts_mean=active_experts_mean,
        offload_enabled=offload_enabled,
        cpu_branch_ms=cpu_branch_ms,
        num_experts=num_experts,
        top_k=top_k,
    )


def clear_synthetic_profile() -> None:
    _GLOBAL_TELEMETRY.clear_synthetic_profile()


def reset_hetero_moe_telemetry() -> None:
    _GLOBAL_TELEMETRY.reset()
