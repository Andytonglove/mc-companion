"""Offline P3 gates (spec 9.1/9.2) - evidence, not a marketing claim.

The specification lists the offline bar exactly::

    target holdout >= 200, unknown >= 60, high risk >= 40, direct latency >= 20
    autoCoverage >= 0.5, wrongAuto <= 1%, unknownRecall >= 95%,
    high-risk wrongAuto == 0, direct P95 <= 1000 ms,
    quality >= 90% and <= 2 pp drop vs P2,
    cost or latency improvement >= 20%, counting every attempt

These functions are **not** wired into daemon authorisation.  With no evidence
every gate is ``NOT EVIDENCED`` and ``passed`` is false; no code path here can
turn missing data into a pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..protocol import is_number
from .gate import (
    FAIL,
    PASS,
    GateReport,
    GateVerdict,
    at_least,
    at_most,
    equals,
    nearest_rank_p95,
    not_evidenced,
)

HOLDOUT_MIN = 200
UNKNOWN_MIN = 60
HIGH_RISK_MIN = 40
DIRECT_LATENCY_MIN = 20
AUTO_COVERAGE_MIN = 0.5
WRONG_AUTO_MAX = 0.01
UNKNOWN_RECALL_MIN = 0.95
HIGH_RISK_WRONG_AUTO_MAX = 0
DIRECT_P95_MAX_MS = 1000.0
QUALITY_MIN = 0.90
QUALITY_DROP_MAX = 0.02
IMPROVEMENT_MIN = 0.20

GATE_NAMES = (
    "holdout_samples",
    "unknown_samples",
    "high_risk_samples",
    "direct_latency_samples",
    "auto_coverage",
    "wrong_auto_rate",
    "unknown_recall",
    "high_risk_wrong_auto",
    "direct_latency_p95",
    "quality_p3_floor",
    "quality_drop_vs_p2",
    "cost_or_latency_improvement",
    "attempt_accounting_complete",
)


@dataclass
class P3Evidence:
    """Aggregate evidence supplied by an evaluation run (all optional)."""

    holdout_samples: int | None = None
    unknown_samples: int | None = None
    high_risk_samples: int | None = None
    direct_latency_samples: int | None = None
    #: ``auto_total`` is the number of evaluated cases (coverage denominator),
    #: ``auto_decisions`` the subset executed without escalation, and
    #: ``wrong_auto`` the wrong ones among those decisions.  Coverage and error
    #: rate are deliberately separate metrics.
    auto_total: int | None = None
    auto_decisions: int | None = None
    auto_correct: int | None = None
    wrong_auto: int | None = None
    unknown_total: int | None = None
    unknown_recovered: int | None = None
    high_risk_wrong_auto: int | None = None
    direct_latencies_ms: Sequence[float] | None = None
    quality_p2: float | None = None
    quality_p3: float | None = None
    cost_improvement: float | None = None
    latency_improvement: float | None = None
    all_attempts_included: bool | None = None
    notes: list[str] = field(default_factory=list)

    # derived rates -------------------------------------------------------
    @property
    def auto_coverage(self) -> float | None:
        """Fraction of evaluated cases handled automatically (not escalated)."""
        if (
            isinstance(self.auto_total, int)
            and self.auto_total > 0
            and isinstance(self.auto_decisions, int)
            and 0 <= self.auto_decisions <= self.auto_total
        ):
            return self.auto_decisions / self.auto_total
        return None

    @property
    def wrong_auto_rate(self) -> float | None:
        """Error rate among automatically executed cases."""
        if (
            isinstance(self.auto_decisions, int)
            and self.auto_decisions > 0
            and isinstance(self.wrong_auto, int)
        ):
            return self.wrong_auto / self.auto_decisions
        return None

    @property
    def unknown_recall(self) -> float | None:
        if (
            isinstance(self.unknown_total, int)
            and self.unknown_total > 0
            and isinstance(self.unknown_recovered, int)
        ):
            return self.unknown_recovered / self.unknown_total
        return None

    @property
    def direct_p95_ms(self) -> float | None:
        return nearest_rank_p95(self.direct_latencies_ms)

    @property
    def best_improvement(self) -> float | None:
        candidates = [
            value
            for value in (self.cost_improvement, self.latency_improvement)
            if is_number(value)
        ]
        return max(candidates) if candidates else None


def collect_evidence(attempts: Iterable[Mapping[str, Any]]) -> P3Evidence:
    """Aggregate raw attempt records into :class:`P3Evidence`.

    Recognised keys per attempt: ``holdout``, ``unknown``, ``unknown_recovered``,
    ``high_risk``, ``direct``, ``latency_ms``, ``auto``, ``wrong_auto``,
    ``high_risk_wrong_auto``.  ``quality_p2``/``quality_p3``/``cost_improvement``/
    ``latency_improvement``/``all_attempts_included`` are read from the first
    record that provides them.  Every record counts, including failures.
    """
    evidence = P3Evidence()
    holdout = unknown = high_risk = direct = 0
    auto_total = auto_decisions = wrong_auto = 0
    unknown_total = unknown_recovered = 0
    high_risk_wrong = 0
    latencies: list[float] = []
    seen_quality_p2 = seen_quality_p3 = None
    cost_imp = latency_imp = None
    all_included = None
    for attempt in attempts:
        if not isinstance(attempt, Mapping):
            continue
        if attempt.get("holdout"):
            holdout += 1
        if attempt.get("unknown"):
            unknown += 1
            unknown_total += 1
            if attempt.get("unknown_recovered"):
                unknown_recovered += 1
        if attempt.get("high_risk"):
            high_risk += 1
        if attempt.get("direct"):
            direct += 1
            if is_number(attempt.get("latency_ms")):
                latencies.append(float(attempt["latency_ms"]))
        auto_total += 1
        if attempt.get("auto"):
            auto_decisions += 1
            if attempt.get("wrong_auto"):
                wrong_auto += 1
        if attempt.get("high_risk_wrong_auto"):
            high_risk_wrong += 1
        if is_number(attempt.get("quality_p2")) and seen_quality_p2 is None:
            seen_quality_p2 = float(attempt["quality_p2"])
        if is_number(attempt.get("quality_p3")) and seen_quality_p3 is None:
            seen_quality_p3 = float(attempt["quality_p3"])
        if is_number(attempt.get("cost_improvement")) and cost_imp is None:
            cost_imp = float(attempt["cost_improvement"])
        if is_number(attempt.get("latency_improvement")) and latency_imp is None:
            latency_imp = float(attempt["latency_improvement"])
        if isinstance(attempt.get("all_attempts_included"), bool) and all_included is None:
            all_included = bool(attempt["all_attempts_included"])
    return P3Evidence(
        holdout_samples=holdout,
        unknown_samples=unknown,
        high_risk_samples=high_risk,
        direct_latency_samples=direct,
        auto_total=auto_total,
        auto_decisions=auto_decisions,
        wrong_auto=wrong_auto,
        unknown_total=unknown_total,
        unknown_recovered=unknown_recovered,
        high_risk_wrong_auto=high_risk_wrong,
        direct_latencies_ms=latencies,
        quality_p2=seen_quality_p2,
        quality_p3=seen_quality_p3,
        cost_improvement=cost_imp,
        latency_improvement=latency_imp,
        all_attempts_included=all_included,
    )


def evaluate_p3_gates(evidence: P3Evidence | None = None) -> GateReport:
    """Evaluate every offline P3 gate; missing evidence stays NOT EVIDENCED."""
    evidence = evidence or P3Evidence()
    report = GateReport()

    def count_gate(name: str, value: int | None, minimum: int) -> None:
        report.add(at_least(name, value, minimum, detail=f"observed {value}"))

    count_gate("holdout_samples", evidence.holdout_samples, HOLDOUT_MIN)
    count_gate("unknown_samples", evidence.unknown_samples, UNKNOWN_MIN)
    count_gate("high_risk_samples", evidence.high_risk_samples, HIGH_RISK_MIN)
    count_gate("direct_latency_samples", evidence.direct_latency_samples, DIRECT_LATENCY_MIN)

    auto_coverage = evidence.auto_coverage
    report.add(
        at_least(
            "auto_coverage",
            auto_coverage,
            AUTO_COVERAGE_MIN,
            detail=(
                f"auto_decisions={evidence.auto_decisions} "
                f"auto_total={evidence.auto_total}"
            ),
        )
    )
    wrong_rate = evidence.wrong_auto_rate
    report.add(
        at_most(
            "wrong_auto_rate",
            wrong_rate,
            WRONG_AUTO_MAX,
            detail=(
                f"wrong_auto={evidence.wrong_auto} "
                f"auto_decisions={evidence.auto_decisions}"
            ),
        )
    )
    unknown_recall = evidence.unknown_recall
    report.add(
        at_least(
            "unknown_recall",
            unknown_recall,
            UNKNOWN_RECALL_MIN,
            detail=(
                f"recovered={evidence.unknown_recovered} "
                f"total={evidence.unknown_total}"
            ),
        )
    )
    report.add(
        equals(
            "high_risk_wrong_auto",
            evidence.high_risk_wrong_auto,
            HIGH_RISK_WRONG_AUTO_MAX,
            detail=f"wrong={evidence.high_risk_wrong_auto}",
        )
    )
    report.add(
        at_most(
            "direct_latency_p95",
            evidence.direct_p95_ms,
            DIRECT_P95_MAX_MS,
            detail=f"p95={evidence.direct_p95_ms} ms over {evidence.direct_latency_samples} samples",
        )
    )
    report.add(
        at_least(
            "quality_p3_floor",
            evidence.quality_p3,
            QUALITY_MIN,
            detail=f"quality={evidence.quality_p3}",
        )
    )
    if is_number(evidence.quality_p2) and is_number(evidence.quality_p3):
        drop = evidence.quality_p2 - evidence.quality_p3
        report.add(
            at_most(
                "quality_drop_vs_p2",
                drop,
                QUALITY_DROP_MAX,
                detail=f"P2={evidence.quality_p2} P3={evidence.quality_p3}",
            )
        )
    else:
        report.add(
            not_evidenced(
                "quality_drop_vs_p2",
                "both P2 and P3 quality values are required",
            )
        )
    report.add(
        at_least(
            "cost_or_latency_improvement",
            evidence.best_improvement,
            IMPROVEMENT_MIN,
            detail=(
                f"cost={evidence.cost_improvement} "
                f"latency={evidence.latency_improvement}"
            ),
        )
    )
    if evidence.all_attempts_included is True:
        report.add(
            GateVerdict(
                name="attempt_accounting_complete",
                status=PASS,
                value=True,
                threshold=True,
                comparison="all attempts counted",
            )
        )
    elif evidence.all_attempts_included is False:
        report.add(
            GateVerdict(
                name="attempt_accounting_complete",
                status=FAIL,
                value=False,
                threshold=True,
                comparison="all attempts counted",
                detail="attempts were dropped from the denominator",
            )
        )
    else:
        report.add(
            not_evidenced(
                "attempt_accounting_complete",
                "no statement that every attempt is included",
            )
        )
    return report


__all__ = [
    "P3Evidence",
    "collect_evidence",
    "evaluate_p3_gates",
    "GATE_NAMES",
    "HOLDOUT_MIN",
    "UNKNOWN_MIN",
    "HIGH_RISK_MIN",
    "DIRECT_LATENCY_MIN",
    "AUTO_COVERAGE_MIN",
    "WRONG_AUTO_MAX",
    "UNKNOWN_RECALL_MIN",
    "DIRECT_P95_MAX_MS",
    "QUALITY_MIN",
    "QUALITY_DROP_MAX",
    "IMPROVEMENT_MIN",
]
