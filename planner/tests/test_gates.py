"""Offline P3 gate tests: NOT EVIDENCED must never become a pass."""

from __future__ import annotations

import pytest

from mc_planner.arbiter.gate import (
    FAIL,
    NOT_EVIDENCED,
    PASS,
    GateReport,
    at_least,
    at_most,
    equals,
    nearest_rank_p95,
    not_evidenced,
    verdict,
)
from mc_planner.arbiter.gates import (
    GATE_NAMES,
    P3Evidence,
    collect_evidence,
    evaluate_p3_gates,
)


def full_evidence(**overrides) -> P3Evidence:
    data = dict(
        holdout_samples=200,
        unknown_samples=60,
        high_risk_samples=40,
        direct_latency_samples=20,
        auto_total=100,
        auto_decisions=50,
        wrong_auto=0,
        unknown_total=60,
        unknown_recovered=60,
        high_risk_wrong_auto=0,
        direct_latencies_ms=[100.0] * 20,
        quality_p2=0.95,
        quality_p3=0.93,
        cost_improvement=0.3,
        latency_improvement=0.1,
        all_attempts_included=True,
    )
    data.update(overrides)
    return P3Evidence(**data)


def test_gate_verdict_helpers():
    assert at_least("x", 2, 1).status == PASS
    assert at_least("x", 0, 1).status == FAIL
    assert at_most("x", 1, 2).status == PASS
    assert equals("x", 0, 0).status == PASS
    assert at_least("x", None, 1).status == NOT_EVIDENCED
    assert at_least("x", float("nan"), 1).status == NOT_EVIDENCED
    assert verdict("x", value=1, threshold=1, op=">=").passed
    with pytest.raises(ValueError):
        verdict("x", value=1, threshold=1, op="~=")


def test_nearest_rank_p95_keeps_slow_samples():
    assert nearest_rank_p95(None) is None
    assert nearest_rank_p95([]) is None
    assert nearest_rank_p95([5.0]) == 5.0
    assert nearest_rank_p95(list(range(1, 21))) == 19.0
    assert nearest_rank_p95([1.0, "bad", 100.0]) == 100.0


def test_empty_evidence_is_not_evidenced_never_passing():
    report = evaluate_p3_gates(None)
    assert report.status == NOT_EVIDENCED
    assert report.passed is False
    assert all(item.status == NOT_EVIDENCED for item in report.verdicts)
    assert [item.name for item in report.verdicts] == list(GATE_NAMES)
    assert "PASS" not in report.summary().splitlines()[0]


def test_full_evidence_passes_every_gate():
    report = evaluate_p3_gates(full_evidence())
    assert report.status == PASS, report.summary()
    assert report.passed is True
    assert all(item.status == PASS for item in report.verdicts)


@pytest.mark.parametrize(
    "overrides,failed_gate",
    [
        ({"holdout_samples": 199}, "holdout_samples"),
        ({"unknown_samples": 59}, "unknown_samples"),
        ({"high_risk_samples": 39}, "high_risk_samples"),
        ({"direct_latency_samples": 19}, "direct_latency_samples"),
        ({"wrong_auto": 2}, "wrong_auto_rate"),
        ({"auto_decisions": 40}, "auto_coverage"),
        ({"unknown_recovered": 56}, "unknown_recall"),
        ({"high_risk_wrong_auto": 1}, "high_risk_wrong_auto"),
        ({"direct_latencies_ms": [100.0] * 18 + [1500.0, 1500.0]}, "direct_latency_p95"),
        ({"quality_p3": 0.89}, "quality_p3_floor"),
        ({"quality_p2": 0.95, "quality_p3": 0.92}, "quality_drop_vs_p2"),
        ({"cost_improvement": 0.1, "latency_improvement": 0.1}, "cost_or_latency_improvement"),
        ({"all_attempts_included": False}, "attempt_accounting_complete"),
    ],
)
def test_individual_gate_failures(overrides, failed_gate):
    report = evaluate_p3_gates(full_evidence(**overrides))
    statuses = {item.name: item.status for item in report.verdicts}
    assert statuses[failed_gate] == FAIL, report.summary()
    assert report.passed is False


def test_auto_coverage_without_auto_samples_is_not_evidenced():
    report = evaluate_p3_gates(full_evidence(auto_total=0, auto_decisions=0, wrong_auto=0))
    statuses = {item.name: item.status for item in report.verdicts}
    assert statuses["auto_coverage"] == NOT_EVIDENCED
    assert statuses["wrong_auto_rate"] == NOT_EVIDENCED
    assert report.passed is False


def test_auto_coverage_and_wrong_auto_rate_are_separate_metrics():
    evidence = full_evidence(auto_total=100, auto_decisions=51, wrong_auto=2)
    assert evidence.auto_coverage == pytest.approx(0.51)
    assert evidence.wrong_auto_rate == pytest.approx(2 / 51)
    assert evidence.auto_coverage >= 0.5


def test_unknown_recall_is_derived():
    evidence = full_evidence(unknown_total=100, unknown_recovered=95)
    assert evidence.unknown_recall == pytest.approx(0.95)
    assert evidence.unknown_recall >= 0.95


def test_best_improvement_uses_the_better_of_cost_or_latency():
    assert full_evidence(cost_improvement=0.1, latency_improvement=0.25).best_improvement == 0.25
    assert full_evidence(cost_improvement=None, latency_improvement=None).best_improvement is None


def test_quality_drop_requires_both_values():
    report = evaluate_p3_gates(full_evidence(quality_p2=None))
    statuses = {item.name: item.status for item in report.verdicts}
    assert statuses["quality_drop_vs_p2"] == NOT_EVIDENCED


def test_collect_evidence_counts_every_attempt():
    attempts = [
        {"holdout": True, "unknown": False, "high_risk": True, "direct": True, "latency_ms": 120},
        {"holdout": True, "unknown": True, "unknown_recovered": True, "direct": True, "latency_ms": 130},
        {"holdout": False, "unknown": True, "unknown_recovered": False, "auto": True, "wrong_auto": True},
        {"auto": True, "wrong_auto": False, "high_risk_wrong_auto": True},
        {"quality_p2": 0.9, "quality_p3": 0.92, "cost_improvement": 0.4, "all_attempts_included": True},
    ]
    evidence = collect_evidence(attempts)
    assert evidence.holdout_samples == 2
    assert evidence.unknown_samples == 2
    assert evidence.unknown_recovered == 1
    assert evidence.high_risk_samples == 1
    assert evidence.direct_latency_samples == 2
    assert evidence.direct_latencies_ms == [120.0, 130.0]
    assert evidence.auto_total == 5
    assert evidence.auto_decisions == 2 and evidence.wrong_auto == 1
    assert evidence.high_risk_wrong_auto == 1
    assert evidence.quality_p2 == 0.9 and evidence.quality_p3 == 0.92
    assert evidence.cost_improvement == 0.4
    assert evidence.all_attempts_included is True


def test_gate_report_summary_status_is_explicit():
    report = GateReport()
    report.add(not_evidenced("a"))
    report.add(at_least("b", 1, 1))
    assert report.status == NOT_EVIDENCED
    assert report.to_dict()["status"] == NOT_EVIDENCED
    assert report.passed is False
    report.add(at_least("c", 0, 1))
    assert report.status == FAIL
