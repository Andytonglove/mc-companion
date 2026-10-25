"""One-shot partial-collect recovery construction (spec 6.4)."""

from __future__ import annotations

from types import SimpleNamespace

from mc_planner.arbiter.recovery import build_recovery_payload
from mc_planner.goals import parse_goal, verify_goal


def _result(**overrides):
    base = dict(
        status="failed",
        effect_state="known",
        retry_safe=True,
        metrics={"collected": 2},
        data={"kind": "collect", "item": "oak_log", "collected": 2, "requested": 5},
        reason="partial",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _step(**overrides):
    base = dict(
        task_id="plan-a-s0",
        skill_id="collect_blocks",
        params={"block": "oak_log", "count": 5},
        original_params=None,
        status="failed",
        timeout_ms=None,
        result=_result(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _tail(**overrides):
    base = dict(
        task_id="plan-a-s1",
        skill_id="inventory",
        params={"item": "oak_log"},
        original_params=None,
        status="cancelled",
        timeout_ms=None,
        result=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _payload():
    return {
        "schemaVersion": "1",
        "sessionId": "s-1",
        "intentRevision": 4,
        "commandId": 9,
        "requestId": "request-abc",
        "planId": "plan-abc",
        "steps": [
            {"taskId": "plan-a-s0", "skillId": "collect_blocks", "params": {"block": "oak_log", "count": 5}},
            {"taskId": "plan-a-s1", "skillId": "inventory", "params": {"item": "oak_log"}},
        ],
    }


def _status(steps):
    return SimpleNamespace(status="failed", steps=steps)


def test_partial_collect_builds_a_single_recovery_plan():
    plan = build_recovery_payload(_payload(), _status([_step(), _tail()]), now_ms=1_000)
    assert plan is not None
    payload = plan.payload
    assert payload["requestId"] == "request-abc-recovery"
    assert payload["planId"] == "plan-abc-recovery"
    assert payload["rootFailureId"] == "plan-a-s0"
    assert payload["recoveryAttempt"] == 1
    assert payload["commandId"] == 9
    assert payload["sessionId"] == "s-1"
    assert payload["steps"][0]["skillId"] == "collect_blocks"
    assert payload["steps"][0]["params"] == {"block": "oak_log", "count": 3}
    assert payload["steps"][1]["skillId"] == "inventory"
    assert payload["steps"][1]["params"] == {"item": "oak_log"}
    assert payload["steps"][1]["taskId"] == "plan-abc-recovery-s1"
    assert plan.collected == 2 and plan.requested == 5 and plan.remaining == 3
    assert plan.prior_evidence == {"oak_log": 2}
    assert payload["expiresAt"] == 16_000


def test_unknown_effect_retry_unsafe_or_unstarted_tail_rules():
    # unknown effect: no automatic recovery
    assert build_recovery_payload(_payload(), _status([_step(result=_result(effect_state="unknown")), _tail()]), now_ms=0) is None
    # retrySafe=false: never retry
    assert build_recovery_payload(_payload(), _status([_step(result=_result(retry_safe=False)), _tail()]), now_ms=0) is None
    # nothing collected / everything collected
    assert build_recovery_payload(_payload(), _status([_step(result=_result(metrics={"collected": 0}, data={"kind": "collect", "collected": 0})), _tail()]), now_ms=0) is None
    assert build_recovery_payload(_payload(), _status([_step(result=_result(metrics={"collected": 5}, data={"kind": "collect", "collected": 5})), _tail()]), now_ms=0) is None
    # a tail step that already produced a result is not "untouched"
    assert build_recovery_payload(
        _payload(),
        _status([_step(), _tail(status="success", result=SimpleNamespace(status="success"))]),
        now_ms=0,
    ) is None


def test_recovery_is_not_built_for_other_skills_or_too_many_steps():
    other = _step(skill_id="mine_blocks")
    assert build_recovery_payload(_payload(), _status([other, _tail()]), now_ms=0) is None
    payload = _payload()
    payload["steps"].append({"taskId": "plan-a-s2", "skillId": "inventory", "params": {}})
    payload["steps"].append({"taskId": "plan-a-s3", "skillId": "inventory", "params": {}})
    status = _status([_step(), _tail(), _tail(task_id="plan-a-s2"), _tail(task_id="plan-a-s3")])
    # 1 recovery step + 3 tail steps = 4, allowed; one more would exceed the cap
    assert build_recovery_payload(payload, status, now_ms=0) is not None
    payload["steps"].append({"taskId": "plan-a-s4", "skillId": "inventory", "params": {}})
    status = _status([_step(), _tail(), _tail(task_id="plan-a-s2"), _tail(task_id="plan-a-s3"), _tail(task_id="plan-a-s4")])
    assert build_recovery_payload(payload, status, now_ms=0) is None


def test_cumulative_evidence_counts_the_original_partial_against_the_goal():
    goal = parse_goal("收集三块橡木原木")
    recovery_status = {
        "status": "done",
        "steps": [
            {
                "taskId": "plan-abc-recovery-s0",
                "skillId": "collect_blocks",
                "params": {"block": "oak_log", "count": 2},
                "status": "success",
                "result": {
                    "taskId": "plan-abc-recovery-s0",
                    "skillId": "collect_blocks",
                    "status": "success",
                    "durationMs": 10,
                    "effectState": "known",
                    "metrics": {"collected": 2},
                    "data": {"kind": "collect", "item": "oak_log", "collected": 2},
                },
            }
        ],
    }
    without_prior = verify_goal(goal, recovery_status)
    assert without_prior.complete is False
    with_prior = verify_goal(goal, recovery_status, prior={"oak_log": 1})
    assert with_prior.complete is True
