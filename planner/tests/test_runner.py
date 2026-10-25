"""PlanningRunner tests: judge/L3 admissions, validation and coverage gating."""

from __future__ import annotations

import time

import pytest

from mc_planner.arbiter.candidates import CandidateSet, parse_candidates
from mc_planner.arbiter.judge import JudgeConfig, JudgeService, JudgeVerdict
from mc_planner.arbiter.runner import (
    MAX_MODEL_ADMISSIONS,
    AdmissionBudget,
    CancelToken,
    PlanningRunner,
)
from mc_planner.planner import ParsedPlanStep, PlannerResult
from mc_planner.protocol import Identity, identity_for

FUTURE = time.monotonic() + 60
IDENTITY = identity_for("s-1", 4, 2)


class FakePlanner:
    def __init__(self, *, steps=None, ok=True, error_code=None, attempts=1):
        self.steps = steps if steps is not None else []
        self.ok = ok
        self.error_code = error_code
        self.attempts = attempts
        self.calls = []

    def plan(self, **kwargs):
        self.calls.append(kwargs)
        if not self.ok:
            return PlannerResult(
                ok=False, error_code=self.error_code or "model_error", error="boom", attempts=self.attempts
            )
        return PlannerResult(ok=True, steps=list(self.steps), attempts=self.attempts)


class FakeJudge:
    def __init__(self, verdict=None):
        self.verdict = verdict
        self.calls = []

    def decide(self, **kwargs):
        self.calls.append(kwargs)
        return self.verdict


def collect_step(count=4):
    return ParsedPlanStep(
        skill_id="collect_blocks", params={"block": "oak_log", "count": count}, reason="采集"
    )


def judge_verdict(choice="collect_blocks", auto=False, attempts=1):
    return JudgeVerdict(
        choice=choice,
        confidence=0.9,
        score=0.9,
        probabilities={choice: 0.9, "other": 0.1},
        source="self_report",
        calibrated=False,
        mode="auto" if auto else "shadow",
        escalated=not auto,
        auto=auto,
        attempts=attempts,
    )


def runner(planner, judge=None):
    return PlanningRunner(planner=planner, judge=judge, clock=time.monotonic)


def plan_kwargs(**overrides):
    data = dict(
        identity=IDENTITY,
        request_text="采集4个橡木原木",
        summary="summary",
        skills=None,
        deadline=FUTURE,
        expires_at_ms=int(FUTURE * 1000),
    )
    data.update(overrides)
    return data


def test_successful_plan_has_stable_task_ids_and_expires_at():
    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner).plan(**plan_kwargs())
    assert outcome.kind == "plan"
    assert outcome.payload["planId"] == IDENTITY.plan_id
    assert outcome.payload["requestId"] == IDENTITY.request_id
    assert outcome.payload["commandId"] == 4
    assert outcome.payload["steps"][0]["taskId"] == IDENTITY.plan_id + "-s0"
    assert outcome.payload["expiresAt"] == int(FUTURE * 1000)
    assert outcome.coverage.covered


def test_coverage_failure_blocks_submission():
    planner = FakePlanner(steps=[collect_step(count=3)])
    outcome = runner(planner).plan(**plan_kwargs())
    assert outcome.kind == "failed" and outcome.payload is None
    assert outcome.reason == "coverage"
    assert "未覆盖" in (outcome.feedback or "")


def test_invalid_plan_fails_the_full_precheck():
    bad = ParsedPlanStep(skill_id="inventory", params={"bogus": 1})
    outcome = runner(FakePlanner(steps=[bad])).plan(**plan_kwargs())
    assert outcome.kind == "failed" and outcome.reason == "invalid_plan"


def test_empty_plan_is_no_plan_with_feedback():
    outcome = runner(FakePlanner(steps=[])).plan(**plan_kwargs())
    assert outcome.kind == "no_plan"
    assert outcome.feedback


def test_empty_plan_reports_unsupported_clauses():
    outcome = runner(FakePlanner(steps=[])).plan(
        **plan_kwargs(request_text="传送我到天上")
    )
    assert outcome.kind == "no_plan"
    assert "不支持" in (outcome.feedback or "")


@pytest.mark.parametrize(
    "code,needle",
    [
        ("budget", "预算"),
        ("auth", "认证"),
        ("deadline", "时限"),
        ("parse", "格式"),
        ("timeout", "超时"),
        ("offline", "规划失败"),
    ],
)
def test_planner_failures_produce_feedback(code, needle):
    outcome = runner(FakePlanner(ok=False, error_code=code)).plan(**plan_kwargs())
    assert outcome.kind == "failed"
    assert needle in (outcome.feedback or "")


def test_deadline_before_planning_skips_the_model():
    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner).plan(**plan_kwargs(deadline=time.monotonic() - 1))
    assert outcome.kind == "failed" and outcome.reason == "deadline_exceeded"
    assert planner.calls == []


def test_cancel_token_before_planning():
    planner = FakePlanner(steps=[collect_step()])
    token = CancelToken()
    token.set()
    outcome = runner(planner).plan(**plan_kwargs(cancel=token))
    assert outcome.kind == "cancelled"
    assert planner.calls == []


def test_admission_budget_is_two_and_shared_with_the_judge():
    judge = FakeJudge(judge_verdict())
    planner = FakePlanner(steps=[collect_step()])
    admission = AdmissionBudget()
    outcome = runner(planner, judge).plan(
        **plan_kwargs(admissions=admission, judge_candidates=parse_candidates({"candidates": []}))
    )
    assert outcome.kind == "plan"
    assert admission.used == 2  # judge consumed one, L3 consumed one
    assert planner.calls[0]["max_attempts"] == 1
    assert judge.calls[0]["max_attempts"] == 2


def test_exhausted_admissions_refuse_further_work():
    judge = FakeJudge(judge_verdict())
    planner = FakePlanner(steps=[collect_step()])
    admission = AdmissionBudget(used=MAX_MODEL_ADMISSIONS)
    outcome = runner(planner, judge).plan(
        **plan_kwargs(admissions=admission, judge_candidates=parse_candidates({"candidates": []}))
    )
    assert outcome.kind == "failed" and outcome.reason == "admissions_exhausted"
    assert planner.calls == [] and judge.calls == []


def test_judge_hint_is_passed_to_the_planner():
    judge = FakeJudge(judge_verdict())
    planner = FakePlanner(steps=[collect_step()])
    runner(planner, judge).plan(
        **plan_kwargs(judge_candidates=parse_candidates({"candidates": []}))
    )
    assert "judge choice=collect_blocks" in planner.calls[0]["hint"]


def test_judge_auto_uses_node_bound_params_without_an_l3_call():
    candidate_set = parse_candidates(
        {
            "candidates": [
                {"skillId": "collect_blocks", "params": {"block": "oak_log", "count": 4}}
            ]
        }
    )
    judge = FakeJudge(judge_verdict(auto=True))
    planner = FakePlanner(steps=[])
    outcome = runner(planner, judge).plan(
        **plan_kwargs(judge_candidates=candidate_set)
    )
    assert outcome.kind == "plan"
    assert planner.calls == []
    assert outcome.payload["steps"][0]["skillId"] == "collect_blocks"
    assert outcome.payload["steps"][0]["params"] == {"block": "oak_log", "count": 4}


def test_judge_auto_falls_back_to_l3_when_the_candidate_cannot_cover_the_goal():
    candidate_set = parse_candidates(
        {"candidates": [{"skillId": "follow", "params": {"distance": 3}}]}
    )
    judge = FakeJudge(judge_verdict(choice="follow", auto=True))
    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner, judge).plan(**plan_kwargs(judge_candidates=candidate_set))
    assert outcome.kind == "plan"
    assert len(planner.calls) == 1


def test_failed_judge_call_still_consumes_its_admissions():
    class FailedJudge:
        last_attempts = 2

        def decide(self, **kwargs):
            return None

    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner, FailedJudge()).plan(
        **plan_kwargs(judge_candidates=parse_candidates({"candidates": []}))
    )
    assert outcome.kind == "failed" and outcome.reason == "admissions_exhausted"
    assert planner.calls == []
    assert outcome.admissions.used == 2


def test_dry_judge_verdict_consumes_no_admission():
    dry = JudgeVerdict(
        choice="other",
        confidence=0.0,
        score=0.0,
        probabilities={"other": 1.0},
        source="dry_run",
        calibrated=False,
        mode="shadow",
        escalated=True,
        auto=False,
        attempts=0,
    )
    planner = FakePlanner(steps=[collect_step()])
    admission = AdmissionBudget()
    outcome = runner(planner, FakeJudge(dry)).plan(
        **plan_kwargs(admissions=admission, judge_candidates=parse_candidates({"candidates": []}))
    )
    assert outcome.kind == "plan"
    assert admission.used == 1  # only the L3 call
    assert planner.calls[0]["max_attempts"] == 2


def test_judge_none_or_missing_candidates_skips_the_judge():
    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner, None).plan(**plan_kwargs())
    assert outcome.kind == "plan"
    assert planner.calls[0]["max_attempts"] == 2


def test_plan_status_builder_creates_the_exact_wire_payload():
    planner = FakePlanner(steps=[collect_step()])
    outcome = runner(planner).plan(**plan_kwargs())
    payload = outcome.payload
    assert payload["schemaVersion"] == "1"
    assert payload["sessionId"] == "s-1"
    assert payload["intentRevision"] == 2
    assert payload["steps"][0]["skillId"] == "collect_blocks"
    # The payload is already validated by the same pre-check the coordinator uses.
    from mc_planner.protocol import validate_plan_request

    assert validate_plan_request(payload) == []


class SequencePlanner(FakePlanner):
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def plan(self, **kwargs):
        self.calls.append(kwargs)
        return self.results.pop(0)


def test_malformed_output_is_retried_once_with_a_hint():
    planner = SequencePlanner(
        [
            PlannerResult(ok=False, error_code="invalid_json", error="not json", attempts=1),
            PlannerResult(ok=True, steps=[collect_step()], attempts=1),
        ]
    )
    outcome = runner(planner).plan(**plan_kwargs())
    assert outcome.kind == "plan"
    assert len(planner.calls) == 2
    assert outcome.admissions.used == 2
    assert "不合法" in planner.calls[1]["hint"]


def test_coverage_gap_is_retried_once_and_can_still_succeed():
    planner = SequencePlanner(
        [
            PlannerResult(ok=True, steps=[collect_step(count=3)], attempts=1),
            PlannerResult(ok=True, steps=[collect_step(count=4)], attempts=1),
        ]
    )
    outcome = runner(planner).plan(**plan_kwargs())
    assert outcome.kind == "plan"
    assert len(planner.calls) == 2
    assert "没有覆盖目标" in planner.calls[1]["hint"]


def place_table_step():
    return ParsedPlanStep(
        skill_id="place_block",
        params={"block": "crafting_table", "near": "host", "distance": 2},
        reason="放置",
    )


def test_single_target_craft_falls_back_to_a_deterministic_step():
    planner = SequencePlanner(
        [
            PlannerResult(ok=True, steps=[place_table_step()], attempts=1),
            PlannerResult(ok=True, steps=[place_table_step()], attempts=1),
        ]
    )
    outcome = runner(planner).plan(**plan_kwargs(request_text="做个工作台"))
    assert outcome.kind == "plan", outcome.feedback
    assert outcome.payload["steps"][0]["skillId"] == "craft_item"
    assert outcome.payload["steps"][0]["params"] == {"item": "crafting_table", "count": 1}
