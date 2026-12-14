"""One-command planning workflow (judge -> L3 -> pre-check -> coverage).

The runner is deliberately synchronous and side-effect free: it calls the
model (which charges the shared budget), validates everything, and returns a
:class:`PlanningOutcome`.  It never touches the checkpoint or the bridge, so
cancelling the surrounding task can never leave a half-submitted plan behind.

Admissions: at most two model HTTP admissions per command, shared by the judge,
the L3 call and transport retries.  The caller passes the persisted
:class:`AdmissionBudget` so a restart can never refresh the allowance.

Known gap (spec 15.1): the single finite partial-collect recovery plan from
spec 6.4 is **not constructed here**.  The plan payload fields exist and are
validated, but the runner never invents a recovery plan from a failed step;
failed/unknown effects are reported to the player instead of being replayed.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..dialogue import sanitize_chat
from ..goals import (
    CoverageReport,
    GoalSpec,
    coverage,
    parse_goal,
    goal_for_prompt,
)
from ..planner import LlmPlanner, ParsedPlanStep, PlannerResult
from ..protocol import (
    Identity,
    PlanStep,
    is_int,
    validate_plan_request,
)
from .budget import BudgetLedger, InferenceLimiter  # noqa: F401  (typing re-export)
from .candidates import CandidateSet
from .judge import JudgeService, JudgeVerdict
from .plans import build_plan_payload

MAX_MODEL_ADMISSIONS = 2
FEEDBACK_MAX_CHARS = 200


@dataclass
class CancelToken:
    """Cross-thread cancellation flag; checked between planning stages."""

    _event: threading.Event = field(default_factory=threading.Event)
    #: Why the token fired: ``shutdown`` keeps the record resumable, while
    #: ``superseded``/``session`` mean the identity changed and must not resume.
    reason: str | None = None

    def set(self, reason: str | None = None) -> None:
        if reason is not None:
            self.reason = reason
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)


RETRYABLE_PLAN_ERRORS = frozenset(
    {"invalid_json", "parse", "not_array", "too_many_steps", "unknown_skill"}
)


def _malformed_plan_hint(result: PlannerResult) -> str:
    code = result.error_code or "parse"
    return (
        f"上一次输出不合法（{code}）。只输出 JSON 数组，数组元素是 "
        '{"skillId": "...", "params": {...}}，不要解释、不要 Markdown。'
    )


def _coverage_retry_hint(outcome: PlanningOutcome) -> str:
    missing = ""
    report = outcome.coverage
    if report is not None:
        try:
            missing = report.describe_missing()
        except Exception:
            missing = ""
    return (
        "上一份计划没有覆盖目标"
        + (f"（缺：{missing}）" if missing else "")
        + "。制作类目标必须用 craft_item 产出该物品，不能用 place_block 或 "
        "inventory 代替；重新输出完整的 JSON 计划。"
    )


def _goal_fallback_steps(goal: GoalSpec, plan_id: str) -> list[PlanStep] | None:
    """A plan fully determined by a single explicit goal target.

    Used only after the model failed to cover the goal (for example it plans
    ``place_block`` for "做个工作台"). The step invents nothing: the goal names
    the skill and every parameter.
    """
    if goal is None or len(goal.targets) != 1:
        return None
    target = goal.targets[0]
    if target.kind == "craft" and isinstance(target.item, str) and target.item != "planks":
        skill = "craft_item"
        params: dict[str, Any] = {"item": target.item, "count": target.count or 1}
    elif target.kind == "place" and target.item == "crafting_table":
        skill = "place_block"
        params = {"block": "crafting_table", "near": "host", "distance": 2}
    elif target.kind == "inventory":
        skill = "inventory"
        params = {}
    else:
        return None
    return [
        PlanStep(
            task_id=f"{plan_id}-s0",
            skill_id=skill,
            params=params,
            reason="goal fallback (deterministic single target)",
        )
    ]


@dataclass
class AdmissionBudget:
    """Persisted count of model HTTP admissions used by one command."""

    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, MAX_MODEL_ADMISSIONS - max(0, int(self.used)))

    def consume(self, count: int) -> None:
        if not is_int(count) or count < 0:
            count = 1
        self.used = min(MAX_MODEL_ADMISSIONS, max(0, int(self.used)) + count)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0


@dataclass
class PlanningOutcome:
    kind: str  # plan | no_plan | failed | cancelled | superseded
    payload: dict[str, Any] | None = None
    steps: list[PlanStep] = field(default_factory=list)
    reason: str = ""
    feedback: str | None = None
    goal_title: str | None = None
    has_more: bool = False
    next_hint: str | None = None
    goal: GoalSpec | None = None
    coverage: CoverageReport | None = None
    judge: JudgeVerdict | None = None
    planner: PlannerResult | None = None
    admissions: AdmissionBudget = field(default_factory=AdmissionBudget)

    @property
    def ok(self) -> bool:
        return self.kind == "plan"


def _feedback(text: str) -> str | None:
    if not text:
        return None
    cleaned = sanitize_chat(text)
    if cleaned is None:
        return None
    return cleaned[:FEEDBACK_MAX_CHARS]


def _steps_from_candidate(candidate: Any, plan_id: str) -> list[PlanStep] | None:
    skill_id = getattr(candidate, "skill_id", None)
    params = getattr(candidate, "params", {}) or {}
    if not isinstance(skill_id, str) or not skill_id or skill_id == "other":
        return None
    if not isinstance(params, Mapping):
        return None
    from ..protocol import SKILL_CATALOG

    if skill_id not in SKILL_CATALOG:
        return None
    return [
        PlanStep(
            task_id=f"{plan_id}-s0",
            skill_id=skill_id,
            params=dict(params),
            reason="judge auto selection (Node-bound params, unchanged)",
        )
    ]


class PlanningRunner:
    """Turn one claimed command into a validated plan or a clear failure."""

    def __init__(
        self,
        *,
        planner: LlmPlanner | Any,
        judge: JudgeService | None = None,
        clock=time.monotonic,
        log=None,
    ) -> None:
        self.planner = planner
        self.judge = judge
        self._clock = clock
        self._log = log or (lambda message: None)

    def plan(
        self,
        *,
        identity: Identity,
        request_text: str,
        summary: str,
        skills: Any = None,
        deadline: float,
        expires_at_ms: int,
        admissions: AdmissionBudget | None = None,
        cancel: CancelToken | None = None,
        judge_candidates: CandidateSet | None = None,
        dialogue_history: Sequence[Any] | None = None,
        continuation_hint: str | None = None,
        skip_coverage: bool = False,
    ) -> PlanningOutcome:
        admissions = admissions or AdmissionBudget()
        goal = parse_goal(request_text)

        if cancel is not None and cancel.is_set():
            return PlanningOutcome(kind="cancelled", reason="cancelled before planning", goal=goal)
        if self._clock() >= deadline:
            return PlanningOutcome(
                kind="failed",
                reason="deadline_exceeded",
                feedback=_feedback("请求已超过规划时限，未产生计划。"),
                goal=goal,
                admissions=admissions,
            )

        judge_verdict: JudgeVerdict | None = None
        hint: str | None = None
        if self.judge is not None and judge_candidates is not None:
            if admissions.remaining <= 0:
                return PlanningOutcome(
                    kind="failed",
                    reason="admissions_exhausted",
                    feedback=_feedback("本命令的模型调用额度已用完。"),
                    goal=goal,
                    admissions=admissions,
                )
            judge_verdict = self.judge.decide(
                candidates=judge_candidates,
                state_text=f"{summary}\n玩家请求：{request_text}\n目标：{goal_for_prompt(goal)}",
                deadline=deadline,
                max_attempts=admissions.remaining,
            )
            if judge_verdict is not None:
                admissions.consume(judge_verdict.attempts)
            else:
                # A failed judge call still consumed HTTP admissions; never
                # refund them to L3.
                admissions.consume(
                    max(1, int(getattr(self.judge, "last_attempts", 1) or 0))
                )
            if judge_verdict is not None:
                hint = (
                    f"judge choice={judge_verdict.choice} score={judge_verdict.score:.3f} "
                    f"source={judge_verdict.source}（只作提示，参数不得修改）"
                )
                if judge_verdict.auto and judge_candidates is not None:
                    auto_steps = _steps_from_candidate(
                        judge_candidates.get(judge_verdict.choice), identity.plan_id
                    )
                    if auto_steps:
                        auto_outcome = self._finish(
                            identity=identity,
                            goal=goal,
                            steps=auto_steps,
                            expires_at_ms=expires_at_ms,
                            admissions=admissions,
                            judge_verdict=judge_verdict,
                            planner_result=None,
                            deadline=deadline,
                        )
                        if auto_outcome.ok:
                            return auto_outcome
                        self._log("judge auto plan rejected by validation; falling back to L3")

        if cancel is not None and cancel.is_set():
            return PlanningOutcome(kind="cancelled", reason="cancelled before model call", goal=goal)
        if admissions.remaining <= 0:
            return PlanningOutcome(
                kind="failed",
                reason="admissions_exhausted",
                feedback=_feedback("本命令的模型调用额度已用完。"),
                goal=goal,
                judge=judge_verdict,
                admissions=admissions,
            )
        if self._clock() >= deadline:
            return PlanningOutcome(
                kind="failed",
                reason="deadline_exceeded",
                feedback=_feedback("请求已超过规划时限，未产生计划。"),
                goal=goal,
                judge=judge_verdict,
                admissions=admissions,
            )

        retry_hint = continuation_hint or hint
        if continuation_hint and hint:
            retry_hint = f"{continuation_hint}\n{hint}"
        outcome: PlanningOutcome | None = None
        # One corrective re-ask ("repair") is allowed even when the command's
        # two-admission budget was spent on the advisory judge plus the first
        # plan: it never loops, and it is still a single, bounded extra call.
        repair_left = 1
        for attempt in range(2):
            if self._clock() >= deadline:
                break
            if admissions.remaining <= 0 and repair_left <= 0:
                break
            plan_kwargs: dict[str, Any] = {
                "request_text": request_text,
                "summary": summary,
                "skills": skills,
                "deadline": deadline,
                "hint": retry_hint,
                "goal_text": goal_for_prompt(goal),
                "max_attempts": max(1, admissions.remaining),
            }
            if dialogue_history is not None and isinstance(self.planner, LlmPlanner):
                plan_kwargs["dialogue_history"] = dialogue_history
            planner_result: PlannerResult = self.planner.plan(**plan_kwargs)
            admissions.consume(
                max(1, planner_result.attempts) if planner_result.ok else planner_result.attempts
            )

            if cancel is not None and cancel.is_set():
                return PlanningOutcome(
                    kind="cancelled",
                    reason="cancelled during model call",
                    goal=goal,
                    judge=judge_verdict,
                    planner=planner_result,
                    admissions=admissions,
                )
            if not planner_result.ok:
                if (
                    attempt == 0
                    and repair_left > 0
                    and (planner_result.error_code or "") in RETRYABLE_PLAN_ERRORS
                ):
                    # One corrective re-ask for malformed output (never repair the
                    # text ourselves; the second answer still goes through the
                    # same strict parser).
                    repair_left -= 1
                    retry_hint = _malformed_plan_hint(planner_result)
                    self._log("planning output was malformed; retrying once with a hint")
                    continue
                return self._planner_failure(goal, planner_result, judge_verdict, admissions)
            if not planner_result.steps:
                feedback = goal.unsupported_text() or "这个请求不在我能执行的动作里，我先不做。"
                if goal.unresolved:
                    feedback += " 有未识别的部分：" + "；".join(goal.unresolved)
                return PlanningOutcome(
                    kind="no_plan",
                    reason="empty_plan",
                    feedback=_feedback(feedback),
                    goal=goal,
                    judge=judge_verdict,
                    planner=planner_result,
                    admissions=admissions,
                )
            steps = [
                step.to_plan_step(f"{identity.plan_id}-s{index}")
                for index, step in enumerate(planner_result.steps)
            ]
            outcome = self._finish(
                identity=identity,
                goal=goal,
                steps=steps,
                expires_at_ms=expires_at_ms,
                admissions=admissions,
                judge_verdict=judge_verdict,
                planner_result=planner_result,
                deadline=deadline,
                skip_coverage=skip_coverage or bool(getattr(planner_result, "has_more", False)),
            )
            if outcome.kind == "failed" and outcome.reason == "coverage":
                if attempt == 0 and repair_left > 0:
                    repair_left -= 1
                    retry_hint = _coverage_retry_hint(outcome)
                    self._log("plan did not cover the goal; retrying once with the gap")
                    continue
                fallback = _goal_fallback_steps(goal, identity.plan_id)
                if fallback is not None:
                    self._log("coverage miss twice; using the deterministic goal fallback")
                    outcome = self._finish(
                        identity=identity,
                        goal=goal,
                        steps=fallback,
                        expires_at_ms=expires_at_ms,
                        admissions=admissions,
                        judge_verdict=judge_verdict,
                        planner_result=planner_result,
                        deadline=deadline,
                    )
            return outcome
        return outcome or PlanningOutcome(
            kind="failed",
            reason="admissions_exhausted",
            feedback=_feedback("本命令的模型调用额度已用完。"),
            goal=goal,
            judge=judge_verdict,
            admissions=admissions,
        )

    def finish_plan(
        self,
        *,
        identity: Identity,
        goal: GoalSpec,
        steps: list[PlanStep],
        expires_at_ms: int,
        admissions: AdmissionBudget,
        judge_verdict: JudgeVerdict | None = None,
        planner_result: PlannerResult | None = None,
        deadline: float,
    ) -> PlanningOutcome:
        """Validate and coverage-gate an externally built plan (quick lane)."""
        return self._finish(
            identity=identity,
            goal=goal,
            steps=steps,
            expires_at_ms=expires_at_ms,
            admissions=admissions,
            judge_verdict=judge_verdict,
            planner_result=planner_result,
            deadline=deadline,
        )

    # -- validation ---------------------------------------------------------
    def _finish(
        self,
        *,
        identity: Identity,
        goal: GoalSpec,
        steps: list[PlanStep],
        expires_at_ms: int,
        admissions: AdmissionBudget,
        judge_verdict: JudgeVerdict | None,
        planner_result: PlannerResult | None,
        deadline: float,
        skip_coverage: bool = False,
    ) -> PlanningOutcome:
        if self._clock() >= deadline:
            return PlanningOutcome(
                kind="failed",
                reason="deadline_exceeded",
                feedback=_feedback("请求已超过规划时限，未提交计划。"),
                goal=goal,
                judge=judge_verdict,
                planner=planner_result,
                admissions=admissions,
            )
        payload = build_plan_payload(identity, steps, expires_at_ms=expires_at_ms)
        errors = validate_plan_request(payload)
        if errors:
            self._log(f"plan pre-check rejected: {errors[:3]}")
            return PlanningOutcome(
                kind="failed",
                reason="invalid_plan",
                feedback=_feedback("生成的计划未通过校验，已整份放弃。"),
                goal=goal,
                judge=judge_verdict,
                planner=planner_result,
                admissions=admissions,
            )
        report = coverage(goal, steps)
        if not skip_coverage and not report.submittable:
            parts = [report.describe_missing()]
            if goal.unsupported:
                parts.append(goal.unsupported_text() or "")
            if goal.unresolved:
                parts.append("未识别部分：" + "；".join(goal.unresolved))
            return PlanningOutcome(
                kind="failed",
                reason="coverage",
                feedback=_feedback("；".join(part for part in parts if part)),
                steps=steps,
                goal=goal,
                coverage=report,
                judge=judge_verdict,
                planner=planner_result,
                admissions=admissions,
            )
        return PlanningOutcome(
            kind="plan",
            payload=payload,
            steps=steps,
            reason="planned",
            goal_title=getattr(planner_result, "goal_title", None) if planner_result is not None else None,
            has_more=bool(getattr(planner_result, "has_more", False)) if planner_result is not None else False,
            next_hint=getattr(planner_result, "next_hint", None) if planner_result is not None else None,
            goal=goal,
            coverage=report,
            judge=judge_verdict,
            planner=planner_result,
            admissions=admissions,
        )

    def _planner_failure(
        self,
        goal: GoalSpec,
        planner_result: PlannerResult,
        judge_verdict: JudgeVerdict | None,
        admissions: AdmissionBudget,
    ) -> PlanningOutcome:
        code = planner_result.error_code or "model_error"
        messages = {
            "auth": "模型认证失败，请检查本机配置。",
            "budget": "模型预算不足，暂时不能规划。",
            "deadline": "请求已超过规划时限，未产生计划。",
            "timeout": "模型响应超时，未产生计划。",
            "parse": "模型返回的计划格式不合法，已整份拒绝。",
            "invalid_json": "模型返回的计划不是严格 JSON，已整份拒绝。",
            "too_many_steps": "模型返回超过四步，已整份拒绝。",
            "unknown_skill": "模型返回了未知技能，已整份拒绝。",
            "not_array": "模型没有返回 JSON 数组，已整份拒绝。",
        }
        feedback = messages.get(code, "规划失败，未产生计划。")
        return PlanningOutcome(
            kind="failed",
            reason=code,
            feedback=_feedback(feedback),
            goal=goal,
            judge=judge_verdict,
            planner=planner_result,
            admissions=admissions,
        )


__all__ = [
    "MAX_MODEL_ADMISSIONS",
    "CancelToken",
    "AdmissionBudget",
    "PlanningOutcome",
    "PlanningRunner",
]
