"""Quick-action lane: deterministic goal -> candidate -> judge -> plan."""

from __future__ import annotations

import asyncio
import time

from mc_planner.arbiter.candidates import OTHER
from mc_planner.arbiter.judge import JudgeVerdict
from mc_planner.arbiter.quick import quick_binding
from mc_planner.arbiter.runner import AdmissionBudget
from mc_planner.goals import parse_goal
from mc_planner.protocol import identity_for

from helpers import FakeBridge, make_command
from test_coordinator import make_coordinator


def test_single_target_goals_bind_to_one_skill():
    assert quick_binding(parse_goal("做个木剑")) == {
        "craft_item": {"item": "wooden_sword", "count": 1}
    }
    assert quick_binding(parse_goal("把工作台放下")) == {
        "place_block": {"block": "crafting_table", "near": "host", "distance": 2}
    }
    assert quick_binding(parse_goal("把木斧丢地上")) == {
        "drop_item": {"item": "wooden_axe", "count": 1}
    }
    assert quick_binding(parse_goal("看看背包")) == {"inventory": {}}


def test_ambiguous_goals_stay_with_the_llm():
    assert quick_binding(parse_goal("做个木斧然后扔地上")) is None
    assert quick_binding(parse_goal("杀头猪做成猪排")) is None
    assert quick_binding(parse_goal("随便说点什么")) is None


class SpyPlanner:
    def __init__(self):
        self.calls = 0

    def plan(self, **kwargs):
        self.calls += 1
        raise AssertionError("quick lane must not call the LLM planner")


class QuickJudge:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []
        self.last_attempts = 1

    def decide(self, **kwargs):
        self.calls.append(kwargs)
        return self.verdict

    def close(self) -> None:
        pass


def quick_verdict(choice="collect_blocks", score=0.9):
    return JudgeVerdict(
        choice=choice,
        confidence=score,
        score=score,
        probabilities={choice: score, OTHER: 1 - score},
        source="typed",
        calibrated=False,
        mode="shadow",
        escalated=True,
        auto=False,
        attempts=1,
    )


def run_quick(tmp_path, text, verdict, *, quick_judge=False):
    bridge = FakeBridge(commands=[make_command(1, kind="control", text=text)])
    planner = SpyPlanner()
    judge = QuickJudge(verdict)
    coordinator = make_coordinator(
        bridge,
        tmp_path,
        planner=planner,
        judge=judge,
        quick_actions=True,
        quick_judge=quick_judge,
    )
    record = {"text": text}
    outcome = asyncio.run(
        coordinator._quick_action(
            record=record,
            identity=identity_for("s-fake", 1, 1),
            goal=parse_goal(text),
            summary="summary",
            deadline=time.monotonic() + 30,
            expires_at_ms=int(time.time() * 1000) + 10_000,
            admissions=AdmissionBudget(used=0),
        )
    )
    return outcome, record, planner, judge


def test_quick_lane_builds_the_plan_without_any_model_call(tmp_path):
    outcome, record, planner, judge = run_quick(tmp_path, "采集4个橡木原木", quick_verdict())
    assert planner.calls == 0
    assert judge.calls == []
    assert outcome is not None and outcome.kind == "plan"
    step = outcome.payload["steps"][0]
    assert step["skillId"] == "collect_blocks"
    assert step["params"]["count"] == 4
    assert record["quick"]["choice"] == "collect_blocks"
    assert record["quick"]["mode"] == "direct"


def test_judge_mode_low_score_falls_back_to_the_llm(tmp_path):
    outcome, record, planner, judge = run_quick(
        tmp_path, "采集4个橡木原木", quick_verdict(score=0.2), quick_judge=True
    )
    assert outcome is None
    assert planner.calls == 0
    assert len(judge.calls) == 1
    assert record["quick"]["score"] == 0.2
    assert record["quick"]["mode"] == "judge"
