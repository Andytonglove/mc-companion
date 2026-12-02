"""Coordinator tests: claim/plan/monitor/outbox against the fake bridge."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from mc_planner.arbiter.budget import BudgetLedger, PriceTable
from mc_planner.arbiter.checkpoint import CheckpointLocked, CheckpointStore
from mc_planner.arbiter.plans import build_plan_payload
from mc_planner.arbiter.replay import StubPlanner
from mc_planner.arbiter.runner import PlanningRunner
from mc_planner.arbiter.service import Coordinator, CoordinatorConfig, CoordinatorError
from mc_planner.bridge.client import BridgeHTTPError, BridgeUnavailable, PlanConflictError
from mc_planner.planner import ParsedPlanStep, PlannerResult
from mc_planner.protocol import PlanStep, identity_for

from helpers import FakeBridge, make_command


class FakePlanner:
    def __init__(self, *, steps=None, attempts=1):
        self.steps = steps if steps is not None else []
        self.attempts = attempts
        self.calls = []

    def plan(self, **kwargs):
        self.calls.append(kwargs)
        return PlannerResult(ok=True, steps=list(self.steps), attempts=self.attempts)


def make_coordinator(
    bridge,
    tmp_path,
    *,
    planner=None,
    feedback=True,
    planning_timeout=10.0,
    once_timeout=5.0,
    checkpoint_path=None,
    judge=None,
    quick_actions=False,
    quick_judge=False,
    quick_min_score=0.6,
):
    path = checkpoint_path or (tmp_path / "coordinator.json")
    store = CheckpointStore(path)
    budget = BudgetLedger(
        limit_usd=1.0,
        prices=PriceTable({"stub": (0.0, 0.0), "fake-model": (0.0, 0.0)}, default=(0.0, 0.0)),
    )
    config = CoordinatorConfig(
        planning_timeout=planning_timeout,
        poll_ms=10,
        judge_enabled=judge is not None,
        feedback_enabled=feedback,
        once_timeout_s=once_timeout,
        mode="stub",
        model_timeout_s=5.0,
        plan_poll_ms=10,
        label="stub",
        quick_actions=quick_actions,
        quick_judge=quick_judge,
        quick_min_score=quick_min_score,
    )
    runner = PlanningRunner(planner=planner or StubPlanner(), judge=judge)
    return Coordinator(
        config=config,
        bridge=bridge,
        checkpoint=store,
        runner=runner,
        budget=budget,
        judge=judge,
    )


def run_once(coordinator):
    return asyncio.run(coordinator.run(once=True))


def plan_for_command(command_id, *, block="oak_log", count=4, session="s-fake", revision=1):
    identity = identity_for(session, command_id, revision)
    payload = build_plan_payload(
        identity,
        [PlanStep(f"{identity.plan_id}-s0", "collect_blocks", {"block": block, "count": count})],
        expires_at_ms=int(time.time() * 1000) + 10_000,
    )
    return identity, payload


def seed_plan(bridge, payload, status="done"):
    bridge.plans[payload["planId"]] = {
        "fingerprint": json.dumps(payload, sort_keys=True, ensure_ascii=False),
        "payload": payload,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_once_claims_plans_monitors_and_reports_done(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    report = run_once(make_coordinator(bridge, tmp_path))
    assert len(bridge.plans_received) == 1
    payload = bridge.plans_received[0]
    identity = identity_for("s-fake", 1, 1)
    assert payload["planId"] == identity.plan_id
    assert payload["commandId"] == 1
    assert payload["steps"][0]["taskId"] == identity.plan_id + "-s0"
    assert payload["expiresAt"] > int(time.time() * 1000)
    assert bridge.acks == []  # accepted plans are reconciled via plan status
    assert len(bridge.said) == 1
    assert bridge.said[0]["messageId"] == identity.request_id + "-done"
    assert bridge.said[0]["text"].startswith("完成了：")
    assert report["sessionId"] == "s-fake"
    assert report["cursor"] == 2
    record = report["commands"][0]
    assert record["phase"] == "done"
    assert record["attempts"] == 1


def test_checkpoint_persists_state_and_budget(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    path = tmp_path / "coordinator.json"
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    state = CheckpointStore(path).load()
    assert state["sessionId"] == "s-fake"
    assert state["cursor"] == 2
    assert state["connectedOnce"] is True
    record = state["commands"]["1"]
    assert record["phase"] == "done"
    assert record["payload"]["planId"] == identity_for("s-fake", 1, 1).plan_id
    assert state["outbox"][0]["status"] == "sent"
    assert "budget" in state


def test_reused_checkpoint_does_not_resend_feedback_or_replan(tmp_path):
    command = make_command(1, text="采集4个橡木原木")
    bridge = FakeBridge(commands=[command])
    path = tmp_path / "coordinator.json"
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert len(bridge.said) == 1

    second_bridge = FakeBridge(commands=[dict(command, status="claimed")])
    run_once(
        make_coordinator(second_bridge, tmp_path, checkpoint_path=path)
    )
    assert second_bridge.plans_received == []
    assert second_bridge.said == []


def test_first_connect_queries_pending_then_uses_incremental_cursor(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.commands_calls[0] == {"after": 0, "wait_ms": 0, "pending": True}
    later = bridge.commands_calls[1:]
    assert later and all(call["pending"] is False for call in later)
    assert any(call["after"] >= 2 for call in later)


def test_pending_outbox_is_retried_after_restart(tmp_path):
    command = make_command(1, text="采集4个橡木原木")
    bridge = FakeBridge(commands=[command])
    path = tmp_path / "coordinator.json"
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))

    store = CheckpointStore(path)
    state = store.load()
    state["outbox"][0]["status"] = "pending"
    store.save(state)

    second_bridge = FakeBridge(commands=[dict(command, status="claimed")])
    run_once(make_coordinator(second_bridge, tmp_path, checkpoint_path=path))
    assert len(second_bridge.said) == 1
    assert second_bridge.said[0]["messageId"].endswith("-done")


def test_outbox_stale_binding_is_skipped(tmp_path):
    path = tmp_path / "coordinator.json"
    store = CheckpointStore(path)
    state = store.load()
    state["sessionId"] = "s-new"
    state["intentRevision"] = 5
    state["outbox"] = [
        {
            "messageId": "old-done",
            "text": "完成了：旧目标",
            "sessionId": "s-old",
            "intentRevision": 1,
            "status": "pending",
            "attempts": 0,
        }
    ]
    store.save(state)
    bridge = FakeBridge(session_id="s-new", intent_revision=5, commands=[])
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert bridge.said == []
    final = CheckpointStore(path).load()
    assert final["outbox"][0]["status"] == "skipped"
    assert "stale" in final["outbox"][0]["reason"]


def test_no_feedback_still_acks(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="随便来点什么")])
    report = run_once(make_coordinator(bridge, tmp_path, feedback=False))
    assert bridge.said == []
    # Unparseable control with leftovers is acked as no_plan; nothing is said
    # while feedback is disabled.
    assert bridge.acks and bridge.acks[0]["status"] == "no_plan"
    assert report["outbox"] == []


# ---------------------------------------------------------------------------
# Read-only chat/query
# ---------------------------------------------------------------------------


def test_chat_command_is_claimed_answered_and_acked(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="chat", text="你好")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.plans_received == []
    assert bridge.acks[0]["status"] == "done"
    assert bridge.said[0]["text"].startswith("你好")
    assert bridge.said[0]["messageId"].endswith("-reply")


def test_inventory_query_uses_local_reply(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="query", text="背包里有什么")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.plans_received == []
    assert "4 根橡木原木" in bridge.said[0]["text"]


def test_chat_without_local_answer_uses_safe_fallback(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="chat", text="讲个笑话")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.said[0]["text"] == "我在听，请继续说。"


def test_chat_never_submits_body_plans(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="chat", text="采集4个橡木原木")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.plans_received == []
    assert bridge.acks[0]["status"] == "done"


# ---------------------------------------------------------------------------
# Deadlines
# ---------------------------------------------------------------------------


def test_deadline_exceeded_never_submits_late_actions(tmp_path):
    old = int(time.time() * 1000) - 20_000
    bridge = FakeBridge(commands=[make_command(1, at_ms=old, text="采集4个橡木原木")])
    report = run_once(make_coordinator(bridge, tmp_path, planning_timeout=5.0))
    assert bridge.plans_received == []
    assert bridge.acks and bridge.acks[0]["status"] == "failed"
    assert bridge.said and "时限" in bridge.said[0]["text"]
    assert report["commands"][0]["phase"] == "failed"


def test_plan_that_exists_after_deadline_is_monitored_not_resubmitted(tmp_path):
    old = int(time.time() * 1000) - 20_000
    bridge = FakeBridge(commands=[make_command(1, at_ms=old, text="采集4个橡木原木")])
    identity, payload = plan_for_command(1)
    seed_plan(bridge, payload, status="done")
    report = run_once(make_coordinator(bridge, tmp_path, planning_timeout=5.0))
    assert bridge.plans_received == []
    assert bridge.said and bridge.said[0]["text"].startswith("完成了：")
    assert report["commands"][0]["phase"] == "done"


# ---------------------------------------------------------------------------
# Lost receipt / conflict
# ---------------------------------------------------------------------------


def test_lost_receipt_resends_the_same_payload(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    bridge.fail_after_once("submit_plan", BridgeUnavailable("receipt lost"))
    run_once(make_coordinator(bridge, tmp_path))
    assert len(bridge.plans_received) == 2
    assert bridge.plans_received[0] == bridge.plans_received[1]
    assert len(bridge.said) == 1


def test_plan_conflict_is_final_and_does_not_change_identity(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    bridge.fail_once("submit_plan", PlanConflictError(409, "conflict"))
    report = run_once(make_coordinator(bridge, tmp_path))
    assert bridge.plans_received == []
    assert bridge.acks and bridge.acks[0]["status"] == "failed"
    assert bridge.said and "冲突" in bridge.said[0]["text"]
    assert report["commands"][0]["phase"] == "failed"


# ---------------------------------------------------------------------------
# Monitoring outcomes
# ---------------------------------------------------------------------------


def test_accepted_plan_is_monitored_and_never_replanned(tmp_path):
    bridge = FakeBridge(
        commands=[make_command(1, text="采集4个橡木原木")], plan_status="accepted"
    )
    path = tmp_path / "coordinator.json"
    run_once(make_coordinator(bridge, tmp_path, once_timeout=0.25, checkpoint_path=path))
    assert len(bridge.plans_received) == 1
    assert bridge.said == []
    state = CheckpointStore(path).load()
    assert state["commands"]["1"]["phase"] == "monitoring"

    plan_id = bridge.plans_received[0]["planId"]
    bridge.set_plan_status(plan_id, "done")
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert len(bridge.plans_received) == 1  # only monitored, never replanned
    assert len(bridge.said) == 1


def test_done_plan_with_insufficient_evidence_does_not_claim_completion(tmp_path):
    def short_steps(payload):
        from helpers import success_steps

        return success_steps(payload, overrides={0: {"collected": 3}})

    bridge = FakeBridge(
        commands=[make_command(1, text="采集4个橡木原木")],
        plan_status="done",
        plan_steps_builder=short_steps,
    )
    run_once(make_coordinator(bridge, tmp_path))
    assert len(bridge.said) == 1
    assert "完成了：" not in bridge.said[0]["text"]
    assert "未能确认" in bridge.said[0]["text"]


def test_failed_plan_posts_failure_feedback(tmp_path):
    bridge = FakeBridge(
        commands=[make_command(1, text="采集4个橡木原木")], plan_status="failed"
    )
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.said and "计划失败" in bridge.said[0]["text"]
    assert "完成了" not in bridge.said[0]["text"]


def test_unknown_plan_status_is_reported_as_unknown_effect(tmp_path):
    bridge = FakeBridge(
        commands=[make_command(1, text="采集4个橡木原木")], plan_status="unknown"
    )
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.said and "副作用未知" in bridge.said[0]["text"]
    assert "自动重做" in bridge.said[0]["text"]


# ---------------------------------------------------------------------------
# Session / revision / command rules
# ---------------------------------------------------------------------------


def test_session_change_marks_old_pending_unknown_and_resets_cursor(tmp_path):
    path = tmp_path / "coordinator.json"
    store = CheckpointStore(path)
    state = store.load()
    state["sessionId"] = "s-old"
    state["intentRevision"] = 1
    state["cursor"] = 9
    state["commands"]["1"] = {
        "commandId": 1,
        "sessionId": "s-old",
        "intentRevision": 1,
        "kind": "control",
        "text": "采集4个橡木原木",
        "atMs": int(time.time() * 1000),
        "deadlineS": time.time() + 10,
        "phase": "monitoring",
        "requestId": "request-old",
        "planId": "plan-old",
        "attempts": 1,
        "payload": {"planId": "plan-old"},
    }
    store.save(state)
    bridge = FakeBridge(session_id="s-new", intent_revision=3, commands=[])
    report = run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    final = CheckpointStore(path).load()
    assert final["sessionId"] == "s-new"
    assert final["commands"]["1"]["phase"] == "unknown"
    assert final["commands"]["1"]["sessionChanged"] is True
    assert final["cursor"] == 0
    assert bridge.plans_received == []
    assert bridge.cancel_calls == []


def test_revision_change_supersedes_pending_without_body_cancel(tmp_path):
    path = tmp_path / "coordinator.json"
    store = CheckpointStore(path)
    state = store.load()
    state["sessionId"] = "s-fake"
    state["intentRevision"] = 1
    state["commands"]["1"] = {
        "commandId": 1,
        "sessionId": "s-fake",
        "intentRevision": 1,
        "kind": "control",
        "text": "采集4个橡木原木",
        "atMs": int(time.time() * 1000),
        "deadlineS": time.time() + 10,
        "phase": "planning",
        "requestId": "request-old",
        "planId": "plan-old",
        "attempts": 0,
    }
    store.save(state)
    bridge = FakeBridge(session_id="s-fake", intent_revision=2, commands=[])
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    final = CheckpointStore(path).load()
    assert final["commands"]["1"]["phase"] == "superseded"
    assert final["commands"]["1"]["superseded"] is True
    assert bridge.cancel_calls == []
    assert bridge.plans_received == []


def test_rule_handled_command_without_request_id_is_not_claimed(tmp_path):
    command = make_command(1, text="过来", handled_by_rule=True)
    bridge = FakeBridge(commands=[command])
    report = run_once(make_coordinator(bridge, tmp_path))
    assert bridge.claim_calls == []
    assert bridge.plans_received == []
    assert any("handled by a Node rule" in note for note in report["notes"])


def test_command_claimed_by_another_request_is_not_stolen(tmp_path):
    command = make_command(1, text="采集4个橡木原木", status="claimed", request_id="other")
    bridge = FakeBridge(commands=[command])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.claim_calls == []
    assert bridge.plans_received == []


def test_gap_is_not_replayed(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")], gap=True)
    report = run_once(make_coordinator(bridge, tmp_path))
    assert bridge.claim_calls == []
    assert report["cursor"] == 2
    assert any("gap" in note for note in report["notes"])


def test_second_writer_is_refused_before_any_bridge_call(tmp_path):
    bridge = FakeBridge(commands=[make_command(1)])
    coordinator = make_coordinator(bridge, tmp_path)
    holder = CheckpointStore(tmp_path / "coordinator.json").acquire()
    try:
        with pytest.raises(CheckpointLocked):
            run_once(coordinator)
        assert bridge.health_calls == 0
    finally:
        holder.release()


def test_unreachable_bridge_raises_for_once(tmp_path):
    bridge = FakeBridge(commands=[])
    bridge.fail_once("health", BridgeUnavailable("down"))
    with pytest.raises(CoordinatorError):
        run_once(make_coordinator(bridge, tmp_path))


# ---------------------------------------------------------------------------
# Pre-check / admissions
# ---------------------------------------------------------------------------


def test_invalid_model_plan_fails_ack_and_feedback(tmp_path):
    bad = ParsedPlanStep(skill_id="inventory", params={"bogus": 1})
    bridge = FakeBridge(commands=[make_command(1, text="看看背包")])
    report = run_once(make_coordinator(bridge, tmp_path, planner=FakePlanner(steps=[bad])))
    assert bridge.plans_received == []
    assert bridge.acks and bridge.acks[0]["status"] == "failed"
    assert bridge.said and "未通过校验" in bridge.said[0]["text"]
    assert report["commands"][0]["phase"] == "failed"


def test_persisted_admissions_are_not_refreshed(tmp_path):
    path = tmp_path / "coordinator.json"
    store = CheckpointStore(path)
    state = store.load()
    state["sessionId"] = "s-fake"
    state["intentRevision"] = 1
    state["cursor"] = 2
    state["commands"]["1"] = {
        "commandId": 1,
        "sessionId": "s-fake",
        "intentRevision": 1,
        "kind": "control",
        "text": "采集4个橡木原木",
        "atMs": int(time.time() * 1000),
        "deadlineS": time.time() + 10,
        "phase": "planning",
        "requestId": "request-x",
        "planId": "plan-x",
        "attempts": 2,
        "modelCalls": 2,
    }
    store.save(state)
    bridge = FakeBridge(commands=[dict(make_command(1, text="采集4个橡木原木"), status="claimed")], intent_revision=1)
    report = run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert bridge.plans_received == []
    assert any("admissions" in (c.get("lastError") or "") or "admissions" in (c.get("phase") or "") for c in report["commands"]) or bridge.acks
    assert bridge.acks and bridge.acks[0]["status"] == "failed"


# ---------------------------------------------------------------------------
# Persist-before-POST and restart resume
# ---------------------------------------------------------------------------


class InspectingBridge(FakeBridge):
    def __init__(self, *args, checkpoint_path=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_path = checkpoint_path
        self.persisted_payload = None

    def submit_plan(self, payload):
        state = CheckpointStore(self.checkpoint_path).load()
        self.persisted_payload = state["commands"]["1"]["payload"]
        return super().submit_plan(payload)


def test_exact_payload_is_persisted_before_post(tmp_path):
    path = tmp_path / "coordinator.json"
    bridge = InspectingBridge(
        commands=[make_command(1, text="采集4个橡木原木")], checkpoint_path=path
    )
    run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert bridge.persisted_payload is not None
    assert bridge.persisted_payload == bridge.plans_received[0]


def _seed_record(path, record, *, cursor=2):
    store = CheckpointStore(path)
    state = store.load()
    state["sessionId"] = "s-fake"
    state["intentRevision"] = 1
    state["cursor"] = cursor
    state["commands"]["1"] = record
    store.save(state)


def test_restart_resumes_submitting_phase_with_same_payload(tmp_path):
    path = tmp_path / "coordinator.json"
    identity, payload = plan_for_command(1)
    _seed_record(
        path,
        {
            "commandId": 1,
            "sessionId": "s-fake",
            "intentRevision": 1,
            "kind": "control",
            "text": "采集4个橡木原木",
            "atMs": int(time.time() * 1000),
            "deadlineS": time.time() + 10,
            "phase": "submitting",
            "requestId": identity.request_id,
            "planId": identity.plan_id,
            "attempts": 1,
            "payload": payload,
        },
    )
    bridge = FakeBridge(commands=[])
    report = run_once(make_coordinator(bridge, tmp_path, checkpoint_path=path))
    assert len(bridge.plans_received) == 1
    assert bridge.plans_received[0] == payload
    assert bridge.said and bridge.said[0]["text"].startswith("完成了：")
    assert report["commands"][0]["phase"] == "done"


def test_restart_ready_record_submits_without_replanning(tmp_path):
    path = tmp_path / "coordinator.json"
    identity, payload = plan_for_command(1)
    _seed_record(
        path,
        {
            "commandId": 1,
            "sessionId": "s-fake",
            "intentRevision": 1,
            "kind": "control",
            "text": "采集4个橡木原木",
            "atMs": int(time.time() * 1000),
            "deadlineS": time.time() + 10,
            "phase": "ready",
            "requestId": identity.request_id,
            "planId": identity.plan_id,
            "attempts": 1,
            "payload": payload,
        },
    )
    planner = FakePlanner(steps=[])
    bridge = FakeBridge(commands=[])
    run_once(make_coordinator(bridge, tmp_path, planner=planner, checkpoint_path=path))
    assert planner.calls == []
    assert bridge.plans_received == [payload]


def test_claim_conflict_acknowledges_failure(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, text="采集4个橡木原木")])
    bridge.fail_once("claim_command", BridgeHTTPError(409, "claimed elsewhere"))
    report = run_once(make_coordinator(bridge, tmp_path))
    assert bridge.acks and bridge.acks[0]["status"] == "failed"
    assert report["commands"][0]["phase"] == "failed"


def test_unparseable_control_is_reported_not_guessed(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="control", text="嗯")])
    run_once(make_coordinator(bridge, tmp_path))
    assert bridge.plans_received == []
    assert bridge.said
    assert "不在我能执行的动作里" in bridge.said[0]["text"]


def test_craft_shortage_bypasses_quick_lane_and_reports_chinese_shortages(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="control", text="帮我做个石剑")])
    bridge.craft_check = lambda item, count=1: {
        "item": item,
        "count": count,
        "craftable": True,
        "canCraftNow": False,
        "needsTable": True,
        "hasNearbyTable": False,
        "reason": "missing_ingredients",
        "shortages": [
            {"name": "cobblestone", "count": 2},
            {"name": "stick", "count": 1},
        ],
        "recipes": [
            {
                "resultCount": 1,
                "requiresTable": True,
                "ingredients": [
                    {"name": "cobblestone", "count": 2},
                    {"name": "stick", "count": 1},
                ],
            }
        ],
    }
    planner = FakePlanner(steps=[])
    coord = make_coordinator(
        bridge,
        tmp_path,
        planner=planner,
        quick_actions=True,
    )
    run_once(coord)
    # Must NOT have fired a doomed single-step quick craft_item; LLM planner ran with craft context.
    assert bridge.plans_received == []
    assert len(planner.calls) == 1
    assert "合成核查：" in planner.calls[0]["summary"]
    assert "圆石" in planner.calls[0]["summary"]
    assert bridge.said
    assert "暂时做不了石剑" in bridge.said[0]["text"]
    assert "2 个圆石" in bridge.said[0]["text"]


def test_craft_failure_reports_natural_chinese_shortages(tmp_path):
    from mc_planner.protocol import PlanStatus

    bridge = FakeBridge(
        commands=[make_command(1, kind="control", text="帮我做个石剑")],
        plan_status="failed",
    )

    def custom_get_plan(plan_id: str) -> PlanStatus:
        payload = bridge.plans[plan_id]["payload"]
        step = payload["steps"][0]
        return PlanStatus.from_wire(
            {
                "schemaVersion": "1",
                "planId": plan_id,
                "status": "failed",
                "revision": 2,
                "steps": [
                    {
                        "taskId": step["taskId"],
                        "skillId": step["skillId"],
                        "params": dict(step.get("params") or {}),
                        "status": "failed",
                        "result": {
                            "taskId": step["taskId"],
                            "skillId": step["skillId"],
                            "status": "failed",
                            "durationMs": 5,
                            "effectState": "known",
                            "reason": "missing_ingredients",
                            "data": {
                                "kind": "craft_failed",
                                "item": "stone_sword",
                                "shortages": [{"name": "cobblestone", "count": 2}],
                            },
                        },
                    }
                ],
            }
        )

    bridge.get_plan = custom_get_plan
    planner = FakePlanner(
        steps=[ParsedPlanStep(skill_id="craft_item", params={"item": "stone_sword", "count": 1})]
    )
    run_once(make_coordinator(bridge, tmp_path, planner=planner))
    assert bridge.said
    assert "合成石剑失败" in bridge.said[0]["text"]
    assert "2 个圆石" in bridge.said[0]["text"]


def test_craft_question_fetches_craft_check_for_dialogue_llm(tmp_path):
    bridge = FakeBridge(commands=[make_command(1, kind="query", text="做石剑还缺什么材料？")])
    checks = []

    def fake_craft_check(item, count=1):
        checks.append((item, count))
        return {
            "item": item,
            "count": count,
            "craftable": True,
            "canCraftNow": False,
            "needsTable": True,
            "hasNearbyTable": False,
            "reason": "missing_ingredients",
            "shortages": [{"name": "cobblestone", "count": 2}, {"name": "stick", "count": 1}],
        }

    bridge.craft_check = fake_craft_check
    captured = {}

    class SpyDialogue:
        def local_reply(self, text, observation=None):
            return None

        def reply(self, text, observation=None, *, deadline, craft_context=None):
            captured["craft_context"] = craft_context
            return "做石剑还缺 2 个圆石和 1 根木棍。"

    coord = make_coordinator(bridge, tmp_path)
    coord.dialogue = SpyDialogue()
    run_once(coord)
    assert checks == [("stone_sword", 1)]
    assert captured.get("craft_context") and "2 个圆石" in captured["craft_context"]
    assert bridge.said and "2 个圆石" in bridge.said[0]["text"]
