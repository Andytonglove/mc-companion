"""Unit tests for System 1 (local JEV) situational intuition & Goal Binder."""

from __future__ import annotations

import json
from typing import Any, Mapping

import httpx

from mc_planner.coop_state import CoopState
from mc_planner.jev_client import TypedJudgeClient
from mc_planner.model_client import ModelResult
from mc_planner.proactive import ProactiveBrain
from mc_planner.system1_gate import (
    SYSTEM1_STANCE_CRITERIA,
    System1Gate,
    bind_system1_action,
)


def _make_obs(
    *,
    inventory: list[dict[str, Any]] | None = None,
    entities: list[dict[str, Any]] | None = None,
    host_dist: float = 3.5,
    host_activity: str = "mining",
    timeline: list[str] | None = None,
    gaze_block: str | None = None,
    nearby_resources: list[dict[str, Any]] | None = None,
    day_phase: str = "day",
    light: int = 12,
) -> dict[str, Any]:
    host: dict[str, Any] = {
        "username": "Owner",
        "present": True,
        "position": {"x": host_dist, "y": 64, "z": 0},
        "distance": host_dist,
        "activity": host_activity,
        "heldItem": "stone_pickaxe",
        "timeline": timeline if timeline is not None else [],
    }
    if gaze_block:
        host["gazeTarget"] = {"kind": "block", "name": gaze_block, "position": {"x": 2, "y": 64, "z": 0}}
    return {
        "sessionId": "s-1",
        "bot": {
            "username": "Companion",
            "position": {"x": 0, "y": 64, "z": 0},
            "health": 20,
            "food": 18,
            "oxygen": 20,
            "inWater": False,
            "onFire": False,
            "dimension": "overworld",
        },
        "inventory": (inv_list := (inventory if inventory is not None else [
            {"name": "stone_pickaxe", "count": 1},
            {"name": "stone_sword", "count": 1},
            {"name": "torch", "count": 6},
            {"name": "cooked_beef", "count": 6},
        ])),
        "equipment": {"hand": inv_list[0]["name"] if inv_list else None},
        "entities": entities if entities is not None else [],
        "currentTask": None,
        "chat": [],
        "host": host,
        "world": {
            "dayPhase": day_phase,
            "lightLevel": light,
            "nearbyInteractables": [],
            "nearbyResources": nearby_resources if nearby_resources is not None else [],
        },
    }


def _mock_jev_client(choice: str, confidence: float = 0.82) -> TypedJudgeClient:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "state" in body and "questions" in body
        criteria = body["questions"]["answer"]["criteria"]
        keys = list(criteria.keys())
        chosen = choice if choice in keys else keys[0]
        rest = (1.0 - confidence) / max(1, len(keys) - 1)
        probs = {k: (confidence if k == chosen else rest) for k in keys}
        return httpx.Response(
            200,
            json={
                "answers": {
                    "answer": {
                        "choice": chosen,
                        "confidence": confidence,
                        "probabilities": probs,
                    }
                },
                "usage": {"prompt_tokens": 50, "completion_tokens": 1, "latency_ms": 42.0},
            },
        )

    return TypedJudgeClient(
        base_url="http://127.0.0.1:8792",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        transport=httpx.MockTransport(handler),
    )


class _SpyCloudModel:
    def __init__(self, reply_json: Mapping[str, Any] | None = None) -> None:
        self.calls: int = 0
        self.reply_json = reply_json or {
            "mode": "speak_and_or_propose",
            "topic": "dusk",
            "say": "天快黑啦，咱们注意安全！",
        }

    def complete(self, messages, **kwargs):
        self.calls += 1
        return ModelResult(
            content=json.dumps(self.reply_json, ensure_ascii=False),
            usage={"prompt_tokens": 100, "completion_tokens": 30},
            latency_ms=120.0,
            attempts=1,
            status_code=200,
            model="cloud-llm",
        )


def test_system1_active_high_conf_silent_saves_cloud_llm():
    now = 10_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    cloud = _SpyCloudModel()
    gate = System1Gate(client=_mock_jev_client("stay_silent", 0.85), mode="active")
    brain = ProactiveBrain(
        model_client=cloud,  # type: ignore[arg-type]
        coop=coop,
        system1_gate=gate,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    d = brain.evaluate(
        [{"kind": "change_heartbeat", "code": "world_changed", "summary": "周期心跳"}],
        _make_obs(host_activity="idle"),
    )
    assert d.mode == "silent"
    assert d.source == "system1_silent"
    assert d.system1 is not None and d.system1["stance"] == "stay_silent"
    assert cloud.calls == 0


def test_system1_active_assist_gather_binds_grounded_coal_ore_without_cloud():
    now = 20_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    # Even if Cloud LLM is on 28s cooldown, System 1 runs on its 4s fast cadence!
    coop.note_proactive_thought(now=now - 5.0)
    cloud = _SpyCloudModel()
    gate = System1Gate(client=_mock_jev_client("assist_gather", 0.78), mode="active")
    brain = ProactiveBrain(
        model_client=cloud,  # type: ignore[arg-type]
        coop=coop,
        system1_gate=gate,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    obs = _make_obs(
        host_activity="mining",
        timeline=["t-2s 挖掘 coal_ore"],
        nearby_resources=[{"name": "coal_ore", "count": 5, "nearestDistance": 3.2}],
    )
    d = brain.evaluate(
        [{"kind": "activity_shift", "code": "activity_mining", "summary": "玩家开始挖矿"}],
        obs,
    )
    assert d.action is not None
    assert d.action.skill_id == "collect_blocks"
    assert d.action.params["block"] == "coal_ore"
    assert d.action.params["count"] == 8
    assert d.action.params["radius"] == 14
    assert d.source == "system1:assist_gather"
    assert "煤矿" in (d.say or "")
    assert "coal_ore" in coop.current_active_coop(now=now)
    assert cloud.calls == 0

    # Generic terrain (stone) or logs must NOT be unpromptedly mined without explicit player order
    obs_stone_tunnel = _make_obs(
        host_activity="mining",
        timeline=["t-1s 挖掘 stone x4"],
        nearby_resources=[{"name": "stone", "count": 12, "nearestDistance": 2.0}, {"name": "oak_log", "count": 6, "nearestDistance": 4.0}],
    )
    assert bind_system1_action("assist_gather", obs_stone_tunnel, coop, now_wall=now + 30.0) is None

    # Scarce rare exposed ore (iron_ore) WITH stone pickaxe IS auto-bound
    obs_iron = _make_obs(
        host_activity="mining",
        timeline=["t-1s 挖掘 stone x2"],
        nearby_resources=[{"name": "iron_ore", "count": 4, "nearestDistance": 4.0}],
    )
    bound_iron = bind_system1_action("assist_gather", obs_iron, coop, now_wall=now + 30.0)
    assert bound_iron is not None and bound_iron.params["block"] == "iron_ore"


def test_system1_goal_binder_never_hallucinates_without_tool_or_drops():
    now = 30_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)

    # 1. Bot only has wooden_pickaxe -> cannot harvest iron_ore -> returns None (no hallucination)
    obs_iron_wood_pick = _make_obs(
        inventory=[{"name": "wooden_pickaxe", "count": 1}],
        timeline=["t-1s 挖掘 iron_ore"],
        nearby_resources=[{"name": "iron_ore", "count": 3, "nearestDistance": 2.5}],
    )
    assert bind_system1_action("assist_gather", obs_iron_wood_pick, coop, now_wall=now) is None

    # 2. support_logistics with NO visible drops and bright daylight -> returns None
    obs_bright_no_drops = _make_obs(entities=[], light=14, day_phase="day")
    assert bind_system1_action("support_logistics", obs_bright_no_drops, coop, now_wall=now) is None

    # 3. support_logistics WITH visible ground drops -> binds pickup_items
    obs_with_drop = _make_obs(
        entities=[{"id": 9, "name": "item", "type": "object", "distance": 4.0, "droppedItem": {"name": "coal", "count": 2}}]
    )
    bound_drop = bind_system1_action("support_logistics", obs_with_drop, coop, now_wall=now)
    assert bound_drop is not None and bound_drop.skill_id == "pickup_items"

    # 4. support_logistics in dark area with torch -> binds place_torch(skipIfLit=True)
    obs_dark = _make_obs(entities=[], light=4, day_phase="night")
    bound_torch = bind_system1_action("support_logistics", obs_dark, coop, now_wall=now)
    assert bound_torch is not None and bound_torch.skill_id == "place_torch"
    assert bound_torch.params.get("skipIfLit") is True

    # 5. regroup_near when drifted >7m -> binds go_to_host
    obs_far = _make_obs(host_dist=14.0)
    bound_regroup = bind_system1_action("regroup_near", obs_far, coop, now_wall=now)
    assert bound_regroup is not None and bound_regroup.skill_id == "go_to_host"


def test_system1_escalate_urgent_and_shadow_modes():
    now = 40_000.0
    # 1. Urgent dusk signal is NEVER silenced even if JEV returns stay_silent
    coop1 = CoopState(autonomy="lively", clock=lambda: now)
    cloud1 = _SpyCloudModel()
    gate1 = System1Gate(client=_mock_jev_client("stay_silent", 0.90), mode="active")
    b1 = ProactiveBrain(
        model_client=cloud1,  # type: ignore[arg-type]
        coop=coop1,
        system1_gate=gate1,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    d1 = b1.evaluate(
        [{"kind": "world_transition", "code": "phase_dusk", "summary": "黄昏降临"}],
        _make_obs(day_phase="dusk"),
    )
    assert cloud1.calls == 1
    assert d1.say and "天快黑" in d1.say

    # 2. Shadow mode logs System 1 verdict while letting Cloud LLM decide
    coop2 = CoopState(autonomy="lively", clock=lambda: now)
    cloud2 = _SpyCloudModel()
    gate2 = System1Gate(client=_mock_jev_client("stay_silent", 0.90), mode="shadow")
    b2 = ProactiveBrain(
        model_client=cloud2,  # type: ignore[arg-type]
        coop=coop2,
        system1_gate=gate2,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    d2 = b2.evaluate(
        [{"kind": "change_heartbeat", "code": "world_changed", "summary": "心跳"}],
        _make_obs(),
    )
    assert cloud2.calls == 1
    assert d2.system1 is not None and d2.system1["mode"] == "shadow"
