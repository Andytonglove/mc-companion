"""Regression tests for Companion Memory v3 (Phases M1, M2, M3)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from mc_planner.arbiter.budget import BudgetLedger
from mc_planner.arbiter.checkpoint import CheckpointStore
from mc_planner.arbiter.service import Coordinator, CoordinatorConfig
from mc_planner.coop_state import CoopState
from mc_planner.proactive import ProactiveBrain, ProactiveDecision
from mc_planner.survival_needs import assess_survival_needs, recommend_survival_action
from mc_planner.world_memory import WorldMemory


class FakeModel:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, messages, **kwargs):
        text = self._responses.pop(0) if self._responses else '{"mode":"silent"}'
        return SimpleNamespace(content=text)


def _obs(
    *,
    pos: tuple[float, float, float] = (100.0, 64.0, 70.0),
    inventory: list[dict] | None = None,
    interactables: list[str] | None = None,
    current_task: dict | None = None,
    host_sleeping: bool = False,
) -> dict:
    return {
        "ts": 1_000_000,
        "sessionId": "s-v3",
        "bot": {
            "username": "Companion",
            "position": {"x": pos[0], "y": pos[1], "z": pos[2]},
            "health": 20,
            "food": 20,
            "oxygen": 20,
            "inWater": False,
            "onFire": False,
            "dimension": "overworld",
        },
        "inventory": inventory if inventory is not None else [],
        "equipment": {"hand": None, "off-hand": None, "head": None, "torso": None, "legs": None, "feet": None},
        "entities": [],
        "currentTask": current_task,
        "chat": [],
        "host": {
            "username": "Owner",
            "present": True,
            "position": {"x": pos[0] + 2.0, "y": pos[1], "z": pos[2]},
            "distance": 2.0,
            "sleeping": host_sleeping,
        },
        "world": {
            "dayPhase": "day",
            "lightLevel": 12,
            "skyLight": 15,
            "outdoors": True,
            "nearbyInteractables": interactables or [],
            "nearbyResources": [],
        },
    }


def test_m1_unified_supply_prefers_nearby_chest_over_chopping_or_mining(tmp_path):
    now = 1000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    try:
        mem.record_chest_snapshot(
            103,
            64,
            72,
            [
                {"name": "iron_sword", "count": 1},
                {"name": "stone_pickaxe", "count": 1},
                {"name": "coal", "count": 56},
                {"name": "cooked_beef", "count": 12},
            ],
            now=now,
        )

        # Near home chest (<= 20 blocks) with empty pocket -> withdraws iron_sword from chest!
        obs_home = _obs(pos=(100.0, 64.0, 70.0), inventory=[])
        action = recommend_survival_action(obs_home, world_memory=mem)
        assert action is not None
        assert action.skill_id == "chest"
        assert action.params["action"] == "withdraw"
        assert action.params["item"] == "iron_sword"

        # With sword + pickaxe in pocket but missing torches/coal -> withdraws coal from nearby chest!
        obs_no_coal = _obs(
            pos=(100.0, 64.0, 70.0),
            inventory=[
                {"name": "iron_sword", "count": 1},
                {"name": "stone_pickaxe", "count": 1},
                {"name": "cooked_beef", "count": 8},
            ],
        )
        action2 = recommend_survival_action(obs_no_coal, world_memory=mem)
        assert action2 is not None
        assert action2.skill_id == "chest"
        assert action2.params["item"] == "coal"

        # Far away from home chest (> 20 blocks) -> must NOT try to open remote chest!
        obs_far = _obs(pos=(250.0, 64.0, 250.0), inventory=[])
        needs_far = assess_survival_needs(obs_far, world_memory=mem)
        assert all(n.skill_id != "chest" for n in needs_far)
    finally:
        mem.close()


def test_m1_death_recording_revival_reminder_and_pickup_recovery(tmp_path):
    now = 2000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    try:
        bridge = SimpleNamespace(
            observation=lambda: _obs(pos=(0.0, 64.0, 0.0)),
            signals=lambda after=0, limit=20: {
                "nextCursor": 1,
                "signals": [
                    {
                        "id": 1,
                        "kind": "coop_milestone",
                        "code": "bot_died",
                        "summary": "Companion died at (120, 32, -45)",
                        "data": {
                            "position": {"x": 120.4, "y": 32.0, "z": -45.2},
                            "dimension": "overworld",
                            "items": [
                                {"name": "iron_pickaxe", "count": 1},
                                {"name": "raw_iron", "count": 16},
                            ],
                            "diedAt": now,
                        },
                    }
                ],
            },
        )
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True, proactive_poll_s=0.1),
            bridge=bridge,
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            clock=lambda: 10.0,
            wall_clock=lambda: now,
        )
        coord._last_signal_poll_mono = 0.0
        asyncio.run(coord._poll_proactive())

        death = mem.get_active_death(now=now + 10)
        assert death is not None
        assert (round(death.x), round(death.y), round(death.z)) == (120, 32, -45)
        assert any(i["name"] == "raw_iron" and i["count"] == 16 for i in death.items)

        # Reminder enqueued & proposal offers travel to death coords
        outbox = coord.state.get("outbox") or []
        assert len(outbox) == 1
        assert "120, 32, -45" in outbox[0]["text"]
        prop = coord.coop.active_proposal(now=now + 5)
        assert prop is not None and prop.skill_id == "travel"
        assert prop.params["x"] == 120 and prop.params["z"] == -45

        # Context includes death countdown
        ctx = mem.render_context(observation=_obs(pos=(0.0, 64.0, 0.0)), now=now + 30)
        assert "上次死亡点" in ctx and "120, 32, -45" in ctx

        # Picking up items near death point marks it recovered
        coord._record_world_memory_entry(
            "pickup_items", {"position": {"x": 121.0, "y": 32.0, "z": -44.0}}, _obs(pos=(121.0, 32.0, -44.0))
        )
        assert mem.get_active_death(now=now + 40) is None
    finally:
        mem.close()


def test_m2_async_furnace_commitment_waits_for_eta_respects_distance_and_auto_collects(tmp_path):
    now_box = [5000.0]
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now_box[0])
    submitted: list[tuple[str, dict]] = []
    bot_pos_box = [(100.0, 64.0, 70.0)]

    def fake_submit(*, task_id, skill_id, params, timeout_ms=None):
        submitted.append((skill_id, dict(params)))
        return {"_status": 202}

    bridge = SimpleNamespace(
        observation=lambda: _obs(pos=bot_pos_box[0]),
        signals=lambda after=0, limit=20: {"nextCursor": after, "signals": []},
        submit_proactive=fake_submit,
    )
    try:
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True, proactive_poll_s=0.1),
            bridge=bridge,
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            clock=lambda: 100.0,
            wall_clock=lambda: now_box[0],
        )
        # 1. Async smelt started -> records furnace POI & commitment due in 30s
        coord._record_world_memory_entry(
            "smelt",
            {
                "action": "started",
                "input": "chicken",
                "count": 3,
                "estimatedReadySec": 30,
                "position": {"x": 102, "y": 64, "z": 71},
            },
            _obs(pos=(100.0, 64.0, 70.0)),
        )
        assert len(mem.list_pending_commitments(now=now_box[0])) == 1
        assert "熔炉烤" in mem.render_context(now=now_box[0] + 5)

        # 2. Before ETA (t + 15s) -> does not trigger yet
        now_box[0] = 5015.0
        assert asyncio.run(coord._process_due_commitments(_obs(pos=(100.0, 64.0, 70.0)))) is False
        assert submitted == []

        # 3. Past ETA (t + 35s) but bot is far away (> 32 blocks) -> stays pending, never abandons host!
        now_box[0] = 5035.0
        bot_pos_box[0] = (180.0, 64.0, 70.0)
        assert asyncio.run(coord._process_due_commitments(_obs(pos=bot_pos_box[0]))) is False
        assert submitted == []
        assert len(mem.list_due_commitments(now=now_box[0])) == 1

        # 4. Bot returns home within 32 blocks -> auto-submits smelt(collect) and marks triggered!
        bot_pos_box[0] = (105.0, 64.0, 72.0)
        assert asyncio.run(coord._process_due_commitments(_obs(pos=bot_pos_box[0]))) is True
        assert submitted == [("smelt", {"action": "collect", "maxDistance": 32})]

        # 5. Collect completes -> world_memory_sync marks commitment done
        coord._record_world_memory_entry(
            "smelt",
            {"action": "collect", "output": "cooked_chicken", "produced": 3, "position": {"x": 102, "y": 64, "z": 71}},
            _obs(pos=bot_pos_box[0]),
        )
        assert mem.list_pending_commitments(now=now_box[0] + 5) == []
    finally:
        mem.close()


def test_m3_goals_selective_remember_rare_obs_and_prompt_budget(tmp_path):
    now = 9000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    try:
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True),
            bridge=SimpleNamespace(observation=lambda: _obs()),
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            wall_clock=lambda: now,
        )

        # 1. Explicit deterministic shortcuts for long/short goals, standing orders & forgetting
        r_long = asyncio.run(coord._try_handle_coop_shortcut("长期目标是凑齐两套铁装"))
        assert r_long and "凑齐两套铁装" in r_long
        r_short = asyncio.run(coord._try_handle_coop_shortcut("接下来目标是挖够24个铁矿"))
        assert r_short and "挖够24个铁矿" in r_short
        r_order = asyncio.run(coord._try_handle_coop_shortcut("以后别在露天乱插火把"))
        assert r_order and "以后别在露天乱插火把" in r_order

        assert len(mem.list_active_goals(horizon="long_term", now=now)) == 1
        assert len(mem.list_active_goals(horizon="short_term", now=now)) == 1
        assert len(mem.list_memories(category="standing_order", now=now)) == 1

        # 2. ProactiveBrain optional `remember` persists deduplicated episodic memory with 0 extra calls
        coop = CoopState(autonomy="lively", clock=lambda: now)
        model = FakeModel(
            [
                json.dumps(
                    {
                        "mode": "speak_and_or_propose",
                        "topic": "mine",
                        "say": "收到，看到钻石一定先喊你！",
                        "remember": {
                            "type": "standing_order",
                            "key": "pref_call_for_diamond",
                            "summary": "看到钻石先喊玩家再挖",
                        },
                    },
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "mode": "silent",
                        "topic": "mine",
                        "remember": {
                            "type": "standing_order",
                            "key": "pref_call_for_diamond",
                            "summary": "看到钻石先喊玩家再挖",
                        },
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        brain = ProactiveBrain(
            model_client=model, coop=coop, world_memory=mem, clock=lambda: now, wall_clock=lambda: now
        )
        brain.evaluate(
            [{"kind": "social_cue", "code": "host_coop_request", "summary": "看到钻石先喊我"}],
            _obs(),
        )
        brain.evaluate(
            [{"kind": "social_cue", "code": "host_coop_request", "summary": "记住看到钻石先喊我"}],
            _obs(),
        )
        orders = [m for m in mem.list_memories(category="standing_order", now=now) if m.key == "pref_call_for_diamond"]
        assert len(orders) == 1
        assert orders[0].hit_count == 2

        # 3. Rare landmark auto-observation deduplicates by chunk
        obs_spawner = _obs(pos=(50.0, 24.0, -30.0), interactables=["spawner"])
        coord._record_rare_world_observations(obs_spawner)
        coord._record_rare_world_observations(obs_spawner)
        obs_list = mem.list_memories(category="observation", now=now)
        assert len(obs_list) == 1 and "刷怪笼" in obs_list[0].summary

        # 4. Budget-bounded prompt rendering strictly obeys max_chars while keeping top anchors
        mem.set_home(103, 60, 75, label="家", now=now)
        for idx in range(5):
            mem.record_chest_snapshot(
                100 + idx * 2,
                60,
                75,
                [{"name": f"item_{idx}", "count": 32}, {"name": "cobblestone", "count": 64}],
                now=now,
            )
        rendered = mem.render_context(observation=_obs(), now=now, max_chars=220)
        assert len(rendered) <= 220
        assert "家(家)" in rendered
        assert "凑齐两套铁装" in rendered

        # 5. Drop short-term goal shortcut works cleanly
        r_drop = asyncio.run(coord._try_handle_coop_shortcut("取消短期目标"))
        assert r_drop and "挖够24个铁矿" in r_drop
        assert mem.list_active_goals(horizon="short_term", now=now) == []
        assert len(mem.list_active_goals(horizon="long_term", now=now)) == 1
    finally:
        mem.close()


def test_m3_short_goal_cap_auto_completion_and_ephemeral_obs_filter(tmp_path):
    now = 12_000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    try:
        # 1. Short-term goals stay capped at MAX_ACTIVE_SHORT_GOALS=2 (oldest auto-completed)
        mem.upsert_goal("g1", "short_term", "玩家反馈木头不够，需补木头", now=now)
        mem.upsert_goal("g2", "short_term", "回家取斧头", now=now + 1)
        mem.upsert_goal("g3", "short_term", "玩家要做铁护腿", now=now + 2)
        active = mem.list_active_goals(horizon="short_term", now=now + 3)
        assert [g.id for g in active] == ["g3", "g2"]

        # 2. Auto-completing matching goals when armor/axe/wood tasks succeed
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True),
            bridge=SimpleNamespace(observation=lambda: _obs()),
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            wall_clock=lambda: now + 5,
        )
        coord._auto_complete_short_goals_for_step("craft_item", {"item": "iron_leggings"}, {})
        assert [g.id for g in mem.list_active_goals(horizon="short_term", now=now + 6)] == ["g2"]
        coord._record_world_memory_entry(
            "chest",
            {
                "action": "withdraw",
                "item": "stone_axe",
                "moved": 1,
                "position": {"x": 103, "y": 60, "z": 75},
                "snapshot": [],
            },
            _obs(),
        )
        assert mem.list_active_goals(horizon="short_term", now=now + 7) == []

        # 3. Ephemeral play-by-play observations are rejected by _apply_selective_memory
        coop = CoopState(autonomy="lively", clock=lambda: now)
        brain = ProactiveBrain(model_client=None, coop=coop, world_memory=mem, clock=lambda: now, wall_clock=lambda: now)
        brain._apply_selective_memory(
            {"type": "observation", "key": "noisy_1", "summary": "玩家在室内用泥土搭建，光照为0"},
            _obs(),
            now_wall=now,
        )
        brain._apply_selective_memory(
            {"type": "observation", "key": "good_1", "summary": "东北洞穴深处发现废弃矿井"},
            _obs(),
            now_wall=now,
        )
        obs_mems = mem.list_memories(category="observation", now=now)
        assert [m.key for m in obs_mems] == ["good_1"]

        # 4. Friendly failure messages for missing smelt input & chest withdraw
        assert "原料" in coord._friendly_failure_zh("smelt:failed(no beef in inventory to smelt)")
        assert "箱子" in coord._friendly_failure_zh("chest:failed(withdraw_no_inventory_change)")

        # 5. Host death signal records high-priority host_last_death memory & renders on death query
        coord._handle_host_died_signal(
            {
                "kind": "coop_milestone",
                "code": "host_died",
                "data": {
                    "position": {"x": 88.2, "y": 24.0, "z": 192.4},
                    "dimension": "overworld",
                    "cause": "sharedcare was shot by Skeleton",
                    "diedAt": now + 10,
                },
            }
        )
        rendered_death = mem.render_context(
            observation=_obs(),
            query_text="我刚刚在哪死的",
            now=now + 60,
            max_chars=240,
        )
        assert "玩家上次死亡点" in rendered_death
        assert "(88, 24, 192)" in rendered_death
    finally:
        mem.close()

