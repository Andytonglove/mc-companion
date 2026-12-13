"""Stage 2 tests: CoopState blackboard, WorldMemory, ProactiveBrain & Coordinator hooks."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from mc_planner.arbiter.budget import BudgetLedger
from mc_planner.arbiter.checkpoint import CheckpointStore
from mc_planner.arbiter.runner import PlanningRunner
from mc_planner.arbiter.service import Coordinator, CoordinatorConfig
from mc_planner.arbiter.state_summary import summarize_observation
from mc_planner.coop_state import (
    CoopState,
    classify_autonomy_toggle,
    classify_proposal_reply,
)
from mc_planner.dialogue import Dialogue
from mc_planner.model_client import ModelResult
from mc_planner.proactive import ProactiveBrain
from mc_planner.protocol import Command, CommandPage
from mc_planner.world_memory import WorldMemory

from helpers import make_observation


class FakeModel:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, max_tokens, deadline, temperature=0.0, max_attempts=None):
        self.calls.append({"messages": messages, "max_tokens": max_tokens})
        content = self._responses.pop(0) if self._responses else '{"mode":"silent"}'
        return ModelResult(
            content=content,
            usage={"prompt_tokens": 100, "completion_tokens": 30},
            latency_ms=12.0,
            attempts=1,
            model="fast-model",
            status_code=200,
        )


def test_coop_state_proposal_confirmation_autonomy_and_cooldowns():
    now = 1000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)

    assert classify_proposal_reply("行！") == "accept"
    assert classify_proposal_reply("好嘞") == "accept"
    assert classify_proposal_reply("先不用了") == "reject"
    assert classify_proposal_reply("帮我挖铁矿") is None
    assert classify_autonomy_toggle("你先安静点") == "obedient"
    assert classify_autonomy_toggle("恢复活泼吧") == "lively"

    prop = coop.set_proposal(
        "去砍6个木头支援搭落脚点",
        skill_id="collect_blocks",
        params={"block": "oak_log", "count": 6},
        shared_goal="一起搭落脚点过夜",
        host_role="搭房子框架",
        bot_role="砍树与照明",
        topic="build",
        ttl_s=60.0,
    )
    assert coop.active_proposal() is prop
    resolved = coop.resolve_proposal("accept")
    assert resolved is prop
    assert resolved.status == "accepted"
    assert coop.shared_goal == "一起搭落脚点过夜"
    assert coop.bot_role == "砍树与照明"

    # Anti-annoyance cooldowns
    coop.mark_proactive_spoke(topic="dusk", now=now)
    assert coop.can_speak_proactively(topic="build", now=now + 10) is False  # global speak cooldown
    assert coop.can_speak_proactively(topic="dusk", now=now + 50) is False  # same topic dedupe
    assert coop.can_speak_proactively(topic="build", now=now + 50) is True

    # Quiet mode silences non-urgent proactive speech
    coop.set_autonomy("obedient", now=now + 60)
    assert coop.is_quiet(now=now + 65) is True
    assert coop.can_think_proactively(urgent=False, now=now + 120) is False
    assert coop.can_speak_proactively(topic="build", urgent=False, now=now + 120) is False

    # Export / restore roundtrip
    exported = coop.export_state()
    restored = CoopState(clock=lambda: now + 120)
    restored.restore_state(exported)
    assert restored.shared_goal == "一起搭落脚点过夜"
    assert restored.autonomy == "obedient"


def test_world_memory_chest_freshness_and_zero_fabrication(tmp_path):
    now = 5000.0
    db_path = tmp_path / "world.db"
    mem = WorldMemory(db_path, clock=lambda: now)
    try:
        mem.set_home(12.4, 64.0, -8.2, label="开荒小屋")
        mem.record_poi("furnace", "熔炉", 13, 64, -8)
        mem.record_chest_snapshot(
            12,
            64,
            -7,
            [{"name": "cobblestone", "count": 32}, {"name": "oak_log", "count": 12}],
        )

        # Fresh snapshot (< 5 min): exact confirmation
        fresh_text = mem.format_chest_item_zh("cobblestone", now=now + 30)
        assert fresh_text is not None
        assert "32 个 cobblestone" in fresh_text
        assert "确认" in fresh_text and "大概有" not in fresh_text

        # Stale snapshot (> 5 min): honest approximate phrasing
        stale_text = mem.format_chest_item_zh("cobblestone", now=now + 420)
        assert stale_text is not None
        assert "大概有 32 个 cobblestone" in stale_text
        assert "确认" in stale_text

        summary = mem.summarize_for_prompt(now=now + 30)
        assert "开荒小屋" in summary
        assert "cobblestonex32" in summary
    finally:
        mem.close()


def test_proactive_brain_downgrades_high_impact_and_allows_low_impact():
    now = 2000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)

    # 1. High-impact skill in `action` must be downgraded to a proposal (never auto-run!)
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "act_quietly",
                    "topic": "build",
                    "action": {"skillId": "smelt", "params": {"input": "raw_iron", "count": 4}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "act_quietly",
                    "topic": "mine",
                    "action": {"skillId": "place_torch", "params": {"near": "bot"}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "build",
                    "say": "你在搭小窝啦？我去砍点木头支援你怎么样？",
                    "proposal": {
                        "summary": "去砍6个橡木原木",
                        "skillId": "collect_blocks",
                        "params": {"block": "oak_log", "count": 6},
                        "sharedGoal": "一起搭落脚点过夜",
                        "hostRole": "搭墙",
                        "botRole": "砍木头",
                    },
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation(
        inventory=[
            {"name": "raw_iron", "count": 4},
            {"name": "coal", "count": 4},
            {"name": "torch", "count": 8},
        ]
    )
    obs["host"] = {
        "username": "Owner",
        "present": True,
        "position": {"x": 2, "y": 64, "z": 0},
        "distance": 2.0,
        "activity": "building",
        "heldItem": "cobblestone",
        "timeline": ["t-10s 放置 cobblestone x6"],
    }
    obs["world"] = {"timeOfDay": 11800, "dayPhase": "dusk", "lightLevel": 8, "nearbyInteractables": ["chest"]}

    d1 = brain.evaluate([{"kind": "activity_shift", "code": "activity_building", "summary": "玩家开始搭方块"}], obs)
    assert d1.action is None  # high-impact smelt blocked from silent auto-execution
    assert d1.proposal is not None and d1.proposal.skill_id == "smelt"

    # 2. Low-impact place_torch is allowed to run quietly
    now += 40.0
    d2 = brain.evaluate([{"kind": "change_heartbeat", "code": "world_changed", "summary": "光线偏暗"}], obs)
    assert d2.mode == "act_quietly"
    assert d2.action is not None and d2.action.skill_id == "place_torch"

    # 3. Lively proposal sets pending_proposal and speaks
    now += 40.0
    d3 = brain.evaluate([{"kind": "activity_shift", "code": "activity_building", "summary": "搭房"}], obs)
    assert d3.mode == "speak_and_or_propose"
    assert d3.say and "小窝" in d3.say
    assert d3.proposal is not None and d3.proposal.skill_id == "collect_blocks"
    assert "玩家近60s：t-10s 放置 cobblestone x6" in summarize_observation(obs)


def test_dialogue_uses_coop_and_world_context_for_chest_questions():
    model = FakeModel(["箱子里刚刚看过还有32个圆石，够咱们先把墙砌完啦！"])
    dialogue = Dialogue(model)
    reply = dialogue.reply(
        "箱子里还有多少圆石？",
        make_observation(),
        deadline=999999.0,
        coop_context="共同目标：一起搭落脚点过夜",
        world_context="箱子(12,64,-7)[刚刚/已确认]: cobblestonex32",
    )
    assert reply and "32" in reply
    assert len(model.calls) == 1
    user_msg = model.calls[0]["messages"][1]["content"]
    assert "cobblestonex32" in user_msg
    assert "一起搭落脚点过夜" in user_msg


def test_coordinator_proactive_poll_and_zero_ms_proposal_confirmation(tmp_path):
    now = 10_000.0
    proactive_calls: list[dict[str, Any]] = []
    said: list[str] = []

    class FakeBridge:
        def signals(self, after: int = 0, limit: int = 20):
            if after == 0:
                return {
                    "signals": [
                        {
                            "id": 1,
                            "ts": int(now * 1000),
                            "kind": "activity_shift",
                            "code": "activity_building",
                            "summary": "玩家开始搭落脚点",
                        }
                    ],
                    "nextCursor": 1,
                }
            return {"signals": [], "nextCursor": after}

        def observation(self):
            obs = make_observation(
        inventory=[
            {"name": "raw_iron", "count": 4},
            {"name": "coal", "count": 4},
            {"name": "torch", "count": 8},
        ]
    )
            obs["world"] = {"timeOfDay": 6000, "dayPhase": "day", "nearbyInteractables": []}
            return obs

        def submit_proactive(self, *, task_id: str, skill_id: str, params=None, timeout_ms=None):
            proactive_calls.append({"taskId": task_id, "skillId": skill_id, "params": dict(params or {})})
            return {"_status": 202, "taskId": task_id}

        def say(self, text: str, *, message_id: str, session_id=None, intent_revision=None):
            said.append(text)
            return {"ok": True}

        def ack_command(self, command_id: int, ack):
            return {"ok": True}

        def close(self):
            pass

    checkpoint = CheckpointStore(tmp_path / "coord.json")
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    coop = CoopState(autonomy="lively", clock=lambda: now)
    coord = Coordinator(
        config=CoordinatorConfig(proactive_enabled=True, proactive_poll_s=0.1, mode="stub"),
        bridge=FakeBridge(),  # type: ignore[arg-type]
        checkpoint=checkpoint,
        runner=PlanningRunner(planner=None),  # type: ignore[arg-type]
        budget=BudgetLedger(),
        dialogue=Dialogue(None),
        coop=coop,
        world_memory=mem,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    coord.state = {"sessionId": "s-1", "intentRevision": 1, "cursor": 0, "commands": {}, "outbox": []}

    async def scenario():
        # 1. Poll signals -> fallback sees activity_building -> queues lively proposal
        await coord._poll_proactive()
        assert coord.coop.signal_cursor == 1
        assert coord.coop.active_proposal(now=now) is not None
        assert len(coord.state["outbox"]) == 1

        # 2. Host replies "行" -> 0ms confirmation submits proactive collect_blocks without LLM!
        cmd = Command(
            command_id=10,
            kind="chat",
            text="行",
            sender="Owner",
            session_id="s-1",
            intent_revision=1,
            at_ms=int(now * 1000),
            status="claimed",
            request_id="req-10",
            raw={},
        )
        rec = {
            "commandId": 10,
            "sessionId": "s-1",
            "intentRevision": 1,
            "kind": "chat",
            "text": "行",
            "requestId": "req-10",
            "phase": "PLANNING",
            "deadlineS": now + 10,
            "feedbackIds": [],
        }
        from mc_planner.arbiter.runner import CancelToken

        await coord._chat_task(cmd, rec, CancelToken())
        assert len(proactive_calls) == 1
        assert proactive_calls[0]["skillId"] == "collect_blocks"

        # 3. Host says "安静点" -> switches autonomy to obedient & saves preference
        cmd2 = Command(
            command_id=11,
            kind="chat",
            text="先安静点",
            sender="Owner",
            session_id="s-1",
            intent_revision=1,
            at_ms=int(now * 1000),
            status="claimed",
            request_id="req-11",
            raw={},
        )
        rec2 = {
            "commandId": 11,
            "sessionId": "s-1",
            "intentRevision": 1,
            "kind": "chat",
            "text": "先安静点",
            "requestId": "req-11",
            "phase": "PLANNING",
            "deadlineS": now + 10,
            "feedbackIds": [],
        }
        await coord._chat_task(cmd2, rec2, CancelToken())
        assert coord.coop.autonomy == "obedient"
        assert mem.get_preference("autonomy") == "obedient"

    asyncio.run(scenario())
    mem.close()


def test_live_play_regressions_host_absent_inventory_guard_cooldown_and_control_ok(tmp_path):
    now = 30_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(
        [
            # 1. Hallucinated place_torch when inventory has 0 torches
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "mine",
                    "say": "地道里黑，我放根火把？",
                    "proposal": {"summary": "放火把照明", "skillId": "place_torch", "params": {}},
                    "action": {"skillId": "place_torch", "params": {}},
                },
                ensure_ascii=False,
            ),
            # 2. Direct host reply 5s later (must NOT be blocked by 40s speak cooldown!)
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "mine",
                    "say": "哎呀包里没火把啦，咱们先凑点煤做几根？",
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)

    # A. Host absent -> silent with 0 LLM calls (never talk to an empty server)
    empty_obs = make_observation()
    empty_obs["host"] = {"username": "Owner", "present": False}
    d_absent = brain.evaluate([{"kind": "world_transition", "code": "phase_dawn", "summary": "天亮了"}], empty_obs)
    assert d_absent.mode == "silent" and d_absent.source == "host_absent"
    assert len(model.calls) == 0

    # B. Inventory has 0 torches -> hallucinated place_torch action & proposal skillId dropped
    obs_no_torch = make_observation(inventory=[{"name": "cooked_beef", "count": 6}])
    d1 = brain.evaluate([{"kind": "activity_shift", "code": "activity_mining", "summary": "挖地道"}], obs_no_torch)
    assert d1.action is None
    assert d1.proposal is not None and d1.proposal.skill_id is None

    # C. Direct host_coop_request 5s later bypasses 40s speak cooldown & 28s think cooldown
    now += 5.0
    d2 = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "帮我点亮"}], obs_no_torch)
    assert d2.mode == "speak_and_or_propose"
    assert d2.say and "没火把" in d2.say

    # D. Recently completed skill blocks duplicate proactive share_supply within 15s
    coop.note_skill_completed("share_supply", now=now)
    assert coop.was_skill_recently_completed("share_supply", within_s=15.0, now=now + 2.0) is True

    # E. Control-routed "ok" still triggers 0ms proposal confirmation via _planning_task
    submitted: list[str] = []

    class FakeBridge:
        def submit_proactive(self, *, task_id: str, skill_id: str, params=None, timeout_ms=None):
            submitted.append(skill_id)
            return {"_status": 202, "taskId": task_id}

        def ack_command(self, command_id: int, ack):
            return {"ok": True}

        def close(self):
            pass

    coop2 = CoopState(autonomy="lively", clock=lambda: now)
    coop2.set_proposal("去砍木头", skill_id="collect_blocks", params={"block": "oak_log", "count": 4}, now=now)
    coord = Coordinator(
        config=CoordinatorConfig(proactive_enabled=True, mode="stub"),
        bridge=FakeBridge(),  # type: ignore[arg-type]
        checkpoint=CheckpointStore(tmp_path / "c2.json"),
        runner=PlanningRunner(planner=None),  # type: ignore[arg-type]
        budget=BudgetLedger(),
        coop=coop2,
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    coord.state = {"sessionId": "s-1", "intentRevision": 1, "cursor": 0, "commands": {}, "outbox": []}

    from mc_planner.arbiter.runner import CancelToken
    from mc_planner.protocol import Identity

    cmd = Command(1, "control", "ok", "Owner", "s-1", 1, int(now * 1000), "claimed", "req-1", {})
    rec = {"commandId": 1, "sessionId": "s-1", "intentRevision": 1, "kind": "control", "text": "ok", "requestId": "req-1", "phase": "PLANNING", "deadlineS": now + 10, "feedbackIds": []}
    ident = Identity("s-1", 1, 1, "abc", "req-1", "plan-abc")
    asyncio.run(coord._planning_task(cmd, rec, ident, CancelToken()))
    assert submitted == ["collect_blocks"]


def test_round2_regressions_urgent_cooldown_dusk_dedupe_friendly_errors_and_dialogue_stats(tmp_path):
    now = 50_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "combat",
                    "say": "天黑啦！旁边有怪，咱们小心点！",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "general",
                    "say": "天黑了，快找地方躲一躲吧！",
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "天黑啦，要不我给你点补给？",
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation(inventory=[{"name": "wooden_sword", "count": 1}])

    # 1. First dusk message succeeds and gets normalized to topic="dusk"
    d1 = brain.evaluate([{"kind": "world_transition", "code": "phase_dusk", "summary": "黄昏"}], obs)
    assert d1.say and "天黑" in d1.say
    assert d1.topic == "dusk"

    # 2. 16s later another urgent signal must be silenced by urgent_speak_cooldown_s (25s)
    now += 16.0
    d2 = brain.evaluate([{"kind": "world_transition", "code": "phase_night", "summary": "夜晚"}], obs)
    assert d2.say is None

    # 3. 60s later another "天黑啦" under a different topic ("supply") is STILL deduped by dusk topic cooldown!
    now += 60.0
    d3 = brain.evaluate([{"kind": "change_heartbeat", "code": "world_changed", "summary": "夜晚"}], obs)
    assert d3.topic == "dusk"
    assert d3.say is None

    # 4. Friendly failure messages never leak raw English for no_target or dig_error
    msg_no_target = Coordinator._friendly_failure_zh("attack_mob:failed(no_target)")
    assert "no_target" not in msg_no_target and "目标" in msg_no_target
    msg_dig = Coordinator._friendly_failure_zh("collect_blocks:failed(dig_error: Took to long to decide path)")
    assert "dig_error" not in msg_dig and "寻路" in msg_dig

    # 5. Dialogue prompt explicitly disambiguates Bot's own health/food vs unseen player stats
    chat_model = FakeModel(["我这会儿血量还行，包里没火把呢。"])
    dlg = Dialogue(chat_model)
    dlg.reply("这里黑漆漆的，要不要点几个火把？", obs, deadline=999999.0, coop_context="模式：活泼")
    sys_msg = chat_model.calls[0]["messages"][0]["content"]
    usr_msg = chat_model.calls[0]["messages"][1]["content"]
    assert "Bot你自己的" in usr_msg
    assert "绝对不要说" in sys_msg and "没有火把" in sys_msg

    # 6. _poll_proactive ignores coop_milestone:task_failed signals
    called_eval: list[Any] = []

    class TaskFailedBridge:
        def signals(self, after: int = 0, limit: int = 20):
            return {
                "signals": [
                    {
                        "id": 1,
                        "ts": int(now * 1000),
                        "kind": "coop_milestone",
                        "code": "task_failed",
                        "summary": "attack_mob failed",
                    }
                ],
                "nextCursor": 1,
            }

        def observation(self):
            called_eval.append("obs")
            return obs

        def close(self):
            pass

    coord = Coordinator(
        config=CoordinatorConfig(proactive_enabled=True, proactive_poll_s=0.1, mode="stub"),
        bridge=TaskFailedBridge(),  # type: ignore[arg-type]
        checkpoint=CheckpointStore(tmp_path / "c3.json"),
        runner=PlanningRunner(planner=None),  # type: ignore[arg-type]
        budget=BudgetLedger(),
        coop=CoopState(autonomy="lively", clock=lambda: now),
        clock=lambda: now,
        wall_clock=lambda: now,
    )
    coord.state = {"sessionId": "s-1", "intentRevision": 1, "cursor": 0, "commands": {}, "outbox": []}
    asyncio.run(coord._poll_proactive())
    assert coord.coop.signal_cursor == 1
    assert called_eval == [], "task_failed must not wake ProactiveBrain after _finish_failed already replied"


def test_round3_survival_needs_word_action_consistency_idle_return_and_full_inventory():
    from mc_planner.dialogue import inventory_summary
    from mc_planner.survival_needs import assess_survival_needs, format_survival_needs_zh, recommend_survival_action

    # 1. Survival baseline detects missing weapon -> logs, then torches when coal+stick on hand
    obs_bare = make_observation(inventory=[{"name": "rotten_flesh", "count": 4}])
    obs_bare["equipment"] = {}
    needs_bare = assess_survival_needs(obs_bare)
    assert needs_bare[0].key == "weapon" and needs_bare[0].skill_id == "collect_blocks"
    assert "缺武器" in format_survival_needs_zh(obs_bare)

    obs_has_coal = make_observation(
        inventory=[
            {"name": "wooden_sword", "count": 1},
            {"name": "wooden_pickaxe", "count": 1},
            {"name": "coal", "count": 1},
            {"name": "stick", "count": 3},
            {"name": "cooked_beef", "count": 6},
        ]
    )
    obs_has_coal["entities"] = []
    rec_torch = recommend_survival_action(obs_has_coal)
    assert rec_torch is not None and rec_torch.skill_id == "craft_item" and rec_torch.params["item"] == "torch"

    # Hostile within 10m safely blocks autonomous crafting
    obs_unsafe = dict(obs_has_coal)
    obs_unsafe["entities"] = [{"name": "zombie", "category": "hostile", "distance": 6.0}]
    assert recommend_survival_action(obs_unsafe) is None

    # 2. Idle heartbeat runs survival baseline automatically; when satisfied & far, returns near host
    now = 80_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(['{"mode":"silent"}', '{"mode":"silent"}'])
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)

    d_craft = brain.evaluate([{"kind": "change_heartbeat", "code": "world_changed", "summary": "心跳"}], obs_has_coal)
    assert d_craft.action is not None and d_craft.action.skill_id == "craft_item"
    assert d_craft.action.params["item"] == "torch"

    # Now fully supplied & 15m away -> idle return to host
    now += 40.0
    obs_supplied_far = make_observation(
        inventory=[
            {"name": "stone_sword", "count": 1},
            {"name": "stone_pickaxe", "count": 1},
            {"name": "torch", "count": 8},
            {"name": "cooked_beef", "count": 6},
        ]
    )
    obs_supplied_far["entities"] = []
    obs_supplied_far["host"] = {"username": "Owner", "present": True, "distance": 15.0}
    d_ret = brain.evaluate([{"kind": "change_heartbeat", "code": "world_changed", "summary": "心跳"}], obs_supplied_far)
    assert d_ret.action is not None and d_ret.action.skill_id == "go_to_host"
    assert d_ret.source == "idle_return_host"

    # 3. Word-action consistency: unsolicited false promise ("我这就去挖黑石") with no action is silenced;
    #    direct host reply with a safe proposal promotes it to a real action!
    now += 50.0
    coop2 = CoopState(autonomy="lively", clock=lambda: now)
    m2 = FakeModel(
        [
            json.dumps(
                {"mode": "speak_and_or_propose", "topic": "mine", "say": "我这就去挖黑石！"},
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "mine",
                    "say": "好嘞！我这就去采点石头！",
                    "proposal": {"summary": "采4个石头", "skillId": "collect_blocks", "params": {"block": "stone", "count": 4}},
                },
                ensure_ascii=False,
            ),
        ]
    )
    b2 = ProactiveBrain(model_client=m2, coop=coop2, clock=lambda: now, wall_clock=lambda: now)
    d_lie = b2.evaluate([{"kind": "activity_shift", "code": "activity_mining", "summary": "挖矿"}], obs_supplied_far)
    assert d_lie.say is None and d_lie.action is None

    d_real = b2.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "那你去采点"}], obs_supplied_far)
    assert d_real.action is not None and d_real.action.skill_id == "collect_blocks"
    assert d_real.say and "采点石头" in d_real.say

    # 4. Dialogue inventory_summary prioritizes coal & stick ahead of >10 cluttered items
    cluttered_obs = make_observation(
        inventory=[
            {"name": "dirt", "count": 84},
            {"name": "wheat_seeds", "count": 7},
            {"name": "phantom_membrane", "count": 5},
            {"name": "rotten_flesh", "count": 5},
            {"name": "oak_sapling", "count": 4},
            {"name": "acacia_sapling", "count": 3},
            {"name": "feather", "count": 2},
            {"name": "ominous_bottle", "count": 1},
            {"name": "spider_eye", "count": 1},
            {"name": "coal", "count": 1},
            {"name": "stick", "count": 3},
        ]
    )
    inv_text = inventory_summary(cluttered_obs)
    assert "煤炭" in inv_text and "木棍" in inv_text

    # 5. Friendly failures distinguish partial_kills & missing_tool
    assert "猎物" in Coordinator._friendly_failure_zh("attack_mob:failed(partial_kills)")
    assert "镐" in Coordinator._friendly_failure_zh("mine_blocks:failed(missing_tool)")


def test_round4_craft_precheck_and_proactive_torch_skip_if_lit():
    from mc_planner.proactive import _can_fulfill_skill

    obs_no_coal = make_observation(inventory=[{"name": "stick", "count": 4}, {"name": "crafting_table", "count": 1}])
    assert _can_fulfill_skill("craft_item", {"item": "torch", "count": 4}, obs_no_coal) is False
    assert _can_fulfill_skill("craft_item", {"item": "crafting_table", "count": 1}, obs_no_coal) is False

    obs_with_coal = make_observation(inventory=[{"name": "coal", "count": 1}, {"name": "oak_log", "count": 1}])
    assert _can_fulfill_skill("craft_item", {"item": "torch", "count": 4}, obs_with_coal) is True
    assert _can_fulfill_skill("craft_item", {"item": "crafting_table", "count": 1}, obs_with_coal) is True


def test_round5_grounded_perception_drops_and_nearby_resources():
    from mc_planner.arbiter.state_summary import summarize_observation
    from mc_planner.proactive import _can_fulfill_skill

    obs_empty = make_observation()
    assert _can_fulfill_skill("pickup_items", {}, obs_empty) is False
    assert _can_fulfill_skill("pickup_items", {}, obs_empty, direct_reply=True) is True

    obs_rich = make_observation(
        entities=[
            {
                "id": 42,
                "name": "item",
                "type": "object",
                "category": "unknown",
                "position": {"x": 3, "y": 64, "z": 0},
                "distance": 3.0,
                "droppedItem": {"name": "coal", "count": 3},
            }
        ],
        world={
            "dayPhase": "day",
            "lightLevel": 12,
            "nearbyInteractables": ["crafting_table"],
            "nearbyResources": [{"name": "coal_ore", "count": 5, "nearestDistance": 3.2}],
        },
    )
    assert _can_fulfill_skill("pickup_items", {}, obs_rich) is True
    summary = summarize_observation(obs_rich, max_tokens=500)
    assert "地面掉落物" in summary and "coalx3" in summary
    assert "附近资源" in summary and "coal_orex5" in summary


def test_round7_livestock_perception_and_option_a_proactive_hunting():
    from mc_planner.arbiter.state_summary import summarize_observation
    from mc_planner.proactive import _is_low_impact
    from mc_planner.survival_needs import recommend_survival_action

    # 1. Nearby passive livestock rendered in state_summary
    obs_day_animals = make_observation(
        inventory=[
            {"name": "stone_sword", "count": 1},
            {"name": "stone_pickaxe", "count": 1},
            {"name": "torch", "count": 8},
        ],
        entities=[
            {"id": 10, "name": "sheep", "type": "mob", "category": "passive", "position": {"x": 8, "y": 64, "z": 0}, "distance": 9.2},
            {"id": 11, "name": "cow", "type": "mob", "category": "passive", "position": {"x": 14, "y": 64, "z": 0}, "distance": 14.5},
        ],
        world={"dayPhase": "day", "lightLevel": 15, "nearbyInteractables": []},
    )
    summary = summarize_observation(obs_day_animals, max_tokens=500)
    assert "附近动物：sheep(9.2m)、cow(14.5m)" in summary

    # 2. Option A: daytime + safe + low food (<4) + visible livestock -> recommends attack_mob
    rec = recommend_survival_action(obs_day_animals)
    assert rec is not None
    assert rec.skill_id == "attack_mob"
    assert rec.params.get("target") == "sheep"
    assert rec.params.get("count") == 2

    # 3. Nighttime -> does NOT recommend proactive hunting
    obs_night_animals = dict(obs_day_animals)
    obs_night_animals["world"] = {"dayPhase": "night", "lightLevel": 4, "nearbyInteractables": []}
    assert recommend_survival_action(obs_night_animals) is None

    # 4. Option A low-impact policy allows unprompted livestock hunt (count<=2) but still blocks unprompted oak_log
    assert _is_low_impact("attack_mob", {"target": "sheep", "count": 2}, direct_reply=False) is True
    assert _is_low_impact("collect_blocks", {"block": "oak_log", "count": 4}, direct_reply=False) is False


def test_round8_no_outdoor_torch_waste_in_proactive_and_system1():
    from mc_planner.arbiter.state_summary import summarize_observation
    from mc_planner.proactive import _can_fulfill_skill
    from mc_planner.system1_gate import bind_system1_action

    obs_night_outdoors = make_observation(
        inventory=[{"name": "torch", "count": 6}],
        world={"dayPhase": "night", "lightLevel": 3, "skyLight": 15, "outdoors": True, "nearbyInteractables": []},
    )
    obs_dark_cave = make_observation(
        inventory=[{"name": "torch", "count": 6}],
        world={"dayPhase": "night", "lightLevel": 2, "skyLight": 0, "outdoors": False, "nearbyInteractables": []},
    )

    assert "野外露天" in summarize_observation(obs_night_outdoors, max_tokens=500)
    assert "室内/矿洞" in summarize_observation(obs_dark_cave, max_tokens=500)

    # Proactive (unprompted) place_torch blocked outdoors, allowed in dark cave; explicit direct_reply still allowed
    assert _can_fulfill_skill("place_torch", {}, obs_night_outdoors, direct_reply=False) is False
    assert _can_fulfill_skill("place_torch", {}, obs_night_outdoors, direct_reply=True) is True
    assert _can_fulfill_skill("place_torch", {}, obs_dark_cave, direct_reply=False) is True

    coop = CoopState(autonomy="lively", clock=lambda: 100.0)
    assert bind_system1_action("support_logistics", obs_night_outdoors, coop, now_wall=100.0) is None
    cave_act = bind_system1_action("support_logistics", obs_dark_cave, coop, now_wall=100.0)
    assert cave_act is not None and cave_act.skill_id == "place_torch"


def test_round10_word_action_consistency_and_warehouse_ore_stock():
    from mc_planner.survival_needs import format_ore_stock_zh, ore_deficit_for_block
    from mc_planner.system1_gate import bind_system1_action
    from mc_planner.world_memory import WorldMemory

    now = 90_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)

    # 1. Direct reply "给我你的镐": give_item is executed when owned, and dropped-action promise is rewritten when missing
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "镐来啦！我手上这把石镐给你，接着～",
                    "action": {"skillId": "give_item", "params": {"item": "stone_pickaxe", "count": 1}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "钻石镐给你，接着～",
                    "action": {"skillId": "give_item", "params": {"item": "diamond_pickaxe", "count": 1}},
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs_pick = make_observation(inventory=[{"name": "stone_pickaxe", "count": 1}])

    d_ok = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "给我你的镐"}], obs_pick)
    assert d_ok.action is not None and d_ok.action.skill_id == "give_item"
    assert d_ok.action.params["item"] == "stone_pickaxe"

    d_missing = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "给我钻石镐"}], obs_pick)
    assert d_missing.action is None
    assert d_missing.say and "钻石镐给你" not in d_missing.say

    # 2. Inventory + Chest Memory ore stock & deficit gating
    mem = WorldMemory(":memory:", clock=lambda: now)
    mem.record_chest_snapshot(
        x=10, y=64, z=10, dimension="overworld",
        items=[{"name": "coal", "count": 18}, {"name": "iron_ingot", "count": 4}],
        now=now,
    )
    obs_ores = make_observation(
        inventory=[
            {"name": "stone_pickaxe", "count": 1},
            {"name": "coal", "count": 8},       # 8 + 18 = 26 >= 24 (enough!)
            {"name": "raw_iron", "count": 6},   # 6 + 4  = 10 < 24  (deficit 14 -> mine 8!)
        ],
        world={
            "dayPhase": "day",
            "lightLevel": 10,
            "outdoors": False,
            "nearbyResources": [
                {"name": "coal_ore", "count": 6, "nearestDistance": 2.5},
                {"name": "iron_ore", "count": 5, "nearestDistance": 4.0},
            ],
        },
    )
    coal_info = ore_deficit_for_block("coal_ore", obs_ores, mem)
    iron_info = ore_deficit_for_block("iron_ore", obs_ores, mem)
    assert coal_info is not None and coal_info[2] == 0
    assert iron_info is not None and iron_info[0] == 10 and iron_info[2] == 14
    assert "煤26/24(足)" in format_ore_stock_zh(obs_ores, mem)
    assert "铁10/24(缺14)" in format_ore_stock_zh(obs_ores, mem)

    bound = bind_system1_action("assist_gather", obs_ores, coop, now_wall=now, world_memory=mem)
    assert bound is not None
    assert bound.skill_id == "collect_blocks"
    assert bound.params["block"] == "iron_ore"
    assert bound.params["count"] == 8

    # If ONLY already-stocked coal_ore is nearby, assist_gather returns None (stops mining coal!)
    obs_coal_only = dict(obs_ores)
    obs_coal_only["world"] = {
        "dayPhase": "day",
        "lightLevel": 10,
        "outdoors": False,
        "nearbyResources": [{"name": "coal_ore", "count": 6, "nearestDistance": 2.5}],
    }
    assert bind_system1_action("assist_gather", obs_coal_only, coop, now_wall=now, world_memory=mem) is None
    mem.close()


def test_round11_consistency_lock_whitelist_smelt_collect_sleep_spawn_goal_ttl_and_local_inv():
    from mc_planner.dialogue import Dialogue
    from mc_planner.protocol import CRAFTABLE_ITEMS, validate_skill_params

    # 1. Crafting whitelist & new skill parameter schemas
    for item in ("shears", "bucket", "bread", "flint_and_steel", "bow", "arrow", "white_bed"):
        assert item in CRAFTABLE_ITEMS
        assert validate_skill_params("craft_item", {"item": item, "count": 1}) == []
    assert validate_skill_params("smelt", {"action": "collect"}) == []
    assert validate_skill_params("smelt", {}) != []  # default action=smelt still requires input
    assert validate_skill_params("sleep", {"setSpawnOnly": True}) == []

    # 2. Word-action consistency lock catches dummy go_to_host paired with non-movement promise
    now = 120_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "我这就去炉子掏铁锭！",
                    "action": {"skillId": "go_to_host", "params": {"range": 3}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "general",
                    "say": "我这就去床上躺一下设复活点～",
                    "action": {"skillId": "go_to_host", "params": {"range": 2}},
                },
                ensure_ascii=False,
            ),
            # Valid smelt(action="collect") on direct_reply passes cleanly!
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "我这就去炉子把铁锭取出来！",
                    "action": {"skillId": "smelt", "params": {"action": "collect"}},
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation(inventory=[{"name": "iron_ingot", "count": 2}])

    d1 = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "把炉子里的铁锭取出来"}], obs)
    assert d1.action is None
    assert d1.say and "掏铁锭" not in d1.say

    d2 = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "用床设个复活点"}], obs)
    assert d2.action is None
    assert d2.say and "设复活点" not in d2.say

    d3 = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "把炉子里的铁锭取出来"}], obs)
    assert d3.action is not None and d3.action.skill_id == "smelt" and d3.action.params.get("action") == "collect"

    # 3. Stale CoopState shared_goal expires after 180s TTL
    coop.update_roles(shared_goal="做两把铁剑", bot_role="合成并交付", now=now)
    assert "做两把铁剑" in coop.format_context_zh(now=now + 60.0)
    assert "做两把铁剑" not in coop.format_context_zh(now=now + 200.0)

    # 4. Local 0ms inventory fast-reply handles "你现在包里有什么啊"
    dlg = Dialogue(chat_client=None)
    reply = dlg.local_reply(
        "你现在包里有什么啊",
        make_observation(inventory=[{"name": "shears", "count": 1}, {"name": "raw_iron", "count": 5}]),
    )
    assert reply is not None
    assert "剪刀" in reply and "粗铁" in reply


def test_round12_stale_proposal_cleared_on_new_non_proposal_utterance_and_shorter_ttl():
    now = 200_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    coop.set_proposal(
        "要不要我去旁边砍点木头",
        skill_id="collect_blocks",
        params={"block": "oak_log", "count": 4},
        now=now,
    )
    assert coop.active_proposal(now=now + 10.0) is not None
    # Shorter 45s default TTL expires stale proposals automatically
    assert coop.active_proposal(now=now + 50.0) is None

    # A new non-proposal utterance from ProactiveBrain immediately clears any earlier pending proposal
    coop.set_proposal(
        "要不要我去旁边砍点木头",
        skill_id="collect_blocks",
        params={"block": "oak_log", "count": 4},
        now=now,
    )
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "我去把地上掉的东西顺手捡一下！",
                    "action": {"skillId": "pickup_items", "params": {"seconds": 10}},
                },
                ensure_ascii=False,
            )
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation(
        entities=[{"name": "item", "type": "object", "distance": 3.0, "droppedItem": "iron_ingot"}]
    )
    d = brain.evaluate([{"kind": "social_cue", "code": "host_dropped_item", "summary": "玩家丢出物品"}], obs)
    assert d.say and "捡一下" in d.say
    assert coop.active_proposal(now=now + 5.0) is None


def test_round13_chest_craft_false_positive_accept_words_and_chest_withdraw_lock():
    from mc_planner.arbiter.service import _mentioned_craft_target

    # 1. "箱子里有材料" must NOT trigger craft_check for crafting a chest!
    assert _mentioned_craft_target("箱子里有材料") is None
    assert _mentioned_craft_target("这个箱子里有材料") is None
    assert _mentioned_craft_target("储箱里有很多道具和材料") is None
    assert _mentioned_craft_target("帮我做个箱子") == ("chest", 1)

    # 2. Natural Chinese acceptance words like "你拿吧" confirm a pending proposal
    assert classify_proposal_reply("你拿吧") == "accept"
    assert classify_proposal_reply("去看看") == "accept"

    # 3. Word-action lock blocks dummy go_to_host paired with "我去箱子里翻翻" and allows chest(withdraw, auto)
    now = 250_000.0
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "好嘞！我去箱子里翻翻，拿点能用的～",
                    "action": {"skillId": "go_to_host", "params": {"range": 3}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "supply",
                    "say": "好嘞！我去箱子里翻翻，拿点能用的～",
                    "action": {"skillId": "chest", "params": {"action": "withdraw", "item": "auto"}},
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation(inventory=[])

    d_fake = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "你拿吧"}], obs)
    assert d_fake.action is None
    assert d_fake.say and "翻翻" not in d_fake.say

    d_real = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "你拿吧"}], obs)
    assert d_real.action is not None
    assert d_real.action.skill_id == "chest"
    assert d_real.action.params == {"action": "withdraw", "item": "auto"}


def test_round14_world_memory_persistence_home_shortcut_and_guide_lock(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from mc_planner.arbiter.service import Coordinator, CoordinatorConfig
    from mc_planner.arbiter.checkpoint import CheckpointStore
    from mc_planner.arbiter.budget import BudgetLedger

    now = 300_000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    try:
        # 1. Empty WorldMemory explicitly states home is unknown in prompt summary
        empty_summary = mem.summarize_for_prompt(now=now)
        assert "家坐标：暂未记录" in empty_summary

        # 2. _record_world_memory_from_status reads step.result.data (not step.data)
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True),
            bridge=SimpleNamespace(observation=lambda: make_observation()),
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            wall_clock=lambda: now,
        )
        fake_status = SimpleNamespace(
            steps=[
                SimpleNamespace(
                    skill_id="sleep",
                    result=SimpleNamespace(
                        status="success",
                        data={"action": "set_spawn", "position": {"x": -102, "y": 71, "z": 58}},
                    ),
                ),
                SimpleNamespace(
                    skill_id="chest",
                    result=SimpleNamespace(
                        status="success",
                        data={
                            "action": "inspect",
                            "position": {"x": -100, "y": 71, "z": 58},
                            "snapshot": [{"name": "iron_ingot", "count": 12}],
                        },
                    ),
                ),
            ]
        )
        coord._record_world_memory_from_status(fake_status, make_observation())
        home = mem.get_home()
        assert home is not None
        assert (int(home["x"]), int(home["y"]), int(home["z"])) == (-102, 71, 58)
        assert len(mem.list_chests()) == 1
        assert "iron_ingotx12" in mem.summarize_for_prompt(now=now + 5)

        # 3. General explicit home-marking phrase updates WorldMemory from live host position
        obs_new_home = make_observation()
        obs_new_home["host"]["position"] = {"x": 42.2, "y": 65.0, "z": -19.8}
        reply = asyncio.run(coord._try_handle_coop_shortcut("记住这里是我家", observation=obs_new_home))
        assert reply is not None and "42, 65, -20" in reply
        updated_home = mem.get_home()
        assert updated_home is not None
        assert (round(updated_home["x"]), round(updated_home["y"]), round(updated_home["z"])) == (42, 65, -20)

        # 4. Friendly error for all_beds_occupied
        assert "床都被占" in coord._friendly_failure_zh("sleep:failed(all_beds_occupied)")
    finally:
        mem.close()

    # 5. Consistency lock blocks fake "跟我走" without real travel, allows travel on direct_reply,
    #    and stays silent while host is sleeping.
    coop = CoopState(autonomy="lively", clock=lambda: now)
    model = FakeModel(
        [
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "general",
                    "say": "好嘞，跟我走！",
                    "action": None,
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "general",
                    "say": "好嘞，跟我走！",
                    "action": {"skillId": "go_to_host", "params": {"range": 3}},
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "mode": "speak_and_or_propose",
                    "topic": "general",
                    "say": "好嘞，跟我走，回家啦！",
                    "action": {"skillId": "travel", "params": {"x": 42, "y": 65, "z": -20}},
                },
                ensure_ascii=False,
            ),
        ]
    )
    brain = ProactiveBrain(model_client=model, coop=coop, clock=lambda: now, wall_clock=lambda: now)
    obs = make_observation()

    d_none = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "带我回家"}], obs)
    assert d_none.action is None
    assert d_none.say and "跟我走" not in d_none.say

    d_dummy = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "带我回家"}], obs)
    assert d_dummy.action is None
    assert d_dummy.say and "跟我走" not in d_dummy.say

    d_real = brain.evaluate([{"kind": "social_cue", "code": "host_coop_request", "summary": "带我回家"}], obs)
    assert d_real.action is not None
    assert d_real.action.skill_id == "travel"
    assert d_real.say and "跟我走" in d_real.say

    obs_sleeping = make_observation()
    obs_sleeping["host"]["sleeping"] = True
    d_sleep = brain.evaluate([{"kind": "social_cue", "code": "host_sleeping", "summary": "玩家正在睡觉"}], obs_sleeping)
    assert d_sleep.mode == "silent"
    assert d_sleep.source == "host_sleeping"


def test_round15_p4_world_memory_sync_and_proactive_rejection_feedback(tmp_path):
    import asyncio
    from types import SimpleNamespace
    from mc_planner.arbiter.service import Coordinator, CoordinatorConfig
    from mc_planner.arbiter.checkpoint import CheckpointStore
    from mc_planner.arbiter.budget import BudgetLedger

    now = 400_000.0
    mem = WorldMemory(tmp_path / "world.db", clock=lambda: now)
    eval_calls = 0

    class CountingBrain:
        def evaluate(self, *args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            return ProactiveDecision(mode="silent", source="counting")

    fake_bridge = SimpleNamespace(
        observation=lambda: make_observation(),
        signals=lambda after=0, limit=20: {
            "nextCursor": 10,
            "signals": [
                {
                    "id": 10,
                    "kind": "coop_milestone",
                    "code": "world_memory_sync",
                    "summary": "sleep updated world memory",
                    "data": {
                        "taskId": "proactive-sleep-2",
                        "skillId": "sleep",
                        "data": {"action": "sleep", "position": {"x": 103, "y": 60, "z": 75}},
                    },
                }
            ],
        },
    )
    try:
        coord = Coordinator(
            config=CoordinatorConfig(proactive_enabled=True, proactive_poll_s=0.2),
            bridge=fake_bridge,
            checkpoint=CheckpointStore(tmp_path / "cp.json"),
            runner=SimpleNamespace(),
            budget=BudgetLedger(),
            world_memory=mem,
            proactive=CountingBrain(),
            clock=lambda: 100.0,
            wall_clock=lambda: now,
        )
        coord._last_signal_poll_mono = 0.0
        asyncio.run(coord._poll_proactive())
        home = mem.get_home()
        assert home is not None
        assert (int(home["x"]), int(home["y"]), int(home["z"])) == (103, 60, 75)
        assert eval_calls == 0, "world_memory_sync must not waste an LLM proactive turn"
    finally:
        mem.close()













