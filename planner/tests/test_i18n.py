"""Bilingual i18n unit tests for Planner (zh / en / auto)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from mc_planner.arbiter.budget import BudgetLedger
from mc_planner.arbiter.checkpoint import CheckpointStore
from mc_planner.arbiter.service import Coordinator, CoordinatorConfig
from mc_planner.coop_state import CoopState, classify_autonomy_toggle, classify_proposal_reply
from mc_planner.dialogue import Dialogue
from mc_planner.i18n import LanguageTracker, detect_message_lang, friendly_failure, parse_lang_mode
from mc_planner.proactive import ProactiveBrain
from mc_planner.world_memory import WorldMemory


def _obs(pos=(10.0, 64.0, 20.0)):
    return {
        "bot": {"position": {"x": pos[0], "y": pos[1], "z": pos[2]}, "health": 20, "food": 20, "dimension": "overworld"},
        "host": {"present": True, "username": "Player", "position": {"x": pos[0], "y": pos[1], "z": pos[2]}, "distance": 2.0},
        "inventory": [{"name": "iron_pickaxe", "count": 1}, {"name": "cooked_beef", "count": 4}],
        "entities": [],
        "currentTask": None,
        "world": {"dayPhase": "dusk", "nearbyInteractables": []},
    }


def test_language_tracker_auto_and_fixed_modes():
    assert parse_lang_mode("auto") == "auto"
    assert parse_lang_mode("en-US") == "en"
    assert parse_lang_mode("zh_CN") == "zh"
    assert detect_message_lang("where is home?") == "en"
    assert detect_message_lang("家在哪里") == "zh"
    assert detect_message_lang("666") is None

    tr = LanguageTracker("auto")
    assert tr.current() == "zh"
    assert tr.observe("hello there") == "en"
    assert tr.observe("...") == "en"
    assert tr.observe("帮我挖矿") == "zh"

    fixed = LanguageTracker("en")
    assert fixed.observe("你好") == "en"


def test_bilingual_local_dialogue_and_coop_classifiers():
    d = Dialogue()
    greet_en = d.local_reply("hello", _obs())
    assert greet_en and greet_en.startswith("Hey!")
    status_en = d.local_reply("how are you", _obs())
    assert status_en and "HP 20" in status_en
    inv_en = d.local_reply("what do you have", _obs())
    assert inv_en and "iron pickaxe" in inv_en

    assert classify_autonomy_toggle("quiet mode") == "obedient"
    assert classify_autonomy_toggle("lively mode") == "lively"
    assert classify_proposal_reply("sounds good") == "accept"
    assert classify_proposal_reply("never mind") == "reject"
    assert "pickaxe" in friendly_failure("missing_tool", "en")
    assert "镐子" in friendly_failure("missing_tool", "zh")


def test_bilingual_shortcuts_and_proactive_fallback(tmp_path):
    now = 5000.0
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
        # Switch to English automatically via English shortcut
        r_home = asyncio.run(coord._try_handle_coop_shortcut("remember this is our home", observation=_obs()))
        assert r_home and "Saved (10, 64, 20) as our home" in r_home
        assert coord.lang.current() == "en"

        r_goal = asyncio.run(coord._try_handle_coop_shortcut("short-term goal: craft iron armor"))
        assert r_goal and "craft iron armor" in r_goal

        r_drop = asyncio.run(coord._try_handle_coop_shortcut("cancel short-term goal"))
        assert r_drop and "Cleared goal" in r_drop

        # Proactive fallback respects active English language
        brain = ProactiveBrain(
            model_client=None,
            coop=CoopState(autonomy="lively", clock=lambda: now),
            world_memory=mem,
            lang_tracker=coord.lang,
            clock=lambda: now,
            wall_clock=lambda: now,
        )
        dec = brain.evaluate(
            [{"kind": "world_transition", "code": "phase_dusk", "summary": "dusk"}],
            _obs(),
        )
        assert dec.say and "Sun's" in dec.say
    finally:
        mem.close()
