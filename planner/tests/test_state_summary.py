"""State summary tests: bounded lines, omissions and focus helper."""

from __future__ import annotations

from mc_planner.arbiter.state_summary import (
    DEFAULT_MAX_TOKENS,
    MAX_CHAT,
    MAX_HOSTILES,
    MAX_INVENTORY,
    estimate_tokens,
    order_inventory_for_focus,
    summarize_observation,
)

from helpers import make_observation


def hostile(index: int) -> dict:
    return {
        "id": index,
        "name": f"zombie_{index}",
        "type": "mob",
        "category": "hostile",
        "position": {"x": float(index), "y": 64.0, "z": 0.0},
        "distance": float(index),
    }


def test_estimate_tokens_is_a_rough_character_estimate():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 4000) == 1000


def test_summary_contains_state_facts():
    text = summarize_observation(make_observation())
    assert "s-fake" in text
    assert "Companion" in text
    assert "生命 20" in text
    assert "饥饿 18" in text
    assert "主人 Player" in text
    assert "zombie" in text
    assert "oak_log x4" in text
    assert "装备：" in text
    assert "聊天 Player：过来" in text


def test_summary_marks_unknown_fire_state_explicitly():
    observation = make_observation()
    observation["bot"]["onFire"] = None
    assert "着火未知" in summarize_observation(observation)


def test_summary_limits_hostiles_to_six():
    observation = make_observation()
    observation["entities"] = [hostile(index) for index in range(1, 10)]
    text = summarize_observation(observation)
    first_line = [line for line in text.splitlines() if line.startswith("敌对")][0]
    assert "敌对 9" in first_line
    assert first_line.count("zombie_") == MAX_HOSTILES
    assert "(+3个)" in first_line


def test_summary_limits_inventory_to_twelve_stacks():
    observation = make_observation()
    observation["inventory"] = [
        {"name": f"item_{index}", "count": index + 1} for index in range(15)
    ]
    text = summarize_observation(observation)
    inventory_line = [line for line in text.splitlines() if line.startswith("背包")][0]
    assert inventory_line.count("item_") == MAX_INVENTORY
    assert "(+3栈)" in inventory_line


def test_summary_limits_chat_to_five_lines_and_notes_omission():
    observation = make_observation()
    observation["chat"] = [
        {"ts": index, "username": "Player", "message": f"msg{index}"} for index in range(8)
    ]
    text = summarize_observation(observation)
    assert "msg7" in text and "msg3" in text
    assert "msg2" not in text
    assert "省略较早 3 条" in text
    assert sum(1 for line in text.splitlines() if line.startswith("聊天 Player：")) == MAX_CHAT


def test_long_lines_are_truncated_with_an_omission_note():
    observation = make_observation()
    observation["chat"] = [{"ts": 1, "username": "Player", "message": "x" * 500}]
    text = summarize_observation(observation)
    chat_line = [line for line in text.splitlines() if line.startswith("聊天")][0]
    assert "…(+" in chat_line
    assert len(chat_line) <= 200


def test_current_task_is_reported():
    observation = make_observation()
    observation["currentTask"] = {
        "taskId": "task-1",
        "skillId": "follow",
        "startedAt": 1,
        "priority": 3,
        "origin": "plan",
    }
    text = summarize_observation(observation)
    assert "当前任务 follow" in text


def test_missing_observation_is_explicit():
    assert "没有可用的游戏快照" in summarize_observation(None)
    assert "没有可用的游戏快照" in summarize_observation({} | {"bot": None})


def test_empty_hostiles_and_inventory_are_explicit():
    observation = make_observation()
    observation["entities"] = []
    observation["inventory"] = []
    text = summarize_observation(observation)
    assert "敌对 0" in text
    assert "背包 0 栈：空" in text


def test_focus_items_helper_puts_matching_items_first():
    inventory = [
        {"name": "dirt", "count": 64},
        {"name": "oak_log", "count": 3},
        {"name": "cobblestone", "count": 10},
    ]
    ordered = order_inventory_for_focus(inventory, ["oak_log"])
    assert [stack["name"] for stack in ordered] == ["oak_log", "dirt", "cobblestone"]


def test_focus_items_helper_is_a_noop_without_focus():
    inventory = [{"name": "dirt", "count": 1}, {"name": "oak_log", "count": 2}]
    assert order_inventory_for_focus(inventory, None) == inventory
    assert order_inventory_for_focus(inventory, []) == inventory


def test_summary_focus_is_not_wired_by_default():
    observation = make_observation()
    observation["inventory"] = [
        {"name": "dirt", "count": 64},
        {"name": "oak_log", "count": 3},
    ]
    text = summarize_observation(observation)
    inventory_line = [line for line in text.splitlines() if line.startswith("背包")][0]
    assert inventory_line.index("dirt") < inventory_line.index("oak_log")


def test_token_budget_truncates_with_a_note():
    observation = make_observation()
    observation["chat"] = [
        {"ts": index, "username": "Player", "message": "y" * 400} for index in range(5)
    ]
    text = summarize_observation(observation, max_tokens=60)
    assert "摘要已截断" in text
    assert estimate_tokens(text) <= 60
