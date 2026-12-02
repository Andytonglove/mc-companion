"""Goal parsing, coverage and post-done verification tests."""

from __future__ import annotations

import pytest

from mc_planner.goals import (
    GoalVerification,
    coverage,
    goal_for_prompt,
    item_matches,
    parse_chinese_number,
    parse_goal,
    verify_goal,
)
from mc_planner.protocol import is_int

from helpers import default_data_for, make_observation


def steps(*pairs):
    return [{"skillId": skill, "params": params} for skill, params in pairs]


def plan_doc(step_docs, status="done"):
    return {
        "schemaVersion": "1",
        "planId": "plan-x",
        "status": status,
        "revision": 2,
        "steps": step_docs,
    }


def step_doc(skill, params, data=None, *, step_status="success", result_status=None, task_id=None):
    task_id = task_id or f"plan-x-s{step_doc.counter}"
    step_doc.counter += 1
    result = {
        "taskId": task_id,
        "skillId": skill,
        "status": result_status or step_status,
        "durationMs": 3,
        "effectState": "known",
        "data": data if data is not None else default_data_for(skill, params),
    }
    return {
        "taskId": task_id,
        "skillId": skill,
        "params": params,
        "status": step_status,
        "result": result,
    }


step_doc.counter = 0


@pytest.fixture(autouse=True)
def _reset_counter():
    step_doc.counter = 0
    yield


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence,kind",
    [
        ("看看背包", "inventory"),
        ("背包里有什么", "inventory"),
        ("给我3个木板", "give"),
        ("丢弃5个圆石", "drop"),
        ("采集4个橡木原木", "collect"),
        ("帮我合成一把木剑", "craft"),
        ("把工作台放我旁边", "place"),
        ("过来", "go_to_host"),
        ("到我这边来", "go_to_host"),
        ("到我这里来", "go_to_host"),
        ("跟随我10秒", "follow"),
        ("挖5块石头", "mine"),
        ("装备铁头盔", "equip"),
        ("打3只僵尸", "attack"),
        ("建一个小屋", "build"),
        ("盖个房子", "build"),
    ],
)
def test_template_recognises_intent(sentence, kind):
    goal = parse_goal(sentence)
    assert [target.kind for target in goal.targets] == [kind], goal.targets
    assert goal.unresolved == []
    assert goal.unsupported == []


def test_give_details():
    goal = parse_goal("给我3个木板")
    target = goal.targets[0]
    assert target.item == "planks"
    assert target.count == 3
    assert target.all is False
    assert target.recipient == "host"


def test_give_all_has_no_count():
    goal = parse_goal("给我全部原木")
    target = goal.targets[0]
    assert target.all is True
    assert target.count is None


def test_drop_details():
    target = parse_goal("丢弃5个圆石").targets[0]
    assert target.kind == "drop" and target.item == "cobblestone" and target.count == 5


def test_collect_wood_details():
    target = parse_goal("采集4个橡木原木").targets[0]
    assert target.kind == "collect" and target.item == "oak_log" and target.count == 4


def test_craft_details():
    target = parse_goal("帮我合成一把木剑").targets[0]
    assert target.kind == "craft" and target.item == "wooden_sword" and target.count == 1


def test_generic_planks_craft_is_recognised():
    target = parse_goal("合成4个木板").targets[0]
    assert target.kind == "craft" and target.item == "planks" and target.count == 4


def test_place_details():
    target = parse_goal("把工作台放我旁边").targets[0]
    assert target.kind == "place" and target.item == "crafting_table"


def test_follow_duration_and_distance():
    target = parse_goal("跟随我10秒").targets[0]
    assert target.duration_ms == 10000
    target = parse_goal("跟着我5米").targets[0]
    assert target.distance == 5


def test_mine_stone_details():
    target = parse_goal("挖5块石头").targets[0]
    assert target.kind == "mine" and target.item == "stone" and target.count == 5


def test_equip_slot_inference():
    target = parse_goal("装备铁头盔").targets[0]
    assert target.item == "iron_helmet" and target.slot == "head"
    target = parse_goal("穿上铁靴子").targets[0]
    assert target.item == "iron_boots" and target.slot == "feet"


def test_attack_details():
    target = parse_goal("打3只僵尸").targets[0]
    assert target.kind == "attack" and target.mob == "zombie" and target.count == 3


def test_attack_generic_hostile():
    target = parse_goal("打怪").targets[0]
    assert target.kind == "attack" and target.mob == "hostile"


def test_build_details():
    target = parse_goal("建一个小屋").targets[0]
    assert target.kind == "build"
    assert target.blueprint == "hut_5x5"


def test_compound_sentence_yields_all_targets():
    goal = parse_goal("采集4个橡木原木然后合成4个木板")
    assert [target.kind for target in goal.targets] == ["collect", "craft"]
    assert goal.targets[0].item == "oak_log"
    assert goal.targets[1].item == "planks"


def test_chinese_numerals():
    assert parse_chinese_number("三") == 3
    assert parse_chinese_number("十二") == 12
    assert parse_chinese_number("二十") == 20
    assert parse_chinese_number("二十四") == 24
    assert parse_chinese_number("一百") == 100
    assert parse_chinese_number("many") is None
    assert parse_goal("采三根原木").targets[0].count == 3


@pytest.mark.parametrize(
    "sentence,label",
    [
        ("传送我到天上", "传送"),
        ("让我飞过去", "飞行"),
        ("给剑附魔", "附魔"),
        ("熔炼铁矿石", "熔炼"),
        ("建一座城堡", "复杂建筑/红石"),
        ("给我一把金剑", "金/下界合金工具护甲"),
    ],
)
def test_unsupported_requests_are_reported_not_planned(sentence, label):
    goal = parse_goal(sentence)
    assert label in goal.unsupported
    assert all(target.kind not in ("craft",) for target in goal.targets)


def test_unknown_sentence_is_unresolved():
    goal = parse_goal("随便来点什么")
    assert goal.targets == []
    assert goal.unresolved
    assert goal.read_only is False


def test_unknown_item_in_give_is_unresolved():
    goal = parse_goal("给我3个宇宙飞船")
    assert goal.targets == []
    assert goal.unresolved


def test_inventory_is_read_only():
    goal = parse_goal("看看背包")
    assert goal.read_only
    assert not goal.has_body_target


def test_goal_spec_exposes_the_original_sentence():
    goal = parse_goal("采集4个橡木原木")
    assert goal.original == "采集4个橡木原木"
    assert goal.sentence == goal.original


def test_goal_for_prompt_lists_targets_and_gaps():
    goal = parse_goal("采集4个原木然后传送走")
    text = goal_for_prompt(goal)
    assert "collect" in text
    assert "不支持" in text


# ---------------------------------------------------------------------------
# Item matching (wood types are exact; logs != planks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "goal_item,plan_item,expected",
    [
        ("logs", "oak_log", True),
        ("logs", "oak_planks", False),
        ("planks", "oak_planks", True),
        ("planks", "oak_log", False),
        ("oak_log", "oak_log", True),
        ("oak_log", "spruce_log", False),
        ("oak_log", "oak_planks", False),
        ("oak_planks", "oak_planks", True),
        ("oak_planks", "spruce_planks", False),
        (None, "anything", True),
    ],
)
def test_item_matches_wood_rules(goal_item, plan_item, expected):
    assert item_matches(goal_item, plan_item) is expected


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def test_coverage_accepts_matching_collect():
    goal = parse_goal("采集4个橡木原木")
    report = coverage(goal, steps(("collect_blocks", {"block": "oak_log", "count": 4})))
    assert report.covered and report.submittable
    assert report.describe_missing() == ""


@pytest.mark.parametrize(
    "skill,params",
    [
        ("collect_blocks", {"block": "oak_log", "count": 3}),
        ("collect_blocks", {"block": "oak_planks", "count": 4}),
        ("collect_blocks", {"block": "oak_log"}),
    ],
)
def test_coverage_rejects_insufficient_collect(skill, params):
    goal = parse_goal("采集4个橡木原木")
    report = coverage(goal, steps((skill, params)))
    assert not report.covered
    assert len(report.missing) == 1


def test_coverage_accepts_safe_miner_for_gathering_target():
    goal = parse_goal("采集4个橡木原木")
    report = coverage(goal, steps(("mine_blocks", {"block": "oak_log", "count": 4})))
    assert report.covered


def test_coverage_rejects_wrong_craft_item_and_count():
    goal = parse_goal("合成4个云杉木板")
    assert coverage(goal, steps(("craft_item", {"item": "spruce_planks", "count": 4}))).covered
    assert not coverage(goal, steps(("craft_item", {"item": "oak_planks", "count": 4}))).covered
    assert not coverage(goal, steps(("craft_item", {"item": "spruce_planks", "count": 2}))).covered


def test_coverage_accepts_any_planks_for_generic_planks():
    goal = parse_goal("合成4个木板")
    assert coverage(goal, steps(("craft_item", {"item": "birch_planks", "count": 4}))).covered


def test_coverage_place_is_not_a_build_nor_a_walk():
    goal = parse_goal("建一个小屋")
    assert not coverage(goal, steps(("place_block", {"block": "crafting_table"}))).covered
    assert not coverage(goal, steps(("go_to_host", {}))).covered
    assert coverage(goal, steps(("build_shelter", {"blueprint": "hut_5x5"}))).covered


def test_coverage_build_material_is_exact():
    goal = parse_goal("用圆石建一个小屋")
    assert coverage(goal, steps(("build_shelter", {"blueprint": "hut_5x5", "material": "cobblestone"}))).covered
    assert not coverage(
        goal, steps(("build_shelter", {"blueprint": "hut_5x5", "material": "oak_planks"}))
    ).covered


def test_coverage_give_requires_transfer_skill_and_count():
    goal = parse_goal("给我3个木板")
    assert coverage(goal, steps(("give_item", {"item": "oak_planks", "count": 3}))).covered
    assert not coverage(goal, steps(("give_item", {"item": "oak_planks", "count": 2}))).covered
    assert not coverage(goal, steps(("drop_item", {"item": "oak_planks", "count": 3}))).covered
    assert not coverage(goal, steps(("give_item", {"item": "oak_log", "count": 3}))).covered


def test_coverage_give_default_count_matches_one():
    goal = parse_goal("给我一个木板")
    assert coverage(goal, steps(("give_item", {"item": "oak_planks"}))).covered


def test_coverage_follow_requires_duration_when_requested():
    goal = parse_goal("跟随我10秒")
    assert coverage(goal, steps(("follow", {"durationMs": 10000}))).covered
    assert not coverage(goal, steps(("follow", {"durationMs": 5000}))).covered


def test_coverage_attack_requires_mob_and_count():
    goal = parse_goal("打3只僵尸")
    assert coverage(goal, steps(("attack_mob", {"target": "zombie", "count": 3}))).covered
    assert not coverage(goal, steps(("attack_mob", {"target": "skeleton", "count": 3}))).covered
    assert not coverage(goal, steps(("attack_mob", {"target": "zombie", "count": 2}))).covered


def test_coverage_equip():
    goal = parse_goal("装备铁头盔")
    assert coverage(goal, steps(("equip_item", {"item": "iron_helmet"}))).covered
    assert not coverage(goal, steps(("equip_item", {"item": "iron_chestplate"}))).covered


def test_coverage_inventory():
    goal = parse_goal("看看背包")
    assert coverage(goal, steps(("inventory", {}))).covered
    assert not coverage(goal, steps(("follow", {}))).covered


def test_coverage_go_to_host_distance():
    goal = parse_goal("靠近我3米")
    assert coverage(goal, steps(("go_to_host", {"range": 2}))).covered
    assert not coverage(goal, steps(("go_to_host", {"range": 5}))).covered


def test_coverage_notes_unknown_and_unsupported():
    goal = parse_goal("采集4个原木然后传送走")
    report = coverage(goal, steps(("collect_blocks", {"block": "oak_log", "count": 4})))
    assert report.covered  # a legal sub-plan may still be submitted
    assert report.submittable
    assert any("不支持" in note for note in report.notes)


def test_coverage_does_not_reuse_one_step_for_two_targets():
    goal = parse_goal("采集2个原木然后采集3个原木")
    report = coverage(goal, steps(("collect_blocks", {"block": "oak_log", "count": 5})))
    assert not report.covered


# ---------------------------------------------------------------------------
# Post-done verification
# ---------------------------------------------------------------------------


def test_give_delivery_verified_with_item_count_recipient():
    goal = parse_goal("给我3个木板")
    plan = plan_doc(
        [
            step_doc(
                "give_item",
                {"item": "oak_planks", "count": 3},
                {
                    "kind": "delivered",
                    "item": "oak_planks",
                    "requestedCount": 3,
                    "deliveredCount": 3,
                    "recipient": "Player",
                },
            )
        ]
    )
    verification = verify_goal(goal, plan, observation=make_observation())
    assert verification.complete
    assert verification.announcement().startswith("完成了：")


def test_give_partial_count_not_complete():
    goal = parse_goal("给我3个木板")
    plan = plan_doc(
        [
            step_doc(
                "give_item",
                {"item": "oak_planks", "count": 3},
                {
                    "kind": "delivered",
                    "item": "oak_planks",
                    "deliveredCount": 2,
                    "recipient": "Player",
                },
            )
        ]
    )
    verification = verify_goal(goal, plan, observation=make_observation())
    assert not verification.complete
    assert "未能确认" in verification.announcement()


def test_give_wrong_recipient_fails():
    goal = parse_goal("给我3个木板")
    plan = plan_doc(
        [
            step_doc(
                "give_item",
                {"item": "oak_planks", "count": 3},
                {
                    "kind": "delivered",
                    "item": "oak_planks",
                    "deliveredCount": 3,
                    "recipient": "SomeoneElse",
                },
            )
        ]
    )
    assert not verify_goal(goal, plan, observation=make_observation()).complete


def test_give_missing_recipient_fails():
    goal = parse_goal("给我3个木板")
    plan = plan_doc(
        [
            step_doc(
                "give_item",
                {"item": "oak_planks", "count": 3},
                {"kind": "delivered", "item": "oak_planks", "deliveredCount": 3},
            )
        ]
    )
    assert not verify_goal(goal, plan, observation=make_observation()).complete


def test_drop_verified_by_inventory_decrease_evidence():
    goal = parse_goal("丢弃5个圆石")
    plan = plan_doc(
        [
            step_doc(
                "drop_item",
                {"item": "cobblestone", "count": 5},
                {"kind": "dropped", "item": "cobblestone", "droppedCount": 5},
            )
        ]
    )
    assert verify_goal(goal, plan).complete


def test_collect_verified_by_collected_count():
    goal = parse_goal("采集4个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 4},
            )
        ]
    )
    assert verify_goal(goal, plan).complete


def test_collect_partial_does_not_verify():
    goal = parse_goal("采集4个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 3},
            )
        ]
    )
    assert not verify_goal(goal, plan).complete


def test_failed_step_does_not_verify_even_if_plan_status_is_done():
    goal = parse_goal("采集4个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 4},
                step_status="failed",
                result_status="failed",
            )
        ]
    )
    verification = verify_goal(goal, plan)
    assert not verification.complete
    assert conversation_reason_contains(verification, "不是 success")


def conversation_reason_contains(verification: GoalVerification, needle: str) -> bool:
    return any(needle in finding.reason for finding in verification.findings)


def test_craft_recipe_overproduction_is_accepted():
    goal = parse_goal("合成4个木板")
    plan = plan_doc(
        [
            step_doc(
                "craft_item",
                {"item": "oak_planks", "count": 4},
                {"kind": "crafted", "item": "oak_planks", "actualCount": 8},
            )
        ]
    )
    assert verify_goal(goal, plan).complete


def test_craft_below_target_fails():
    goal = parse_goal("合成4个木板")
    plan = plan_doc(
        [
            step_doc(
                "craft_item",
                {"item": "oak_planks", "count": 4},
                {"kind": "crafted", "item": "oak_planks", "actualCount": 2},
            )
        ]
    )
    assert not verify_goal(goal, plan).complete


def test_inventory_snapshot_alone_does_not_prove_a_craft():
    goal = parse_goal("合成4个木板")
    plan = plan_doc(
        [
            step_doc(
                "craft_item",
                {"item": "oak_planks", "count": 4},
                {"kind": "inventory", "items": [{"name": "oak_planks", "count": 4}]},
            )
        ]
    )
    observation = make_observation(
        inventory=[{"name": "oak_planks", "count": 99}]
    )
    verification = verify_goal(goal, plan, observation=observation)
    assert not verification.complete
    assert conversation_reason_contains(verification, "crafted")


def test_place_accepts_created_or_existing_table():
    goal = parse_goal("把工作台放我旁边")
    created = plan_doc(
        [
            step_doc(
                "place_block",
                {"block": "crafting_table"},
                {"kind": "placed", "block": "crafting_table", "created": True},
            )
        ]
    )
    existing = plan_doc(
        [
            step_doc(
                "place_block",
                {"block": "crafting_table"},
                {"kind": "placed", "block": "crafting_table", "created": False, "existing": True},
            )
        ]
    )
    unconfirmed = plan_doc(
        [
            step_doc(
                "place_block",
                {"block": "crafting_table"},
                {"kind": "placed", "block": "crafting_table", "created": False},
            )
        ]
    )
    assert verify_goal(goal, created).complete
    assert verify_goal(goal, existing).complete
    assert not verify_goal(goal, unconfirmed).complete


def test_follow_and_go_to_host_verification():
    follow_goal = parse_goal("跟随我10秒")
    follow_plan = plan_doc([step_doc("follow", {"durationMs": 10000}, {"kind": "followed"})])
    assert verify_goal(follow_goal, follow_plan).complete
    arrive_goal = parse_goal("靠近我3米")
    arrive_plan = plan_doc([step_doc("go_to_host", {"range": 2}, {"kind": "arrived", "distance": 1.4})])
    assert verify_goal(arrive_goal, arrive_plan).complete
    far_plan = plan_doc([step_doc("go_to_host", {"range": 2}, {"kind": "arrived", "distance": 4.0})])
    assert not verify_goal(arrive_goal, far_plan).complete


def test_equip_verification():
    goal = parse_goal("装备铁头盔")
    plan = plan_doc(
        [
            step_doc(
                "equip_item",
                {"item": "iron_helmet"},
                {"kind": "equipped", "equipment": {"head": "iron_helmet"}},
            )
        ]
    )
    assert verify_goal(goal, plan).complete
    wrong = plan_doc(
        [
            step_doc(
                "equip_item",
                {"item": "iron_helmet"},
                {"kind": "equipped", "equipment": {"head": "iron_chestplate"}},
            )
        ]
    )
    assert not verify_goal(goal, wrong).complete


def test_attack_verification_requires_same_entity_kill_evidence():
    goal = parse_goal("打3只僵尸")
    plan = plan_doc(
        [
            step_doc(
                "attack_mob",
                {"target": "zombie", "count": 3},
                {
                    "kind": "combat",
                    "killed": [
                        {"id": 1, "name": "zombie"},
                        {"id": 2, "name": "zombie"},
                        {"id": 3, "name": "zombie"},
                    ],
                },
            )
        ]
    )
    assert verify_goal(goal, plan).complete
    partial = plan_doc(
        [
            step_doc(
                "attack_mob",
                {"target": "zombie", "count": 3},
                {"kind": "combat", "killed": [{"id": 1, "name": "zombie"}]},
            )
        ]
    )
    assert not verify_goal(goal, partial).complete


def test_build_verification_requires_all_world_counts():
    goal = parse_goal("建一个小屋")
    full = plan_doc(
        [
            step_doc(
                "build_shelter",
                {"blueprint": "hut_5x5"},
                {
                    "kind": "built",
                    "complete": True,
                    "worldCounts": {
                        "blocks": 68,
                        "roof": 25,
                        "base": 25,
                        "interiorAir": 27,
                        "doorway": 2,
                        "windows": 3,
                    },
                },
            )
        ]
    )
    assert verify_goal(goal, full).complete
    missing_roof = plan_doc(
        [
            step_doc(
                "build_shelter",
                {"blueprint": "hut_5x5"},
                {
                    "kind": "built",
                    "complete": True,
                    "worldCounts": {
                        "blocks": 68,
                        "roof": 24,
                        "base": 25,
                        "interiorAir": 27,
                        "doorway": 2,
                        "windows": 3,
                    },
                },
            )
        ]
    )
    assert not verify_goal(goal, missing_roof).complete
    incomplete_flag = plan_doc(
        [
            step_doc(
                "build_shelter",
                {"blueprint": "hut_5x5"},
                {"kind": "built", "complete": False, "worldCounts": {}},
            )
        ]
    )
    assert not verify_goal(goal, incomplete_flag).complete


def test_non_done_plan_cannot_verify():
    goal = parse_goal("采集4个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 4},
            )
        ],
        status="running",
    )
    verification = verify_goal(goal, plan)
    assert not verification.complete
    assert any("done" in note for note in verification.notes)


def test_unsupported_clause_prevents_full_completion_announcement():
    goal = parse_goal("采集4个原木然后带我传送")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 4},
            )
        ]
    )
    verification = verify_goal(goal, plan)
    assert verification.verified_targets
    assert not verification.complete
    message = verification.announcement()
    assert "完成了：" not in message
    assert "不支持" in message


def test_unresolved_clause_prevents_full_completion_announcement():
    goal = parse_goal("采集4个原木然后随便来点什么")
    assert goal.unresolved
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {"kind": "collected", "block": "oak_log", "collected": 4},
            )
        ]
    )
    verification = verify_goal(goal, plan)
    assert verification.verified_targets
    assert not verification.complete
    assert "未识别" in verification.announcement()


def test_inventory_item_filter_is_verified_from_result_items():
    goal = parse_goal("背包里有几个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "inventory",
                {},
                {
                    "kind": "inventory",
                    "items": [{"name": "oak_log", "count": 3}],
                    "totalCount": 3,
                },
            )
        ]
    )
    assert verify_goal(goal, plan).complete
    wrong = plan_doc(
        [
            step_doc(
                "inventory",
                {},
                {
                    "kind": "inventory",
                    "items": [{"name": "dirt", "count": 3}],
                    "totalCount": 3,
                },
            )
        ]
    )
    assert not verify_goal(goal, wrong).complete


def test_verification_marks_observation_checked():
    goal = parse_goal("看看背包")
    plan = plan_doc([step_doc("inventory", {}, {"kind": "inventory", "totalCount": 3})])
    assert verify_goal(goal, plan).observation_checked is False
    assert verify_goal(goal, plan, observation=make_observation()).observation_checked is True


def test_unknown_effect_state_is_inconclusive():
    goal = parse_goal("采集4个橡木原木")
    plan = plan_doc(
        [
            step_doc(
                "collect_blocks",
                {"block": "oak_log", "count": 4},
                {
                    "kind": "collected",
                    "block": "oak_log",
                    "collected": 4,
                    "effectState": "unknown",
                },
            )
        ]
    )
    # effectState lives on the TaskResult, not inside data.
    plan["steps"][0]["result"]["effectState"] = "unknown"
    verification = verify_goal(goal, plan)
    assert not verification.complete
    assert "unknown" in verification.announcement()


def test_transform_craft_sentence_counts_the_output():
    """把 N 个原木做成木板 asks for N*4 NEW planks (1.21.6 recipe ratio)."""
    goal = parse_goal("把 4 个橡木原木做成木板")
    assert not goal.unresolved
    assert len(goal.targets) == 1
    target = goal.targets[0]
    assert (target.kind, target.item, target.count) == ("craft", "planks", 16)

    status = {
        "status": "done",
        "steps": [
            {
                "taskId": "t1",
                "skillId": "craft_item",
                "params": {"item": "oak_planks", "count": 16},
                "status": "success",
                "result": {
                    "taskId": "t1",
                    "skillId": "craft_item",
                    "status": "success",
                    "durationMs": 10,
                    "effectState": "known",
                    "data": {"kind": "crafted", "item": "oak_planks", "actualCount": 16},
                },
            }
        ],
    }
    verification = verify_goal(goal, status)
    assert verification.complete is True


def test_drop_accepts_selector_when_item_field_is_absent():
    goal = parse_goal("把木剑丢地上")
    status = {
        "status": "done",
        "steps": [
            {
                "taskId": "t1",
                "skillId": "drop_item",
                "params": {"item": "wooden_sword", "count": 1},
                "status": "success",
                "result": {
                    "taskId": "t1",
                    "skillId": "drop_item",
                    "status": "success",
                    "durationMs": 10,
                    "effectState": "known",
                    "data": {
                        "kind": "dropped",
                        "requestedCount": 1,
                        "droppedCount": 1,
                        "selector": "wooden_sword",
                        "items": [{"name": "wooden_sword", "count": 1}],
                    },
                },
            }
        ],
    }
    verification = verify_goal(goal, status)
    assert verification.complete is True, verification.findings


def test_place_accepts_fangxia_wording():
    goal = parse_goal("放下工作台")
    assert not goal.unresolved
    assert [(t.kind, t.item) for t in goal.targets] == [("place", "crafting_table")]


def test_compound_drop_inherits_the_previous_item():
    goal = parse_goal("做个木斧然后扔地上")
    assert not goal.unresolved
    assert [(t.kind, t.item) for t in goal.targets] == [
        ("craft", "wooden_axe"),
        ("drop", "wooden_axe"),
    ]


def test_bare_reng_counts_as_drop():
    goal = parse_goal("木斧扔地上")
    assert not goal.unresolved
    assert [(t.kind, t.item) for t in goal.targets] == [("drop", "wooden_axe")]


def test_toolbench_alias_and_zao_verb():
    goal = parse_goal("给我造个工具台")
    assert [(t.kind, t.item) for t in goal.targets] == [("craft", "crafting_table")]


def test_place_near_host_without_an_item():
    goal = parse_goal("放我边上")
    assert [(t.kind, t.item) for t in goal.targets] == [("place", "crafting_table")]


def test_gather_phrase_with_give_framing():
    goal = parse_goal("给我采点木头")
    assert [(t.kind, t.item) for t in goal.targets] == [("collect", "logs")]


def test_removing_placed_blocks_is_reported_unsupported():
    goal = parse_goal("把所有的工具台都收起来")
    assert goal.targets == []
    assert "拆除/回收方块" in goal.unsupported
