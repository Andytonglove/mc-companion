

def test_plan_prompt_carries_the_verb_mapping_and_goal_list():
    from mc_planner.planner import build_plan_messages

    messages = build_plan_messages(
        request_text="做个工作台",
        summary="summary",
        skills_text="craft_item",
        goal_text="- craft crafting_table x1（原文：做个工作台）",
    )
    system = messages[0]["content"]
    user = messages[1]["content"]
    assert "craft_item" in system and "place_block" in system
    assert "即使背包里已有该物品" in system
    assert "目标（每个都必须覆盖）" in user
    assert "craft crafting_table x1" in user
