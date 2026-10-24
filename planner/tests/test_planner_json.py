"""Strict plan parsing, prompt construction and LlmPlanner tests."""

from __future__ import annotations

import json
import time

import pytest

from mc_planner.model_client import ModelResult, ModelTransportError
from mc_planner.planner import (
    SYSTEM_PROMPT,
    LlmPlanner,
    PlanParseError,
    build_plan_messages,
    build_plan_steps,
    format_skills,
    parse_plan_steps,
)
from mc_planner.protocol import skill_catalog_summary

FUTURE = time.monotonic() + 60.0


def ok_plan(*steps):
    return json.dumps(list(steps), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Accepted shapes
# ---------------------------------------------------------------------------


def test_single_step_array_is_accepted():
    steps = parse_plan_steps('[{"skill_id":"inventory","params":{}}]')
    assert len(steps) == 1
    assert steps[0].skill_id == "inventory"


def test_zero_steps_are_legal():
    assert parse_plan_steps("[]") == []


def test_four_steps_are_accepted():
    steps = parse_plan_steps(
        ok_plan(
            {"skill_id": "collect_blocks", "params": {"block": "oak_log", "count": 2}},
            {"skill_id": "craft_item", "params": {"item": "oak_planks", "count": 4}},
            {"skill_id": "place_block", "params": {"block": "crafting_table"}},
            {"skill_id": "follow", "params": {"durationMs": 5000}},
        )
    )
    assert len(steps) == 4


def test_fenced_json_block_is_accepted():
    text = '```json\n[{"skillId":"inventory","params":{}}]\n```'
    steps = parse_plan_steps(text)
    assert steps[0].skill_id == "inventory"


def test_plain_fence_without_language_is_accepted():
    text = '```\n[{"skill_id":"follow","params":{"durationMs":1000}}]\n```'
    assert parse_plan_steps(text)[0].skill_id == "follow"


def test_reason_is_optional_and_preserved():
    steps = parse_plan_steps('[{"skill_id":"inventory","params":{},"reason":"查背包"}]')
    assert steps[0].reason == "查背包"


def test_normalisation_strips_block_namespace_and_int_strings():
    steps = parse_plan_steps(
        '[{"skill_id":"collect_blocks","params":{"block":"minecraft:oak_log","count":"2"}}]'
    )
    assert steps[0].params == {"block": "oak_log", "count": 2}


def test_numeric_item_string_is_not_coerced():
    steps = parse_plan_steps('[{"skill_id":"give_item","params":{"item":"123","count":"2"}}]')
    assert steps[0].params["item"] == "123"
    assert steps[0].params["count"] == 2


# ---------------------------------------------------------------------------
# Rejection matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,code",
    [
        ('', "empty"),
        ('   ', "empty"),
        ('好的：[]', "not_array"),
        ('[{"skill_id":"inventory","params":{}}] 以上', "invalid_json"),
        ('```json\n[{"skill_id":"inventory","params":{}}]\n```\n多余说明', "fence"),
        ('```json\n[]\n```\n```json\n[]\n```', "fence"),
        ('```json\n{"skill_id":"inventory"}\n```', "not_array"),
        ('{"skill_id":"inventory","params":{}}', "not_array"),
        ('[{"skill_id":"nope","params":{}}]', "unknown_skill"),
        ('[{"skill_id":"inventory","skillId":"inventory","params":{}}]', "skill_conflict"),
        ('[{"params":{}}]', "skill_missing"),
        ('[{"skill_id":"inventory","params":[]}]', "params_not_object"),
        ('["inventory"]', "step_not_object"),
        ('[{"skill_id":"inventory","params":{},"extra":1}]', "step_extra_field"),
        ('[{"skill_id":"inventory","params":{},"reason":"%s"}]' % ("x" * 201), "reason_invalid"),
        (
            '[{"skill_id":"inventory","params":{},"skill_id":"inventory"}]',
            "invalid_json",
        ),
        ('[{"skill_id":"inventory","params":{"count":NaN}}]', "invalid_json"),
        ('[{"skill_id":"inventory","params":{"count":Infinity}}]', "invalid_json"),
        ('[{"skill_id":"inventory","params":{"count":1e999}}]', "invalid_json"),
        (
            '[{"skill_id":"inventory","params":{}},{"skill_id":"inventory","params":{}},'
            '{"skill_id":"inventory","params":{}},{"skill_id":"inventory","params":{}},'
            '{"skill_id":"inventory","params":{}}]',
            "too_many_steps",
        ),
    ],
)
def test_invalid_answers_reject_the_whole_plan(text, code):
    with pytest.raises(PlanParseError) as info:
        parse_plan_steps(text)
    assert info.value.code == code


def test_duplicate_keys_inside_params_are_rejected():
    with pytest.raises(PlanParseError) as info:
        parse_plan_steps('[{"skill_id":"inventory","params":{"count":1,"count":2}}]')
    assert info.value.code == "invalid_json"


def test_duplicate_keys_inside_step_are_rejected():
    with pytest.raises(PlanParseError):
        parse_plan_steps('[{"skill_id":"inventory","skill_id":"inventory","params":{}}]')


def test_never_truncates_five_steps_to_four():
    text = ok_plan(*[{"skill_id": "inventory", "params": {}} for _ in range(5)])
    with pytest.raises(PlanParseError):
        parse_plan_steps(text)


# ---------------------------------------------------------------------------
# Steps / prompt / skills
# ---------------------------------------------------------------------------


def test_build_plan_steps_uses_stable_task_ids():
    parsed = parse_plan_steps(
        '[{"skill_id":"inventory","params":{}},{"skill_id":"follow","params":{"durationMs":1000}}]'
    )
    steps = build_plan_steps(parsed, "plan-abc")
    assert [step.task_id for step in steps] == ["plan-abc-s0", "plan-abc-s1"]
    assert steps[1].to_wire() == {
        "taskId": "plan-abc-s1",
        "skillId": "follow",
        "params": {"durationMs": 1000},
    }


def test_format_skills_uses_catalog_when_bridge_has_no_skills():
    text = format_skills(None)
    for skill_id in ("follow", "craft_item", "build_shelter", "give_item"):
        assert skill_id in text
    assert "参数" in text


def test_format_skills_prefers_bridge_payload_params_schema():
    payload = {
        "skills": [
            {
                "id": "collect_blocks",
                "title": "采集",
                "description": "采集方块",
                "paramsSchema": {
                    "type": "object",
                    "properties": {
                        "block": {"type": "string"},
                        "count": {"type": "integer", "minimum": 1, "maximum": 256},
                    },
                },
            }
        ]
    }
    text = format_skills(payload)
    assert "collect_blocks" in text
    assert "count:integer(>=1,<=256)" in text
    assert "follow" not in text


def test_format_skills_truncates_very_long_catalogues():
    skills = {
        "skills": [
            {"id": f"skill_{index}", "title": "x", "description": "y" * 200}
            for index in range(100)
        ]
    }
    text = format_skills(skills, limit_chars=300)
    assert len(text) <= 300 + 20
    assert "截断" in text


def test_system_prompt_states_the_hard_constraints():
    assert "0 到 4 步" in SYSTEM_PROMPT
    assert "木板" in SYSTEM_PROMPT and "原木" in SYSTEM_PROMPT
    assert "空数组" in SYSTEM_PROMPT
    assert "durationMs" in SYSTEM_PROMPT


def test_build_plan_messages_includes_state_skills_and_request():
    messages = build_plan_messages(
        request_text="采集4个原木",
        summary="Bot 状态",
        skills_text="- collect_blocks",
        hint="judge choice=collect_blocks",
    )
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    content = messages[1]["content"]
    assert "Bot 状态" in content
    assert "collect_blocks" in content
    assert "采集4个原木" in content
    assert "judge choice=collect_blocks" in content
    assert "数据" in content


# ---------------------------------------------------------------------------
# LlmPlanner
# ---------------------------------------------------------------------------


class FakeModelClient:
    def __init__(self, *, content="[]", error=None):
        self.content = content
        self.error = error
        self.calls = []

    def complete(self, messages, *, max_tokens, deadline, temperature=0.0, max_attempts=None):
        self.calls.append(
            {
                "messages": messages,
                "max_tokens": max_tokens,
                "deadline": deadline,
                "max_attempts": max_attempts,
            }
        )
        if self.error is not None:
            raise self.error
        return ModelResult(
            content=self.content,
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            latency_ms=12.0,
            attempts=max_attempts or 1,
            model="test-model",
            status_code=200,
            raw={"chargedUsd": 0.002},
        )


class FakeClock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def test_llm_planner_success_uses_700_tokens_and_reports_usage():
    client = FakeModelClient(content='[{"skill_id":"inventory","params":{}}]')
    planner = LlmPlanner(client)
    result = planner.plan(
        request_text="看看背包",
        summary="s",
        skills=None,
        deadline=FUTURE,
    )
    assert result.ok and [step.skill_id for step in result.steps] == ["inventory"]
    assert result.attempts == 2
    assert result.usage["prompt_tokens"] == 10
    assert result.cost_usd == pytest.approx(0.002)
    assert client.calls[0]["max_tokens"] == 700


def test_llm_planner_passes_remaining_attempt_budget():
    client = FakeModelClient()
    planner = LlmPlanner(client)
    planner.plan(request_text="x", summary="s", skills=None, deadline=FUTURE, max_attempts=1)
    assert client.calls[0]["max_attempts"] == 1


def test_llm_planner_empty_plan_is_ok_and_empty():
    planner = LlmPlanner(FakeModelClient(content="[]"))
    result = planner.plan(request_text="x", summary="s", deadline=FUTURE)
    assert result.ok and result.empty


def test_llm_planner_rejects_bad_json_without_retrying():
    client = FakeModelClient(content="not json")
    planner = LlmPlanner(client)
    result = planner.plan(request_text="x", summary="s", deadline=FUTURE)
    assert not result.ok
    assert result.error_code == "not_array"
    assert len(client.calls) == 1
    assert result.raw_text == "not json"


def test_llm_planner_reports_model_transport_failure():
    client = FakeModelClient(error=ModelTransportError("down", attempts=2))
    planner = LlmPlanner(client)
    result = planner.plan(request_text="x", summary="s", deadline=FUTURE)
    assert not result.ok
    assert result.error_code == "transport"
    assert result.attempts == 2


def test_llm_planner_checks_deadline_before_calling_the_model():
    clock = FakeClock(now=2000)
    client = FakeModelClient()
    planner = LlmPlanner(client, clock=clock)
    result = planner.plan(request_text="x", summary="s", deadline=1999)
    assert not result.ok and result.error_code == "deadline"
    assert client.calls == []


def test_llm_planner_does_not_salvage_a_five_step_plan():
    five = ok_plan(*[{"skill_id": "inventory", "params": {}} for _ in range(5)])
    planner = LlmPlanner(FakeModelClient(content=five))
    result = planner.plan(request_text="x", summary="s", deadline=FUTURE)
    assert not result.ok and result.error_code == "too_many_steps"


def test_llm_planner_rejects_unknown_skill():
    planner = LlmPlanner(FakeModelClient(content='[{"skill_id":"fly","params":{}}]'))
    result = planner.plan(request_text="x", summary="s", deadline=FUTURE)
    assert not result.ok and result.error_code == "unknown_skill"


def test_llm_planner_hint_goes_into_the_prompt():
    client = FakeModelClient()
    planner = LlmPlanner(client)
    planner.plan(request_text="x", summary="s", deadline=FUTURE, hint="judge says follow")
    user_content = client.calls[0]["messages"][1]["content"]
    assert "judge says follow" in user_content
