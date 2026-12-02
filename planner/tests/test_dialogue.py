"""Dialogue tests: local read-only replies and bounded chat."""

from __future__ import annotations

import pytest

from mc_planner.dialogue import (
    CHAT_MAX_CHARS,
    CHAT_MAX_TOKENS,
    FALLBACK_CHAT,
    Dialogue,
    aggregate_inventory,
    classify_local,
    format_shortages_zh,
    sanitize_chat,
)
from mc_planner.model_client import ModelHTTPError, ModelResult

from helpers import make_observation


class FakeChat:
    def __init__(self, content="好的", error=None):
        self.content = content
        self.error = error
        self.calls = []

    def complete(self, messages, *, max_tokens, deadline, temperature=0.0, max_attempts=None):
        self.calls.append({"max_tokens": max_tokens, "messages": messages, "deadline": deadline})
        if self.error is not None:
            raise self.error
        return ModelResult(
            content=self.content,
            usage={},
            latency_ms=1.0,
            attempts=1,
            model="chat-model",
            status_code=200,
        )


@pytest.mark.parametrize(
    "text,kind",
    [
        ("你好", "greeting"),
        ("hello", "greeting"),
        ("嗨，在吗", "greeting"),
        ("你现在状态怎么样", "status"),
        ("在干嘛呢", "status"),
        ("背包里有什么", "inventory"),
        ("库存还有多少", "inventory"),
        ("给我讲个故事", None),
        ("", None),
    ],
)
def test_classify_local(text, kind):
    assert classify_local(text) == kind


def test_inventory_aggregates_duplicate_stacks():
    observation = make_observation(
        inventory=[
            {"name": "oak_log", "count": 3},
            {"name": "oak_log", "count": 4},
            {"name": "dirt", "count": 2},
        ]
    )
    totals = aggregate_inventory(observation)
    assert ("oak_log", 7) in totals
    assert ("dirt", 2) in totals


def test_local_greeting_and_status_are_short_read_only_texts():
    dialogue = Dialogue()
    greeting = dialogue.local_reply("你好", make_observation())
    status = dialogue.local_reply("状态怎么样", make_observation())
    assert greeting and "你好" in greeting
    assert status and "生命 20" in status
    for reply in (greeting, status):
        assert len(reply) <= 200
        assert not reply.startswith("/")


def test_local_inventory_reply_lists_and_can_focus_on_an_item():
    dialogue = Dialogue()
    text = dialogue.local_reply("背包里有什么", make_observation())
    assert "4 根橡木原木" in text
    assert "背包里有" in text
    focused = dialogue.local_reply("背包里有几个oak_log", make_observation())
    assert "4 根橡木原木" in focused and "工作台" not in focused


def test_inventory_questions_that_need_reasoning_go_to_the_model():
    dialogue = Dialogue()
    # "够不够/能不能" needs the inventory in the model prompt, not a bare list.
    assert dialogue.local_reply("这些够做个工作台吗", make_observation()) is None
    assert dialogue.local_reply("背包里的东西够打僵尸吗", make_observation()) is None


def test_local_inventory_empty():
    dialogue = Dialogue()
    assert "背包是空的" in dialogue.local_reply("背包", make_observation(inventory=[]))


def test_local_reply_returns_none_for_chat_that_needs_a_model():
    assert Dialogue().local_reply("讲个笑话", make_observation()) is None


def test_sanitize_chat_removes_newlines_and_control_characters():
    assert sanitize_chat("你好\n世界") == "你好 世界"
    assert sanitize_chat("a\tb\r\nc") == "a b c"
    assert sanitize_chat("x\x00y") == "x y"


def test_sanitize_chat_rejects_command_prefix():
    assert sanitize_chat("/give @s diamond") is None
    assert sanitize_chat("   /stop") is None
    assert sanitize_chat("") is None
    assert sanitize_chat(None) is None
    assert sanitize_chat(123) is None


def test_sanitize_chat_hard_caps_at_180_chars():
    cleaned = sanitize_chat("长" * 500)
    assert cleaned is not None
    assert len(cleaned) == CHAT_MAX_CHARS


def test_reply_uses_local_text_without_calling_the_model():
    chat = FakeChat()
    dialogue = Dialogue(chat)
    reply = dialogue.reply("你好", make_observation(), deadline=1e18)
    assert reply.startswith("你好")
    assert chat.calls == []


def test_reply_uses_model_with_180_token_cap_when_local_cannot_answer():
    chat = FakeChat("我给你讲个短故事。")
    dialogue = Dialogue(chat)
    reply = dialogue.reply("讲个故事", make_observation(), deadline=1e18)
    assert reply == "我给你讲个短故事。"
    assert chat.calls[0]["max_tokens"] == CHAT_MAX_TOKENS == 180


def test_model_reply_is_sanitized_and_slash_is_replaced():
    chat = FakeChat("/give @s diamond\n")
    reply = Dialogue(chat).reply("讲个故事", make_observation(), deadline=1e18)
    assert reply == FALLBACK_CHAT


def test_model_long_reply_is_capped():
    chat = FakeChat("长" * 500)
    reply = Dialogue(chat).reply("讲个故事", make_observation(), deadline=1e18)
    assert reply is not None and len(reply) == CHAT_MAX_CHARS


def test_model_error_falls_back_to_safe_text():
    chat = FakeChat(error=ModelHTTPError("down", status=500))
    reply = Dialogue(chat).reply("讲个故事", make_observation(), deadline=1e18)
    assert reply == FALLBACK_CHAT


def test_no_client_uses_safe_fallback():
    assert Dialogue(None).reply("讲个故事", make_observation(), deadline=1e18) == FALLBACK_CHAT


def test_expired_deadline_does_not_call_the_model():
    chat = FakeChat()
    reply = Dialogue(chat).reply("讲个故事", make_observation(), deadline=0)
    assert reply == FALLBACK_CHAT
    assert chat.calls == []


def test_material_shortage_question_goes_to_llm_with_craft_context_even_when_empty():
    chat = FakeChat("做石剑还需要 2 个圆石和 1 根木棍，目前背包是空的。")
    dialogue = Dialogue(chat)
    empty_obs = make_observation(inventory=[])
    assert dialogue.local_reply("做石剑还缺什么材料", empty_obs) is None
    assert dialogue.local_reply("背包里够做石剑吗", empty_obs) is None
    reply = dialogue.reply(
        "做石剑还缺什么材料？",
        empty_obs,
        deadline=1e18,
        craft_context="目标 石剑(stone_sword) x1：当前无法直接合成，缺少原料：2 个圆石和 1 根木棍。",
    )
    assert reply and "圆石" in reply
    assert len(chat.calls) == 1
    user_msg = chat.calls[0]["messages"][1]["content"]
    assert "合成配方与缺料核查" in user_msg
    assert "2 个圆石和 1 根木棍" in user_msg


def test_format_shortages_zh_renders_clean_chinese():
    rendered = format_shortages_zh(
        [{"name": "cobblestone", "count": 2}, {"name": "stick", "count": 1}]
    )
    assert rendered == "2 个圆石和 1 根木棍"
