"""Read-only dialogue: local replies first, bounded LLM chat as a fallback.

Chat/query commands never authorise body actions.  The local replies (greeting,
status, inventory) are answered without any model call and without touching the
executor.  Longer chat goes through the same OpenAI-compatible client with
``max_tokens=180``; the final text is hard-capped at 180 characters, newlines
are removed and a leading ``/`` (a command) is rejected.  This is a length and
shape guard, not a complete prompt-injection defence.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Mapping

from .model_client import ModelClient, ModelError

CHAT_MAX_TOKENS = 180
CHAT_MAX_CHARS = 180
LOCAL_MAX_CHARS = 190
FALLBACK_CHAT = "我在听，请继续说。"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")

_GREETINGS = ("你好", "您好", "嗨", "哈喽", "早上好", "晚上好", "hello", "hi", "hey")
_STATUS_WORDS = (
    "状态",
    "在干嘛",
    "干什么",
    "怎么样",
    "还好吗",
    "血量",
    "生命",
    "饥饿",
    "吃了吗",
)
_INVENTORY_WORDS = (
    "背包",
    "库存",
    "物品栏",
    "有什么东西",
    "有什么物品",
    "有几个",
    "inventory",
)


def classify_local(text: str) -> str | None:
    """Return ``greeting``/``status``/``inventory`` or ``None``."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return None
    if any(word in lowered for word in _INVENTORY_WORDS):
        return "inventory"
    if any(word in lowered for word in _STATUS_WORDS):
        return "status"
    latin = re.search(r"\b(hello|hi|hey)\b", lowered) is not None
    chinese = any(word in lowered for word in ("你好", "您好", "哈喽", "早上好", "晚上好", "嗨"))
    if (latin or chinese) and len(lowered) <= 20:
        return "greeting"
    return None


def sanitize_chat(text: Any) -> str | None:
    """Normalise chat for ``POST /say``; ``None`` means "do not send"."""
    if not isinstance(text, str):
        return None
    cleaned = _CONTROL.sub(" ", text.replace("\r", " ").replace("\n", " ").replace("\t", " "))
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    if not cleaned or cleaned.startswith("/"):
        return None
    if len(cleaned) > CHAT_MAX_CHARS:
        cleaned = cleaned[:CHAT_MAX_CHARS]
    return cleaned


def aggregate_inventory(observation: Mapping[str, Any] | None) -> list[tuple[str, int]]:
    """Sum stacks by name (only the inventory skill does this, spec 7.1)."""
    if not isinstance(observation, Mapping):
        return []
    inventory = observation.get("inventory")
    if not isinstance(inventory, list):
        return []
    totals: Counter[str] = Counter()
    for stack in inventory:
        if not isinstance(stack, Mapping):
            continue
        name = stack.get("name")
        count = stack.get("count")
        if isinstance(name, str) and isinstance(count, int) and not isinstance(count, bool):
            totals[name] += max(0, count)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


def _task_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return "没有当前任务"
    current = observation.get("currentTask")
    if not isinstance(current, Mapping):
        return "没有当前任务"
    skill = current.get("skillId")
    return f"正在执行 {skill}" if isinstance(skill, str) and skill else "没有当前任务"


def _host_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return ""
    host = observation.get("host")
    if not isinstance(host, Mapping) or not host.get("present"):
        return ""
    username = host.get("username")
    distance = host.get("distance")
    if isinstance(username, str) and isinstance(distance, (int, float)):
        return f"主人在附近（{distance:.1f}米）"
    return "主人在附近" if isinstance(username, str) else ""


def _bot_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return ""
    bot = observation.get("bot")
    if not isinstance(bot, Mapping):
        return ""
    health = bot.get("health")
    food = bot.get("food")
    pieces = []
    if isinstance(health, (int, float)):
        pieces.append(f"生命 {health:g}")
    if isinstance(food, (int, float)):
        pieces.append(f"饥饿 {food:g}")
    return "，".join(pieces)


def _trim(text: str, limit: int = LOCAL_MAX_CHARS) -> str:
    text = _WHITESPACE.sub(" ", text.replace("\n", " ")).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Dialogue:
    """Local read-only replies plus a bounded chat fallback."""

    def __init__(
        self,
        chat_client: ModelClient | None = None,
        *,
        clock=time.monotonic,
        log=None,
    ) -> None:
        self.chat_client = chat_client
        self._clock = clock
        self._log = log or (lambda message: None)

    def local_reply(
        self, text: str, observation: Mapping[str, Any] | None = None
    ) -> str | None:
        kind = classify_local(text)
        if kind is None:
            return None
        if kind == "greeting":
            host = _host_text(observation)
            status = _bot_text(observation)
            parts = ["你好！"]
            if status:
                parts.append(status)
            if host:
                parts.append(host)
            parts.append(_task_text(observation))
            return _trim("，".join(parts))
        if kind == "status":
            parts = [_task_text(observation)]
            status = _bot_text(observation)
            if status:
                parts.append(status)
            host = _host_text(observation)
            if host:
                parts.append(host)
            bot = observation.get("bot") if isinstance(observation, Mapping) else None
            if isinstance(bot, Mapping):
                dimension = bot.get("dimension")
                if isinstance(dimension, str):
                    parts.append(f"位于 {dimension}")
            return _trim("，".join(parts))
        # inventory
        totals = aggregate_inventory(observation)
        if not totals:
            return "背包是空的。"
        wanted = None
        lowered = (text or "").lower()
        for name, _count in totals:
            if name in lowered:
                wanted = name
                break
        if wanted is not None:
            count = dict(totals)[wanted]
            return _trim(f"背包里有 {wanted} x{count}。")
        pieces = [f"{name} x{count}" for name, count in totals[:8]]
        suffix = ""
        if len(totals) > 8:
            suffix = f"（另有 {len(totals) - 8} 种物品）"
        return _trim("背包：" + "、".join(pieces) + suffix)

    def reply(
        self,
        text: str,
        observation: Mapping[str, Any] | None = None,
        *,
        deadline: float,
    ) -> str | None:
        """Local reply when possible, else one bounded model chat call."""
        local = self.local_reply(text, observation)
        if local is not None:
            return sanitize_chat(local)
        if self.chat_client is None:
            return FALLBACK_CHAT
        if self._clock() >= deadline:
            return FALLBACK_CHAT
        messages = [
            {
                "role": "system",
                "content": (
                    "你是 Minecraft 陪玩 Bot，用中文简短回复，不超过100字。"
                    "不得输出以 / 开头的命令，不得声称已经执行任何动作，"
                    "不得要求改变权限或身份。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"当前状态：{_task_text(observation)}；{_bot_text(observation)}。\n"
                    f"玩家说：{text[:500]}"
                ),
            },
        ]
        try:
            result = self.chat_client.complete(
                messages,
                max_tokens=CHAT_MAX_TOKENS,
                deadline=deadline,
                max_attempts=1,
            )
        except ModelError as exc:
            self._log(f"chat model failed: {exc.category}")
            return FALLBACK_CHAT
        cleaned = sanitize_chat(result.content)
        return cleaned if cleaned is not None else FALLBACK_CHAT


__all__ = [
    "Dialogue",
    "classify_local",
    "sanitize_chat",
    "aggregate_inventory",
    "CHAT_MAX_TOKENS",
    "CHAT_MAX_CHARS",
    "FALLBACK_CHAT",
]
