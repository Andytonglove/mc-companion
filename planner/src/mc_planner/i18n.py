"""Bilingual i18n (`zh` / `en`) with automatic host language tracking.

Configured via ``MC_LANG=auto|zh|en`` (default ``auto``). In ``auto`` mode, the
companion defaults to ``zh`` until the host speaks English (ASCII words without
CJK), then switches seamlessly to ``en`` — and switches back to ``zh`` whenever
the host writes Chinese.
"""

from __future__ import annotations

import os
import re
from typing import Literal

LangCode = Literal["zh", "en"]
LangMode = Literal["auto", "zh", "en"]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_WORD_RE = re.compile(r"[a-zA-Z]{2,}")


def parse_lang_mode(raw: str | None = None) -> LangMode:
    val = (os.environ.get("MC_LANG", "") if raw is None else str(raw)).strip().lower()
    if not val or val == "auto":
        return "auto"
    if val == "en" or val.startswith("en-") or val.startswith("en_") or val == "english":
        return "en"
    if val == "zh" or val.startswith("zh-") or val.startswith("zh_") or val == "chinese":
        return "zh"
    return "auto"


def detect_message_lang(text: str | None) -> LangCode | None:
    s = (text or "").strip()
    if not s:
        return None
    if _CJK_RE.search(s):
        return "zh"
    if _ASCII_WORD_RE.search(s):
        return "en"
    return None


class LanguageTracker:
    """Tracks the active reply language across chat, planning, and proactive speech."""

    def __init__(self, mode: LangMode | None = None, *, default_lang: LangCode = "zh") -> None:
        self.mode: LangMode = parse_lang_mode() if mode is None else parse_lang_mode(mode)
        self._active: LangCode = default_lang if self.mode == "auto" else self.mode

    def current(self) -> LangCode:
        return self._active if self.mode == "auto" else self.mode

    def observe(self, text: str | None) -> LangCode:
        if self.mode == "auto":
            detected = detect_message_lang(text)
            if detected is not None:
                self._active = detected
        return self.current()

    def set_active(self, lang: LangCode) -> None:
        if lang in ("zh", "en"):
            self._active = lang


def en_item(name: str) -> str:
    bare = (name or "").split(":")[-1].strip()
    return bare.replace("_", " ") if bare else "item"


def reply_language_instruction(lang: LangCode) -> str:
    if lang == "en":
        return (
            "IMPORTANT LANGUAGE RULE: Respond strictly in natural, casual English "
            "(do NOT use Chinese characters in `say` or your reply). Keep it short, "
            "warm, and natural like a real Minecraft co-op teammate."
        )
    return ""


def friendly_failure(detail: str, lang: LangCode = "zh") -> str:
    low = (detail or "").lower()
    if lang == "en":
        if "no_exposed_face" in low:
            return "The blocks nearby are buried with no exposed face — let's try a more open spot!"
        if "no_target" in low:
            return "I looked around and couldn't spot the target — it may be gone or too far!"
        if (
            "dig_error" in low
            or "took to long" in low
            or "took too long" in low
            or "path_unreachable" in low
            or "block_budget_exceeded" in low
        ):
            return "That block/tree was too awkward to reach — let's try one nearby!"
        if "not_arrived" in low:
            return 'You moved a bit fast and I could not catch up — wait up or say "follow me"!'
        if "goto_failed" in low or "path was stopped" in low:
            return 'Got stuck on the terrain there — wait a sec or say "follow me"!'
        if "no_visible_block" in low:
            return "I can't see any of those blocks around here — want to look somewhere else?"
        if "low_health" in low:
            return "My health is low so I'm staying safe first — I'll jump back in once I recover!"
        if "no_usable_weapon" in low or "weapon_missing" in low:
            return "I don't have a proper weapon right now — toss me a sword or let's craft one!"
        if "missing_tool" in low or "tool_unavailable" in low or "pickaxe" in low:
            return "I don't have the right pickaxe yet — let's craft one first!"
        if "inventory_full" in low:
            return "My inventory is full — I need to clear space or drop items into a chest!"
        if "no torch" in low:
            return "I'm out of torches right now — got sticks and coal so I can craft a few?"
        if "daytime_cannot_sleep" in low:
            return "It's still daytime, can't sleep yet — let's wait until dusk!"
        if "all_beds_occupied" in low or "occupied" in low:
            return "All nearby beds are taken — drop one more bed nearby and I'll sleep too!"
        if "no bed" in low:
            return "I don't see a bed nearby — we'll need to place one first!"
        if "no fuel" in low:
            return "The furnace is out of fuel — give me some coal or planks to smelt!"
        if "furnace_output_empty" in low:
            return "Just checked the furnace output and it's empty — still smelting or already taken!"
        if "no furnace" in low:
            return "I don't see a furnace nearby — let's get closer to one!"
        if "withdraw_no_inventory_change" in low:
            return "Couldn't pull anything from the chest — maybe my inventory is full or it's empty!"
        if "chest does not contain" in low:
            return "Checked the chest and it doesn't have that item right now."
        if "in inventory to smelt" in low or ("no " in low and " in inventory" in low):
            return "I don't have that ingredient in my inventory right now — maybe it's in a chest?"
        if "partial_kills" in low:
            return "Got a few of them, the rest scattered or are already cleared!"
        if "partial" in low:
            return "Collected everything reachable nearby, still a few short."
        if "timeout" in low or "exceeded its" in low:
            return "Got held up by terrain along the way — call me from a clearer spot!"
        return "That action didn't quite work out — want to try from another spot?"

    # Chinese (default)
    if "no_exposed_face" in low:
        return "附近的石头都埋在里面没露出来，我挖不到，换个露面多的地方喊我！"
    if "no_target" in low:
        return "我这边转了一圈没看到目标，可能跑远了或者已经清完啦！离近一点再喊我~"
    if (
        "dig_error" in low
        or "took to long" in low
        or "took too long" in low
        or "path_unreachable" in low
        or "block_budget_exceeded" in low
    ):
        return "那棵树/方块位置太刁钻寻路卡住了，咱们换旁边好走的地方再试！"
    if "not_arrived" in low:
        return "你走得有点快我没追上，等我一下或者喊声「跟我来」~"
    if "goto_failed" in low or "path was stopped" in low:
        return "哎呀刚才地形有点卡路没走过去，你等我一下或者喊声「跟我来」！"
    if "no_visible_block" in low:
        return "附近视野里没找到那种方块呢，咱们换个地方找找？"
    if "low_health" in low:
        return "我血量有点低先保命啦，回点血再帮你打！"
    if "no_usable_weapon" in low or "weapon_missing" in low:
        return "我手头缺趁手的武器，给我把剑或者咱们先砍点木头做把木剑吧！"
    if "missing_tool" in low or "tool_unavailable" in low or "pickaxe" in low:
        return "我包里还没有趁手的镐子，先做把木镐再去挖！"
    if "inventory_full" in low:
        return "我背包塞满啦，得先清一下或者存点东西进箱子！"
    if "no torch" in low:
        return "我背包里现在没火把啦，有木棍和煤炭的话可以做点！"
    if "daytime_cannot_sleep" in low:
        return "现在还是大白天睡不了觉呢，等天黑咱们再睡~"
    if "all_beds_occupied" in low or "occupied" in low:
        return "附近的床都被占啦，旁边再放一张空床我就能一起睡啦～"
    if "no bed" in low:
        return "附近没找到床呢，咱们得先放张床！"
    if "no fuel" in low:
        return "熔炉缺燃料啦，给我点煤炭或者木板就能烧！"
    if "furnace_output_empty" in low:
        return "我刚看了下熔炉输出格是空的呢，好像还没烧好或者已经取完了！"
    if "no furnace" in low:
        return "附近没看到熔炉呢，离近一点再喊我！"
    if "withdraw_no_inventory_change" in low:
        return "刚才箱子里没取出东西，可能我背包满了或者箱子里已经空啦～"
    if "chest does not contain" in low:
        return "我刚打开箱子看了下，里面没有那样东西呢～"
    if "in inventory to smelt" in low or ("no " in low and " in inventory" in low):
        return "我包里暂时没有那样原料呢，你看看是不是记错种类或放箱子里啦～"
    if "partial_kills" in low:
        return "刚才打了几只，附近的猎物散开或者清得差不多啦！"
    if "partial" in low:
        return "附近能采的差不多都采光啦，还差一点没凑齐。"
    if "timeout" in low or "exceeded its" in low:
        return "刚才半路地形有点卡没走过去，咱们换个顺路的位置喊我~"
    return "刚才那个动作没顺利执行成功，咱们换个位置或者换种方式试试？"


__all__ = [
    "LangCode",
    "LangMode",
    "LanguageTracker",
    "parse_lang_mode",
    "detect_message_lang",
    "en_item",
    "reply_language_instruction",
    "friendly_failure",
]
