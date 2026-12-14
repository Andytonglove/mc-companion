"""Finite original-goal templates, plan coverage and post-done verification.

Section 8.4 of the specification is explicit that this is a *finite template
system*, not general natural-language understanding.  It exists for two
reasons:

* before submitting a plan, check that the plan at least targets every clause
  the templates recognised (no "walking near the host" passed off as a
  delivery, no "placing a crafting table" passed off as a house), and
* after a plan reports ``done``, verify the *original* sentence against the
  step results instead of trusting the acceptance or the run status.

Unknown clauses must never be announced as complete.  Unsupported requests
(teleport/fly/enchant/smelt/complex building) are reported to the player and
never translated into a body action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .protocol import (
    BUILD_MATERIALS,
    CRAFTABLE_ITEMS,
    LOG_GROUP,
    LOG_ITEMS,
    MOB_WHITELIST,
    PLANK_GROUP,
    PLANK_ITEMS,
    is_int,
)

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

_COMMON_BLOCKS = {
    "stone": "stone",
    "cobblestone": "cobblestone",
    "deepslate": "deepslate",
    "cobbled_deepslate": "cobbled_deepslate",
    "dirt": "dirt",
    "grass_block": "grass_block",
    "sand": "sand",
    "gravel": "gravel",
    "netherrack": "netherrack",
    "end_stone": "end_stone",
    "obsidian": "obsidian",
    "blackstone": "blackstone",
    "ancient_debris": "ancient_debris",
    "coal_ore": "coal_ore",
    "deepslate_coal_ore": "deepslate_coal_ore",
    "iron_ore": "iron_ore",
    "deepslate_iron_ore": "deepslate_iron_ore",
    "copper_ore": "copper_ore",
    "gold_ore": "gold_ore",
    "redstone_ore": "redstone_ore",
    "lapis_ore": "lapis_ore",
    "diamond_ore": "diamond_ore",
    "emerald_ore": "emerald_ore",
    "nether_quartz_ore": "nether_quartz_ore",
}

#: Chinese/English phrase -> canonical bare item or block id.
_ITEM_PHRASES: dict[str, str] = {
    # wood (species is exact; the generic words map to the Minecraft tag groups)
    "橡木原木": "oak_log",
    "云杉原木": "spruce_log",
    "白桦原木": "birch_log",
    "丛林原木": "jungle_log",
    "金合欢原木": "acacia_log",
    "深色橡木原木": "dark_oak_log",
    "红树林原木": "mangrove_log",
    "樱花原木": "cherry_log",
    "苍白橡木原木": "pale_oak_log",
    "绯红菌柄": "crimson_stem",
    "诡异菌柄": "warped_stem",
    "竹块": "bamboo_block",
    "原木": "logs",
    "木头": "logs",
    "橡木木板": "oak_planks",
    "云杉木板": "spruce_planks",
    "白桦木板": "birch_planks",
    "丛林木板": "jungle_planks",
    "金合欢木板": "acacia_planks",
    "深色橡木木板": "dark_oak_planks",
    "红树林木板": "mangrove_planks",
    "樱花木板": "cherry_planks",
    "苍白橡木木板": "pale_oak_planks",
    "绯红木板": "crimson_planks",
    "诡异木板": "warped_planks",
    "竹木板": "bamboo_planks",
    "木板": "planks",
    # tools and armour
    "木剑": "wooden_sword",
    "石剑": "stone_sword",
    "铁剑": "iron_sword",
    "钻石剑": "diamond_sword",
    "木镐": "wooden_pickaxe",
    "石镐": "stone_pickaxe",
    "铁镐": "iron_pickaxe",
    "钻石镐": "diamond_pickaxe",
    "木斧": "wooden_axe",
    "石斧": "stone_axe",
    "铁斧": "iron_axe",
    "钻石斧": "diamond_axe",
    "木锹": "wooden_shovel",
    "木铲": "wooden_shovel",
    "石锹": "stone_shovel",
    "铁锹": "iron_shovel",
    "铁铲": "iron_shovel",
    "钻石锹": "diamond_shovel",
    "木锄": "wooden_hoe",
    "石锄": "stone_hoe",
    "铁锄": "iron_hoe",
    "铁头盔": "iron_helmet",
    "铁胸甲": "iron_chestplate",
    "铁护腿": "iron_leggings",
    "铁靴子": "iron_boots",
    "钻石头盔": "diamond_helmet",
    "钻石胸甲": "diamond_chestplate",
    "钻石护腿": "diamond_leggings",
    "钻石靴子": "diamond_boots",
    "头盔": "iron_helmet",
    "胸甲": "iron_chestplate",
    "护腿": "iron_leggings",
    "靴子": "iron_boots",
    # utility items
    "工作台": "crafting_table",
    "工具台": "crafting_table",
    "合成台": "crafting_table",
    "棍子": "stick",
    "木棍": "stick",
    "火把": "torch",
    "箱子": "chest",
    "熔炉": "furnace",
    "盾牌": "shield",
    "盾": "shield",
    "门": "oak_door",
    "剪刀": "shears",
    "铁剪刀": "shears",
    "铁桶": "bucket",
    "桶": "bucket",
    "面包": "bread",
    "打火石": "flint_and_steel",
    "弓箭": "bow",
    "弓": "bow",
    "箭": "arrow",
    "白床": "white_bed",
    "红床": "red_bed",
    "床": "white_bed",
    # blocks / ores
    "圆石": "cobblestone",
    "石头": "stone",
    "深板岩": "deepslate",
    "泥土": "dirt",
    "草方块": "grass_block",
    "沙子": "sand",
    "沙砾": "gravel",
    "下界岩": "netherrack",
    "末地石": "end_stone",
    "黑曜石": "obsidian",
    "黑石": "blackstone",
    "远古残骸": "ancient_debris",
    "煤炭": "coal_ore",
    "煤": "coal_ore",
    "煤矿": "coal_ore",
    "铁矿石": "iron_ore",
    "铁矿": "iron_ore",
    "铁锭": "iron_ingot",
    "粗铁": "raw_iron",
    "铁": "iron_ore",
    "铜矿石": "copper_ore",
    "铜锭": "copper_ingot",
    "粗铜": "raw_copper",
    "金矿石": "gold_ore",
    "金矿": "gold_ore",
    "金锭": "gold_ingot",
    "粗金": "raw_gold",
    "红石矿": "redstone_ore",
    "青金石矿": "lapis_ore",
    "钻石矿": "diamond_ore",
    "钻石": "diamond_ore",
    "绿宝石矿": "emerald_ore",
    "下界石英矿": "nether_quartz_ore",
    # livestock drops / food items (so "给我鸡肉" / "扔掉牛肉" work cleanly)
    "生鸡肉": "chicken",
    "鸡肉": "chicken",
    "熟鸡肉": "cooked_chicken",
    "羽毛": "feather",
    "生牛肉": "beef",
    "牛肉": "beef",
    "牛排": "cooked_beef",
    "皮革": "leather",
    "生猪肉": "porkchop",
    "猪肉": "porkchop",
    "熟猪排": "cooked_porkchop",
    "生羊肉": "mutton",
    "羊肉": "mutton",
    "羊毛": "white_wool",
    "生兔肉": "rabbit",
    "兔肉": "rabbit",
}

_MOB_PHRASES: dict[str, str] = {
    "僵尸": "zombie",
    "骷髅": "skeleton",
    "蜘蛛": "spider",
    "洞穴蜘蛛": "cave_spider",
    "苦力怕": "creeper",
    "爬行者": "creeper",
    "溺尸": "drowned",
    "尸壳": "husk",
    "流浪者": "stray",
    "女巫": "witch",
    "恶魂": "ghast",
    "岩浆怪": "magma_cube",
    "史莱姆": "slime",
    "幻翼": "phantom",
    "掠夺者": "pillager",
    "卫道士": "vindicator",
    "唤魔者": "evoker",
    "劫掠兽": "ravager",
    "潜影贝": "shulker",
    "守卫者": "guardian",
    "远古守卫者": "elder_guardian",
    "烈焰人": "blaze",
    "凋灵骷髅": "wither_skeleton",
    "凋灵": "wither",
    "猪灵蛮兵": "piglin_brute",
    "疣猪兽": "hoglin",
    "僵尸猪灵": "zoglin",
    "监守者": "warden",
    "末影龙": "ender_dragon",
    "末影螨": "endermite",
    "蠹虫": "silverfish",
    "旋风人": "breeze",
    "沼骸": "bogged",
    "恼鬼": "vex",
    # Huntable livestock (explicitly named only)
    "小鸡": "chicken",
    "鸡": "chicken",
    "奶牛": "cow",
    "牛": "cow",
    "猪": "pig",
    "绵羊": "sheep",
    "羊": "sheep",
    "兔子": "rabbit",
    "兔": "rabbit",
}

_LIVESTOCK_DROP_PHRASES: dict[str, str] = {
    "生鸡肉": "chicken",
    "鸡肉": "chicken",
    "羽毛": "chicken",
    "生牛肉": "cow",
    "牛肉": "cow",
    "皮革": "cow",
    "生猪肉": "pig",
    "猪肉": "pig",
    "生羊肉": "sheep",
    "羊肉": "sheep",
    "羊毛": "sheep",
    "生兔肉": "rabbit",
    "兔肉": "rabbit",
}

_ITEM_VOCAB: frozenset[str] = frozenset(
    set(CRAFTABLE_ITEMS) | set(LOG_ITEMS) | set(PLANK_ITEMS) | set(_COMMON_BLOCKS)
)

_ENGLISH_TOKEN = re.compile(r"[a-z][a-z0-9_]{1,63}")

#: Requests that are out of scope (spec 8.4); reported, never planned.
UNSUPPORTED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"传送|teleport|tp\s"), "传送"),
    (re.compile(r"飞(行|翔)?|fly"), "飞行"),
    (re.compile(r"附魔|enchant"), "附魔"),
    (re.compile(r"熔炼|烧炼|smelt"), "熔炼"),
    (re.compile(r"城堡|摩天楼|高楼|城市|红石电路|redstone|complex build"), "复杂建筑/红石"),
    (re.compile(r"金剑|金镐|金斧|金工具|下界合金|netherite"), "金/下界合金工具护甲"),
    (re.compile(r"收起来|拆掉|拆了|拆除|回收|pick\s*up\s+placed"), "拆除/回收方块"),
)

_CN_DIGITS = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_CN_NUMBER = re.compile(r"[零一二两三四五六七八九十百千]+")
_COUNTERS = "个块只把张根条组瓶件套颗座栋"
_NUMBER = re.compile(r"(\d+)\s*([" + _COUNTERS + r"])?")
_DURATION = re.compile(
    r"(\d+)\s*(毫秒|ms|秒|s|seconds?|分钟|minutes?|min)", re.IGNORECASE
)
_DISTANCE = re.compile(r"(\d+)\s*(米|格|blocks?|m)\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"然后|接着|之后|再(?![见次])|，|,|；|;|\band then\b|\bthen\b")


def parse_chinese_number(text: str) -> int | None:
    """Parse simple Chinese numerals (``十二``/``二十``/``三百``/``4``)."""
    text = text.strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if not _CN_NUMBER.fullmatch(text):
        return None
    total = 0
    current = 0
    for char in text:
        if char in _CN_DIGITS:
            current = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if current == 0:
                current = 1
            total += current * unit
            current = 0
        else:  # pragma: no cover - regex fullmatch keeps this unreachable
            return None
    return total + current


# ---------------------------------------------------------------------------
# Targets and goal specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Target:
    """One recognised clause of the original sentence."""

    kind: str
    item: str | None = None
    count: int | None = None
    all: bool = False
    recipient: str | None = None
    near: str | None = None
    distance: int | None = None
    duration_ms: int | None = None
    tool: str | None = None
    slot: str | None = None
    blueprint: str | None = None
    material: str | None = None
    mob: str | None = None
    raw: str = ""

    def describe(self) -> str:
        parts: list[str] = [self.kind]
        if self.item:
            parts.append(self.item)
        if self.mob:
            parts.append(self.mob)
        if self.all:
            parts.append("all")
        elif self.count is not None:
            parts.append(f"x{self.count}")
        if self.duration_ms is not None:
            parts.append(f"{self.duration_ms}ms")
        if self.distance is not None:
            parts.append(f"<= {self.distance}")
        if self.slot:
            parts.append(self.slot)
        if self.material:
            parts.append(self.material)
        return " ".join(parts)


@dataclass
class GoalSpec:
    sentence: str
    targets: list[Target] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    #: True when the sentence was purely a read-only request (chat/query).
    read_only: bool = False

    @property
    def original(self) -> str:
        """Alias for the original sentence (GoalSpec.original)."""
        return self.sentence

    @property
    def has_body_target(self) -> bool:
        return any(t.kind not in ("inventory",) for t in self.targets)

    @property
    def has_inventory_target(self) -> bool:
        return any(t.kind == "inventory" for t in self.targets)

    def describe(self) -> str:
        if not self.targets:
            return "（未识别出可执行子句）"
        return "；".join(target.describe() for target in self.targets)

    def unsupported_text(self) -> str | None:
        if not self.unsupported:
            return None
        return "不支持：" + "、".join(dict.fromkeys(self.unsupported))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


_SINGLE_CHAR_ORE_PHRASES = frozenset({"铁", "煤", "金"})
# Suffixes after a single mineral char ("铁套", "铁装", "铁甲", "铁傀儡", "铁箱", etc.)
# that indicate a compound non-ore object rather than raw ore.
_MINERAL_COMPOUND_SUFFIXES = frozenset(
    "套甲装架傀块粒门栏轨砧锭桶剑镐斧铲锄箱链盔靴腿胸衣鞋栅丝"
)


def _pick_item(clause: str, *, verb: str | None = None) -> str | None:
    """Longest Chinese phrase match first, then an English vocabulary token."""
    best: tuple[int, str] | None = None
    for phrase, item in _ITEM_PHRASES.items():
        idx = clause.find(phrase)
        if idx < 0:
            continue
        if phrase in _SINGLE_CHAR_ORE_PHRASES:
            # Never match single-char "铁/煤/金" as raw ore on non-mining verbs
            # (e.g. "把铁套给我" must NOT become give iron_ore) or inside compound nouns.
            if verb is not None and verb not in ("collect", "mine"):
                continue
            next_char = clause[idx + len(phrase) : idx + len(phrase) + 1]
            if next_char and next_char in _MINERAL_COMPOUND_SUFFIXES:
                continue
        if best is None or len(phrase) > best[0]:
            best = (len(phrase), item)
    if best is not None:
        return best[1]
    for token in _ENGLISH_TOKEN.findall(clause):
        if token in _ITEM_VOCAB:
            return token
        if token in _COMMON_BLOCKS:
            return _COMMON_BLOCKS[token]
    return None


def _pick_mob(clause: str) -> str | None:
    best: tuple[int, str] | None = None
    for phrase, mob in _MOB_PHRASES.items():
        if phrase in clause and (best is None or len(phrase) > best[0]):
            best = (len(phrase), mob)
    if best is not None:
        return best[1]
    for token in _ENGLISH_TOKEN.findall(clause):
        if token in MOB_WHITELIST:
            return token
    return None


def _extract_duration_ms(clause: str) -> int | None:
    match = _DURATION.search(clause)
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2).lower()
    if unit in ("毫秒", "ms"):
        return amount
    if unit in ("分钟", "minutes", "minute", "min"):
        return amount * 60_000
    return amount * 1000


def _extract_distance(clause: str) -> int | None:
    match = _DISTANCE.search(clause)
    return int(match.group(1)) if match else None


def _extract_count(clause: str) -> int | None:
    for match in _NUMBER.finditer(clause):
        rest = clause[match.end() : match.end() + 2]
        if rest.startswith(("秒", "毫秒", "分钟", "米", "格", "次")):
            continue
        if match.group(2) is not None or rest.lstrip()[:1] in _COUNTERS:
            return int(match.group(1))
    match = _NUMBER.search(clause)
    if match:
        return int(match.group(1))
    cn = _CN_NUMBER.search(clause)
    if cn:
        return parse_chinese_number(cn.group(0))
    return None


def _slot_for_item(item: str | None) -> str | None:
    if not item:
        return None
    if item.endswith(("_helmet",)):
        return "head"
    if item.endswith("_chestplate"):
        return "torso"
    if item.endswith("_leggings"):
        return "legs"
    if item.endswith("_boots"):
        return "feet"
    if item in ("shield", "totem_of_undying"):
        return "off-hand"
    return "hand"


def _material_for_clause(clause: str) -> str | None:
    for phrase, item in (
        ("橡木木板", "oak_planks"),
        ("云杉木板", "spruce_planks"),
        ("白桦木板", "birch_planks"),
        ("圆石", "cobblestone"),
        ("木板", "oak_planks"),
        ("石头", "cobblestone"),
    ):
        if phrase in clause and item in BUILD_MATERIALS:
            return item
    return None


_VERB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("build", re.compile(r"建(一个|个|一下)?(小屋|房子|房|庇护所)|盖(一个|个)?(小屋|房子|房)|build\s+(a\s+)?(hut|house|shelter)")),
    ("place", re.compile(r"(放|放置|摆|place)[下在到于]?来?\s*(一个|个)?\s*(工作台|合成台|工具台|crafting_table)?\s*$|(放|放置|摆)[下在到于]?\s*(地上|地下)|(工作台|合成台|工具台).{0,6}(放|放置)|(放|放置|摆)[下在到于]?\s*(我|这边|这里|那儿|旁边|边上|身边)")),
    ("craft", re.compile(r"合成|制作|做(?=一|个|把|张|根|些|\d)|造(?=一|个|把|张|根|些|\d)|craft|make\b")),
    ("give", re.compile(r"给我|给主人|交给|递给|give\s+me|give\b")),
    ("drop", re.compile(r"扔掉|扔|丢(掉|下|弃)?|toss|drop\b")),
    ("equip", re.compile(r"装备|穿上|戴上|换上|equip|wear\b")),
    ("attack", re.compile(r"打|攻击|杀|击杀|消灭|kill|attack|fight")),
    ("collect", re.compile(r"采集|收集|捡|拾取|砍|撸|伐|斩|采(?!集|矿)|collect|gather|chop")),
    ("mine", re.compile(r"挖(?!矿洞)|开采|采矿|mine\b|dig\b")),
    ("follow", re.compile(r"跟随|跟着|跟着我|follow|跟(?=我|着)")),
    (
        "go_to_host",
        re.compile(
            r"过来|靠近|(?:到|来)我(?:这边|这里|这儿|这)来?|(?:到|来)(?:这边|这里|这儿|这)来|到(?:我)?身边来?|come\s+(here|to\s+me)|go\s+to\s+me"
        ),
    ),
    ("inventory", re.compile(r"背包|库存|物品栏|inventory|有什么(东西|物品)?|有几个|看看.*(物品|背包)")),
)

_STOPWORDS = re.compile(
    r"帮我|帮忙|请|麻烦|一下|我|你|主人|然后|接着|之后|再|一点|一些|这个|那个|"
    r"一个|个|把|块|只|张|根|条|组|瓶|件|套|颗|座|栋|的|了|吧|吗|呢|啊|呀|"
    r"现在|马上|立刻|please|for\s+me|the|a|an|and|then|to|me|some|my|"
    r"[0-9零一二两三四五六七八九十百千]+|[，。！？、,.!?；;：:\s]",
    re.IGNORECASE,
)


def _has_leftover(clause: str, consumed: Iterable[str]) -> bool:
    remaining = clause
    for piece in consumed:
        if piece:
            remaining = remaining.replace(piece, " ")
    remaining = _STOPWORDS.sub(" ", remaining)
    remaining = re.sub(r"[a-z]{3,}", " ", remaining)
    chinese = re.findall(r"[\u4e00-\u9fff]", remaining)
    return len(chinese) >= 2


def _parse_clause(
    clause: str, *, previous_item: str | None = None
) -> tuple[Target | None, str | None]:
    """Return ``(target, unresolved_reason)`` for one clause."""
    text = clause.strip()
    if not text:
        return None, None
    verb: str | None = None
    for name, pattern in _VERB_PATTERNS:
        if pattern.search(text):
            verb = name
            break
    if verb is None:
        return None, text

    duration_ms = _extract_duration_ms(text)
    distance = _extract_distance(text)
    count = _extract_count(text)
    item = _pick_item(text, verb=verb)
    mob = _pick_mob(text)
    consumed = [text]

    if verb == "inventory":
        return Target(kind="inventory", item=item, raw=text), None

    if verb == "follow":
        return (
            Target(
                kind="follow",
                distance=distance,
                duration_ms=duration_ms,
                raw=text,
            ),
            None,
        )

    if verb == "go_to_host":
        return Target(kind="go_to_host", distance=distance, raw=text), None

    if verb == "build":
        if not re.search(r"小屋|房子|房|hut|house|shelter", text):
            return None, text
        return (
            Target(
                kind="build",
                blueprint="hut_5x5",
                material=_material_for_clause(text),
                near="host",
                distance=distance,
                raw=text,
            ),
            None,
        )

    if verb == "place":
        if item is None:
            item = previous_item or "crafting_table"
        if item != "crafting_table":
            return None, text
        return (
            Target(
                kind="place",
                item="crafting_table",
                near="host",
                distance=distance,
                raw=text,
            ),
            None,
        )

    if verb == "craft":
        if item is None:
            return None, text
        # A generic "planks" clause is fine: craft_item needs a concrete wood
        # type and the model must choose one.  Other non-whitelisted items are
        # left unrecognised rather than planned.
        if item not in CRAFTABLE_ITEMS and item != "planks":
            return None, text
        return (
            Target(
                kind="craft",
                item=item,
                count=count if count is not None else 1,
                raw=text,
            ),
            None,
        )

    if verb in ("give", "drop") and re.search(r"采|挖|砍|收集|collect|mine|gather", text):
        # "给我采点木头": the hand-over verb is polite framing for a gather ask.
        verb = "collect"

    if verb in ("give", "drop"):
        if item is None:
            # "做个木斧然后扔地上": the second clause elides the item.
            item = previous_item
        if item is None:
            return None, text
        want_all = bool(re.search(r"全部|所有|all\b", text))
        target_count = None if want_all else (count if count is not None else 1)
        return (
            Target(
                kind=verb,
                item=item,
                count=target_count,
                all=want_all,
                recipient="host" if verb == "give" else None,
                raw=text,
            ),
            None,
        )

    if verb == "equip":
        if item is None:
            if re.search(r"护甲|盔甲|armor", text):
                return Target(kind="equip", slot=None, raw=text), None
            return None, text
        return (
            Target(
                kind="equip",
                item=item,
                slot=_slot_for_item(item),
                raw=text,
            ),
            None,
        )

    if verb == "attack":
        if re.search(r"做成|制成|烤|烧|煮", text):
            return None, text
        if mob is None:
            if re.search(r"怪|生物|mob|怪物", text):
                mob = "hostile"
            else:
                return None, text
        return (
            Target(
                kind="attack",
                mob=mob,
                count=count if count is not None else 1,
                raw=text,
            ),
            None,
        )

    if verb in ("collect", "mine"):
        for drop_phrase, animal_mob in _LIVESTOCK_DROP_PHRASES.items():
            if drop_phrase in text:
                return (
                    Target(
                        kind="attack",
                        mob=animal_mob,
                        count=count if count is not None else 1,
                        raw=text,
                    ),
                    None,
                )
        if item is None:
            return None, text
        # Wood is gathered; stone/ore is mined.  The verb wins when it is
        # explicit, otherwise the item decides.
        kind = verb
        if verb == "mine" and item in LOG_GROUP:
            kind = "collect"
        if verb == "collect" and item not in LOG_GROUP and item not in _COMMON_BLOCKS:
            kind = "collect"
        return (
            Target(
                kind=kind,
                item=item,
                count=count if count is not None else 1,
                raw=text,
            ),
            None,
        )
    return None, text  # pragma: no cover - every verb is handled above



_TRANSFORM_CRAFT = re.compile(
    r"把\s*(?P<count>[0-9]+|[零一二两三四五六七八九十百千]+)\s*(?:个|块|根|条|张)?\s*"
    r"(?P<src>[^\s，。；、,.;]{1,8}?)\s*"
    r"(?:做成|制成|加工成|变成|转化为|合成)\s*"
    r"(?P<dst>[^\s，。；、,.;]{1,8})"
)


def _rewrite_transform_craft(text: str) -> str:
    """Rewrite "把 4 个橡木原木做成木板" as "合成 16 个 木板".

    The goal verifier only knows craft targets with a count of NEW items; the
    "make B out of A" phrasing states the input amount, so the conversion ratio
    of the finite whitelist (1 log -> 4 planks, 1 plank -> 2 sticks) is applied
    before clause parsing.  Unknown conversions are left untouched.
    """
    def repl(match: re.Match[str]) -> str:
        raw_count = match.group("count")
        count = int(raw_count) if raw_count.isdigit() else parse_chinese_number(raw_count)
        if not count or count < 1:
            return match.group(0)
        src = _pick_item(match.group("src"))
        dst = _pick_item(match.group("dst"))
        if src is None or dst is None:
            return match.group(0)
        if src in LOG_ITEMS and (dst == "planks" or dst.endswith("_planks")):
            produced = count * 4
        elif (src == "planks" or src in PLANK_ITEMS) and dst == "stick":
            produced = count * 2
        else:
            return match.group(0)
        return f"合成 {produced} 个 {match.group('dst')}"

    return _TRANSFORM_CRAFT.sub(repl, text)

def parse_goal(sentence: str) -> GoalSpec:
    """Parse a host sentence into a :class:`GoalSpec` (finite templates)."""
    if not isinstance(sentence, str):
        raise TypeError("sentence must be a string")
    original = sentence.strip()
    lowered = original.lower()
    goal = GoalSpec(sentence=original)

    remaining = _rewrite_transform_craft(lowered)
    # "造个工具台放下来": split the trailing placement into its own clause so
    # both the craft and the placement get planned.
    if re.search(r"(造|做|合成|制作)", remaining) and re.search(
        r"放下来|放下|放到地上|放地上", remaining
    ):
        remaining = re.sub(r"(?<!，)(放下来|放下|放到地上|放地上)", r"，\1", remaining, count=1)
    for pattern, label in UNSUPPORTED_PATTERNS:
        match = pattern.search(remaining)
        if match:
            goal.unsupported.append(label)
            remaining = remaining[: match.start()] + " " + remaining[match.end() :]

    previous_item: str | None = None
    for clause in _CLAUSE_SPLIT.split(remaining):
        clause = clause.strip()
        if not clause:
            continue
        target, unresolved = _parse_clause(clause, previous_item=previous_item)
        if target is not None:
            goal.targets.append(target)
            if isinstance(target.item, str) and target.item:
                previous_item = target.item
            if _has_leftover(clause, [target.raw]):
                goal.unresolved.append(f"未能识别子句：{clause}")
        elif unresolved:
            if len(re.findall(r"[\u4e00-\u9fff]", unresolved)) >= 2 or re.search(
                r"[a-z]{3,}", unresolved
            ):
                goal.unresolved.append(f"未能识别子句：{unresolved}")

    if not goal.targets and not goal.unsupported and not goal.unresolved:
        goal.unresolved.append(f"未能识别子句：{original}")
    goal.read_only = bool(goal.targets) and all(
        target.kind == "inventory" for target in goal.targets
    ) and not goal.has_body_target
    return goal


# ---------------------------------------------------------------------------
# Coverage (before submit)
# ---------------------------------------------------------------------------

_RUNTIME_DEFAULTS: dict[str, dict[str, Any]] = {
    "follow": {"distance": 3, "durationMs": 600_000},
    "go_to_host": {"range": 2},
    "collect_blocks": {"count": 1, "radius": 32},
    "pickup_items": {"seconds": 20},
    "inventory": {},
    "give_item": {"count": 1, "all": False},
    "drop_item": {"count": 1, "all": False},
    "craft_item": {"count": 1},
    "place_block": {"near": "host", "distance": 3},
    "attack_mob": {"count": 1, "radius": 16},
    "equip_item": {},
    "mine_blocks": {"count": 1, "radius": 16},
    "build_shelter": {"material": "oak_planks", "near": "host", "distance": 8},
}


def effective_params(skill_id: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Compare-only view: params plus documented runtime defaults.

    This never mutates the payload that is submitted, so the "never fill
    defaults" rule for validation is preserved.
    """
    merged = dict(_RUNTIME_DEFAULTS.get(skill_id, {}))
    if isinstance(params, Mapping):
        merged.update(params)
    return merged


def item_matches(goal_item: str | None, plan_item: Any) -> bool:
    """Wood-type exact matching; ``logs`` and ``planks`` are tag groups."""
    if goal_item is None:
        return True
    if not isinstance(plan_item, str):
        return False
    if goal_item == "logs":
        return plan_item in LOG_ITEMS
    if goal_item == "planks":
        return plan_item in PLANK_ITEMS
    if goal_item in LOG_ITEMS or goal_item in PLANK_ITEMS:
        return plan_item == goal_item
    return plan_item == goal_item


def _step_view(step: Any) -> tuple[str, dict[str, Any], str | None]:
    if isinstance(step, Mapping):
        skill_id = step.get("skillId") or step.get("skill_id") or ""
        params = step.get("params")
        task_id = step.get("taskId") or step.get("task_id")
        return str(skill_id), dict(params) if isinstance(params, Mapping) else {}, (
            str(task_id) if task_id else None
        )
    skill_id = getattr(step, "skill_id", "") or ""
    params = getattr(step, "params", {}) or {}
    task_id = getattr(step, "task_id", None)
    return str(skill_id), dict(params) if isinstance(params, Mapping) else {}, task_id


@dataclass
class TargetCoverage:
    target: Target
    step_index: int | None
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.step_index is not None


@dataclass
class CoverageReport:
    findings: list[TargetCoverage] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[Target]:
        return [finding.target for finding in self.findings if not finding.ok]

    @property
    def covered(self) -> bool:
        return not self.missing

    @property
    def submittable(self) -> bool:
        return self.covered

    def describe_missing(self) -> str:
        if not self.missing:
            return ""
        return "计划未覆盖：" + "；".join(target.describe() for target in self.missing)


def _gather_matches(
    target: Target, skill_id: str, params: Mapping[str, Any], carry: int = 0
) -> bool:
    if skill_id not in ("collect_blocks", "mine_blocks"):
        return False
    block = params.get("block")
    if target.item and not item_matches(target.item, block):
        return False
    wanted = target.count
    if wanted is None:
        return True
    # ``carry`` is the confirmed amount from an earlier partial attempt that the
    # single recovery plan continues; matching must accept a remainder request.
    return int(effective_params(skill_id, params).get("count", 1)) + int(carry) >= wanted


def _target_matches(
    target: Target, skill_id: str, params: Mapping[str, Any], carry: int = 0
) -> bool:
    kind = target.kind
    if kind == "inventory":
        if skill_id != "inventory":
            return False
        # An unfiltered inventory read returns every stack, so it can answer a
        # specific-item question; an explicit filter must agree with the target.
        plan_item = params.get("item")
        return plan_item is None or item_matches(target.item, plan_item)
    if kind in ("give", "drop"):
        expected = "give_item" if kind == "give" else "drop_item"
        if skill_id != expected or not item_matches(target.item, params.get("item")):
            return False
        effective = effective_params(skill_id, params)
        if target.all:
            return effective.get("all") is True
        wanted = target.count if target.count is not None else 1
        return int(effective.get("count", 1)) == wanted
    if kind in ("collect", "mine"):
        return _gather_matches(target, skill_id, params, carry)
    if kind == "craft":
        if skill_id != "craft_item" or not item_matches(target.item, params.get("item")):
            return False
        wanted = target.count if target.count is not None else 1
        return int(effective_params(skill_id, params).get("count", 1)) >= wanted
    if kind == "place":
        if skill_id != "place_block" or params.get("block") != "crafting_table":
            return False
        effective = effective_params(skill_id, params)
        if target.near and effective.get("near") != target.near:
            return False
        if target.distance is not None and int(effective.get("distance", 3)) > target.distance:
            return False
        return True
    if kind == "go_to_host":
        if skill_id != "go_to_host":
            return False
        if target.distance is not None and int(
            effective_params(skill_id, params).get("range", 2)
        ) > target.distance:
            return False
        return True
    if kind == "follow":
        if skill_id != "follow":
            return False
        effective = effective_params(skill_id, params)
        if target.duration_ms is not None and int(
            effective.get("durationMs", 600_000)
        ) < target.duration_ms:
            return False
        if target.distance is not None and int(effective.get("distance", 3)) > target.distance:
            return False
        return True
    if kind == "equip":
        if skill_id != "equip_item":
            return False
        if target.item is None:
            return params.get("mode") == "best_armor" or "item" in params
        if not item_matches(target.item, params.get("item")):
            return False
        if target.slot and params.get("slot") not in (None, target.slot):
            return False
        return True
    if kind == "attack":
        if skill_id != "attack_mob":
            return False
        wanted_mob = target.mob or "hostile"
        if wanted_mob == "hostile":
            if params.get("target") not in ("hostile",) and params.get("target") not in MOB_WHITELIST:
                return False
        elif params.get("target") != wanted_mob:
            return False
        wanted = target.count if target.count is not None else 1
        return int(effective_params(skill_id, params).get("count", 1)) >= wanted
    if kind == "build":
        if skill_id != "build_shelter":
            return False
        effective = effective_params(skill_id, params)
        if effective.get("blueprint") != "hut_5x5":
            return False
        if target.material and effective.get("material") != target.material:
            return False
        if target.near and effective.get("near") != target.near:
            return False
        if target.distance is not None and int(effective.get("distance", 8)) > target.distance:
            return False
        return True
    return False


def coverage(goal: GoalSpec, steps: Sequence[Any]) -> CoverageReport:
    """Check that a plan targets every recognised clause (no defaults filled)."""
    report = CoverageReport()
    views = [_step_view(step) for step in steps]
    used: set[int] = set()
    for target in goal.targets:
        match_index: int | None = None
        for index, (skill_id, params, _task_id) in enumerate(views):
            if index in used:
                continue
            if _target_matches(target, skill_id, params):
                match_index = index
                break
        if match_index is not None:
            used.add(match_index)
            report.findings.append(TargetCoverage(target, match_index))
        else:
            report.findings.append(
                TargetCoverage(target, None, reason="no step covers this clause")
            )
    if goal.unresolved:
        report.notes.append("存在未识别子句，不能宣布原目标全部完成")
    if goal.unsupported:
        report.notes.append("存在不支持子句，只能执行可支持部分")
    return report


# ---------------------------------------------------------------------------
# Post-done verification
# ---------------------------------------------------------------------------


def _as_count(data: Mapping[str, Any], *keys: str) -> int | None:
    for key in keys:
        value = data.get(key)
        if is_int(value):
            return value
    return None


def _world_counts(data: Mapping[str, Any]) -> Mapping[str, Any]:
    counts = data.get("worldCounts")
    if isinstance(counts, Mapping):
        return counts
    counts = data.get("counts")
    return counts if isinstance(counts, Mapping) else {}


def _check_result(
    target: Target,
    skill_id: str,
    result: Mapping[str, Any],
    *,
    host_username: str | None = None,
    prior: Mapping[str, int] | None = None,
) -> str | None:
    """Return ``None`` when the result proves the target, else a reason."""
    if result.get("status") != "success":
        return f"步骤状态为 {result.get('status')!r}，不是 success"
    # An ambiguous side effect is never silently upgraded to success evidence.
    if result.get("effectState") == "unknown":
        return "effectState=unknown，副作用状态未知，不能确认完成"
    data = result.get("data")
    data = data if isinstance(data, Mapping) else {}
    metrics = result.get("metrics")
    metrics = metrics if isinstance(metrics, Mapping) else {}
    kind = data.get("kind")
    wanted = target.count if target.count is not None else 1

    if target.kind == "inventory":
        if kind != "inventory":
            return "结果缺少 kind=inventory"
        if target.item:
            stacks = data.get("items")
            if not isinstance(stacks, list):
                stacks = st_data if isinstance((st_data := data.get("stacks")), list) else []
            names = [
                entry.get("name")
                for entry in stacks
                if isinstance(entry, Mapping) and isinstance(entry.get("name"), str)
            ]
            if not any(item_matches(target.item, name) for name in names):
                return f"背包结果中没有目标物品 {target.item}"
        return None
    if target.kind == "give":
        if kind != "delivered":
            return f"结果 kind={kind!r}，不是 delivered"
        plan_item = data.get("item") or data.get("selector")
        if plan_item is None and isinstance(data.get("items"), list) and data["items"]:
            first = data["items"][0]
            plan_item = first.get("name") if isinstance(first, Mapping) else None
        if not item_matches(target.item, plan_item):
            return "交付物品与目标不一致"
        recipient = data.get("recipient")
        if recipient is None:
            return "缺少 recipient，不能证明交付给了主人"
        if host_username and isinstance(recipient, str) and recipient != host_username:
            return f"接收人 {recipient!r} 不是主人"
        if target.all:
            count = _as_count(data, "deliveredCount", "delivered")
            return None if count is None or count > 0 else "未交付任何物品"
        count = _as_count(data, "deliveredCount", "delivered")
        if count is None:
            return "缺少 deliveredCount，不能证明交付数量"
        if count < wanted:
            return f"实际交付 {count} < 目标 {wanted}"
        return None
    if target.kind == "drop":
        if kind != "dropped":
            return f"结果 kind={kind!r}，不是 dropped"
        plan_item = data.get("item") or data.get("selector")
        if plan_item is None and isinstance(data.get("items"), list) and data["items"]:
            first = data["items"][0]
            plan_item = first.get("name") if isinstance(first, Mapping) else None
        if not item_matches(target.item, plan_item):
            return "丢弃物品与目标不一致"
        if target.all:
            count = _as_count(data, "droppedCount", "dropped")
            return None if count is None or count > 0 else "未丢弃任何物品"
        count = _as_count(data, "droppedCount", "dropped")
        if count is None:
            return "缺少 droppedCount，不能证明丢弃数量"
        if count < wanted:
            return f"实际丢弃 {count} < 目标 {wanted}"
        return None
    if target.kind in ("collect", "mine"):
        # The deterministic executor reports successful collect_blocks results
        # with kind="collect"; "collected"/"collected_blocks"/"mine" are kept for
        # older payloads and for the mining skill.
        if kind not in ("collect", "collected", "mined", "collected_blocks", "mine"):
            return f"结果 kind={kind!r}，不是采集/采矿结果"
        if target.item and not item_matches(target.item, data.get("block") or data.get("item")):
            return "采集方块与目标不一致"
        count = _as_count(data, "collected", "mined", "count")
        if count is None:
            count = _as_count(metrics, "collected", "mined", "confirmed")
        if count is None:
            return "缺少 collected/mined 数量，不能证明采集完成"
        # Cumulative evidence: a single one-shot recovery continues an earlier
        # partial collect, so the original confirmed blocks count towards the
        # original goal (spec 6.4).
        if prior:
            carried = 0
            for name, amount in prior.items():
                if target.item and not item_matches(target.item, name):
                    continue
                value = _as_count({"n": amount}, "n")
                if value is not None:
                    carried += value
            count += carried
        if count < wanted:
            return f"实际采集 {count} < 目标 {wanted}"
        return None
    if target.kind == "craft":
        if kind != "crafted":
            return f"结果 kind={kind!r}，不是 crafted"
        if not item_matches(target.item, data.get("item")):
            return "合成物品与目标不一致"
        count = _as_count(data, "actualCount", "craftedCount", "count")
        if count is None:
            return "缺少 actualCount，不能证明新增产物"
        if count < wanted:
            return f"实际新增 {count} < 目标 {wanted}"
        return None
    if target.kind == "place":
        if kind != "placed":
            return f"结果 kind={kind!r}，不是 placed"
        if data.get("block") not in (None, "crafting_table"):
            return "放置方块不是 crafting_table"
        if data.get("created") is True:
            return None
        counts = _world_counts(data)
        if data.get("existing") is True or data.get("table") is True:
            return None
        if int(counts.get("crafting_table", 0) or 0) >= 1:
            return None
        if int(data.get("count", 0) or 0) >= 1:
            return None
        return "世界与库存都没有确认工作台存在"
    if target.kind == "go_to_host":
        if kind != "arrived":
            return f"结果 kind={kind!r}，不是 arrived"
        distance = data.get("distance")
        if isinstance(distance, (int, float)) and target.distance is not None:
            if distance > target.distance + 0.6:
                return f"实际距离 {distance} 超过目标 {target.distance}+0.6"
        return None
    if target.kind == "follow":
        if kind != "followed":
            return f"结果 kind={kind!r}，不是 followed"
        return None
    if target.kind == "equip":
        if kind != "equipped":
            return f"结果 kind={kind!r}，不是 equipped"
        equipment = data.get("equipment")
        if isinstance(equipment, Mapping):
            if target.item:
                slot = target.slot or "hand"
                if equipment.get(slot) not in (None, target.item) and target.item not in equipment.values():
                    return "实际装备槽与目标物品不一致"
            return None
        if target.item and data.get("item") not in (None, target.item):
            return "装备物品与目标不一致"
        if target.item and data.get("item") is None and data.get("slot") is None:
            return "缺少实际装备槽/物品证据"
        return None
    if target.kind == "attack":
        if kind not in ("combat", "killed"):
            return f"结果 kind={kind!r}，不是 combat"
        killed = data.get("killed")
        if isinstance(killed, list):
            if len(killed) < wanted:
                return f"击杀 {len(killed)} < 目标 {wanted}"
            if target.mob not in (None, "hostile"):
                names = [
                    entry.get("name") if isinstance(entry, Mapping) else entry
                    for entry in killed
                ]
                if target.mob not in names:
                    return "击杀名单中没有目标生物"
            return None
        count = _as_count(data, "killedCount")
        if count is None:
            return "缺少 killed 名单/数量，不能证明战果"
        if count < wanted:
            return f"击杀 {count} < 目标 {wanted}"
        return None
    if target.kind == "build":
        if kind != "built":
            return f"结果 kind={kind!r}，不是 built"
        if data.get("complete") is not True:
            return "结果没有 complete=true"
        counts = _world_counts(data)
        expected = {
            "blocks": 68,
            "roof": 25,
            "base": 25,
            "interiorAir": 27,
            "doorway": 2,
            "windows": 3,
        }
        for key, minimum in expected.items():
            value = counts.get(key)
            if not is_int(value) or value < minimum:
                return f"worldCounts.{key}={value!r}，未达到 {minimum}"
        return None
    return f"未知目标类型：{target.kind}"


@dataclass
class TargetVerification:
    target: Target
    ok: bool
    task_id: str | None = None
    reason: str = ""


@dataclass
class GoalVerification:
    goal: GoalSpec
    findings: list[TargetVerification] = field(default_factory=list)
    observation_checked: bool = False
    plan_done: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def verified_targets(self) -> bool:
        return bool(self.findings) and all(finding.ok for finding in self.findings)

    @property
    def complete(self) -> bool:
        """Only a fully recognised, fully verified, supported goal is complete."""
        return (
            self.plan_done
            and self.verified_targets
            and not self.goal.unresolved
            and not self.goal.unsupported
        )

    def failing(self) -> list[TargetVerification]:
        return [finding for finding in self.findings if not finding.ok]

    def announcement(self) -> str:
        """Player-facing text; never claims more than was proven."""
        if not self.plan_done:
            return "计划未处于完成状态，不能确认原目标达成；请核对。"
        if not self.findings and not self.goal.unresolved:
            return "没有可执行的动作。"
        if self.complete:
            return f"完成了：{self.goal.sentence}"
        done = [finding.target for finding in self.findings if finding.ok]
        parts: list[str] = []
        if done:
            parts.append(
                "已完成可确认部分：" + "；".join(target.describe() for target in done)
            )
        failing = self.failing()
        if failing:
            reasons = "；".join(
                f"{finding.target.describe()}（{finding.reason}）" for finding in failing
            )
            parts.append("未能确认：" + reasons)
        if self.goal.unresolved:
            parts.append("未识别子句未执行：" + "；".join(self.goal.unresolved))
        if self.goal.unsupported:
            parts.append(self.goal.unsupported_text() or "")
        parts.append("请核对；我不会自动重做未知效果。")
        return "；".join(part for part in parts if part)


def verify_goal(
    goal: GoalSpec,
    plan_status: Any,
    *,
    observation: Mapping[str, Any] | None = None,
    prior: Mapping[str, int] | None = None,
) -> GoalVerification:
    """Verify the original sentence against the authoritative plan record.

    ``plan_status`` may be a :class:`~mc_planner.protocol.PlanStatus` or the
    raw plan record.  Only ``success`` step results with matching
    ``result.data.kind`` evidence count; a result with ``effectState=unknown``
    is explicitly inconclusive.  An inventory snapshot alone never proves a
    delivery or a new craft.

    Known gap: a missing ``effectState`` is still accepted in some branches
    (mirroring the historical implementation); the executor owns the complete
    response contract, and section 8.4 of the spec records this limitation.
    """
    if isinstance(plan_status, Mapping):
        raw = plan_status
        steps_raw = raw.get("steps") if isinstance(raw.get("steps"), list) else []
        steps: list[Mapping[str, Any]] = [
            step for step in steps_raw if isinstance(step, Mapping)
        ]
        plan_done = raw.get("status") == "done"
    else:
        steps = [step.raw for step in plan_status.steps]
        plan_done = plan_status.status == "done"

    host_username = None
    if isinstance(observation, Mapping):
        host = observation.get("host")
        if isinstance(host, Mapping) and isinstance(host.get("username"), str):
            host_username = host["username"]
    verification = GoalVerification(
        goal=goal,
        observation_checked=observation is not None,
        plan_done=plan_done,
    )
    if not plan_done:
        verification.notes.append("计划未处于 done 状态")
    used: set[str] = set()
    for target in goal.targets:
        carry = 0
        if prior and target.kind in ("collect", "mine"):
            for name, amount in prior.items():
                if target.item and not item_matches(target.item, name):
                    continue
                value = _as_count({"n": amount}, "n")
                if value is not None:
                    carry += value
        match: tuple[str, Mapping[str, Any]] | None = None
        for step in steps:
            task_id = step.get("taskId")
            skill_id, params, _ = _step_view(step)
            if not isinstance(task_id, str) or task_id in used:
                continue
            if _target_matches(target, skill_id, params, carry):
                result = step.get("result")
                if isinstance(result, Mapping):
                    match = (task_id, result)
                    break
        if match is None:
            verification.findings.append(
                TargetVerification(target, False, None, "计划中没有对应的成功步骤")
            )
            continue
        task_id, result = match
        used.add(task_id)
        reason = _check_result(
            target, "", result, host_username=host_username, prior=prior
        )
        verification.findings.append(
            TargetVerification(target, reason is None, task_id, reason or "")
        )
    if goal.unresolved:
        verification.notes.append("原句含未识别子句，不能宣布全部完成")
    if goal.unsupported:
        verification.notes.append("原句含不支持子句，不能宣布全部完成")
    return verification


def goal_for_prompt(goal: GoalSpec) -> str:
    """Human-readable target list handed to the model as data."""
    lines = [f"- {target.describe()}（原文：{target.raw}）" for target in goal.targets]
    if goal.unsupported:
        lines.append(f"- 不支持（不要生成动作）：{'、'.join(goal.unsupported)}")
    if goal.unresolved:
        lines.append(f"- 未识别子句（不要猜测执行）：{'；'.join(goal.unresolved)}")
    return "\n".join(lines) if lines else "- （无可执行子句）"


__all__ = [
    "Target",
    "GoalSpec",
    "TargetCoverage",
    "CoverageReport",
    "TargetVerification",
    "GoalVerification",
    "parse_goal",
    "parse_chinese_number",
    "coverage",
    "verify_goal",
    "effective_params",
    "item_matches",
    "goal_for_prompt",
    "UNSUPPORTED_PATTERNS",
]
