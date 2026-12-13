"""Deterministic Minimum Survival Baseline Engine.

Inspects the live observation (inventory + equipped gear + world phase +
nearby entities + host distance) to determine what basic survival supplies the
companion is currently missing and what single safe, bounded action can fill
the highest-priority gap:

  1. Melee weapon (>= 1 sword; upgrades wooden -> stone when cobblestone ready)
  2. Basic pickaxe (>= 1 pickaxe)
  3. Torches (>= 4 torches; crafts immediately if coal + wood/sticks on hand,
     or mines exposed coal_ore when equipped with a pickaxe)
  4. Edible food (>= 4 non-rotten foods; hunts nearby livestock when visible)

Used in two places:
  - Injected as a compact 1-line summary into ``summarize_observation`` so both
    L3 Planner and ProactiveBrain immediately know what the bot is missing.
  - Queried by ``ProactiveBrain`` during idle heartbeats so the companion
    genuinely self-supplies instead of only chatting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .supply_ledger import build_supply_view, find_nearby_chest_item

MIN_TORCHES = 4
MIN_GOOD_FOOD = 4

_SWORDS = (
    "netherite_sword",
    "diamond_sword",
    "iron_sword",
    "stone_sword",
    "wooden_sword",
)
_PICKAXES = (
    "netherite_pickaxe",
    "diamond_pickaxe",
    "iron_pickaxe",
    "stone_pickaxe",
    "wooden_pickaxe",
)
_GOOD_FOODS = frozenset(
    {
        "cooked_beef",
        "cooked_porkchop",
        "cooked_mutton",
        "cooked_chicken",
        "cooked_rabbit",
        "cooked_cod",
        "cooked_salmon",
        "bread",
        "baked_potato",
        "golden_carrot",
        "golden_apple",
        "apple",
        "carrot",
        "melon_slice",
        "sweet_berries",
        "pumpkin_pie",
        "mushroom_stew",
        "beetroot_soup",
        "beef",
        "porkchop",
        "mutton",
        "chicken",
        "rabbit",
        "cod",
        "salmon",
    }
)
_LIVESTOCK = frozenset({"chicken", "cow", "pig", "sheep", "rabbit"})


@dataclass
class SurvivalNeed:
    key: str
    label_zh: str
    detail_zh: str
    skill_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    say_zh: str | None = None


def _bare(name: str) -> str:
    return name.split(":")[-1].strip().lower()


def _counts_with_equipment(observation: Mapping[str, Any] | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not isinstance(observation, Mapping):
        return counts
    inv = observation.get("inventory")
    if isinstance(inv, list):
        for stack in inv:
            if not isinstance(stack, Mapping):
                continue
            name = stack.get("name")
            count = stack.get("count")
            if isinstance(name, str) and name and isinstance(count, int) and count > 0:
                bare = _bare(name)
                counts[bare] = counts.get(bare, 0) + count
    equip = observation.get("equipment")
    if isinstance(equip, Mapping):
        for slot, item in equip.items():
            if slot == "hand":
                # Main-hand item is already present in inventory stacks; avoid double counting.
                continue
            if isinstance(item, str) and item:
                bare = _bare(item)
                counts[bare] = max(counts.get(bare, 0), 1)
        hand = equip.get("hand")
        if isinstance(hand, str) and hand:
            bare = _bare(hand)
            counts[bare] = max(counts.get(bare, 0), 1)
    return counts


def _sum_matching(counts: Mapping[str, int], suffix: str) -> int:
    return sum(v for k, v in counts.items() if k.endswith(suffix))


def _has_crafting_table(observation: Mapping[str, Any] | None, counts: Mapping[str, int]) -> bool:
    if counts.get("crafting_table", 0) >= 1:
        return True
    if isinstance(observation, Mapping):
        world = observation.get("world")
        if isinstance(world, Mapping):
            inter = world.get("nearbyInteractables")
            if isinstance(inter, list) and any(str(x) == "crafting_table" for x in inter):
                return True
    return False


def _wood_planks_equivalent(counts: Mapping[str, int]) -> int:
    logs = _sum_matching(counts, "_log")
    planks = _sum_matching(counts, "_planks")
    return planks + logs * 4


def _can_craft_3x3_wood_tool(
    observation: Mapping[str, Any] | None,
    counts: Mapping[str, int],
    *,
    planks_needed: int,
    sticks_needed: int,
) -> bool:
    has_table = _has_crafting_table(observation, counts)
    table_planks = 0 if has_table else 4
    sticks = counts.get("stick", 0)
    extra_stick_planks = 0 if sticks >= sticks_needed else 2
    total_planks_needed = table_planks + planks_needed + extra_stick_planks
    return _wood_planks_equivalent(counts) >= total_planks_needed


def _nearest_visible_livestock(observation: Mapping[str, Any] | None, max_dist: float = 18.0) -> str | None:
    if not isinstance(observation, Mapping):
        return None
    entities = observation.get("entities")
    if not isinstance(entities, list):
        return None
    best_name: str | None = None
    best_d = max_dist
    for ent in entities:
        if not isinstance(ent, Mapping):
            continue
        name = ent.get("name")
        if not isinstance(name, str):
            continue
        bare = _bare(name)
        if bare not in _LIVESTOCK:
            continue
        dist = ent.get("distance")
        if isinstance(dist, (int, float)) and float(dist) <= best_d:
            best_d = float(dist)
            best_name = bare
    return best_name


_GOOD_FOODS_PRIORITY = (
    "cooked_beef",
    "cooked_porkchop",
    "cooked_mutton",
    "cooked_chicken",
    "cooked_salmon",
    "cooked_cod",
    "cooked_rabbit",
    "bread",
    "baked_potato",
    "golden_carrot",
    "golden_apple",
    "apple",
    "carrot",
    "melon_slice",
    "sweet_berries",
    "pumpkin_pie",
)


def assess_survival_needs(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
) -> list[SurvivalNeed]:
    """Return prioritized minimum survival gaps for the companion bot.

    When ``world_memory`` is provided, checks nearby known chests (<= 20 blocks)
    first so the companion withdraws existing gear/torches/coal/food from home
    storage instead of chopping trees or mining needlessly.
    """
    if not isinstance(observation, Mapping) or not isinstance(observation.get("bot"), Mapping):
        return []
    counts = _counts_with_equipment(observation)
    needs: list[SurvivalNeed] = []

    has_sword = any(counts.get(s, 0) > 0 for s in _SWORDS)
    has_stone_or_better_sword = any(counts.get(s, 0) > 0 for s in _SWORDS[:-1])
    has_pickaxe = any(counts.get(p, 0) > 0 for p in _PICKAXES)
    cobble = counts.get("cobblestone", 0)
    torches = counts.get("torch", 0)
    coal = counts.get("coal", 0) + counts.get("charcoal", 0)
    sticks = counts.get("stick", 0)
    wood_eq = _wood_planks_equivalent(counts)
    good_food = sum(counts.get(f, 0) for f in _GOOD_FOODS)

    world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
    day_phase = str(world.get("dayPhase") or "unknown") if isinstance(world, Mapping) else "unknown"
    light_level = world.get("lightLevel") if isinstance(world, Mapping) else None

    # 1. Weapon (minimum: 1 sword — prefer nearby chest before crafting/chopping)
    if not has_sword:
        chest_sword = find_nearby_chest_item(_SWORDS, observation, world_memory)
        if chest_sword is not None:
            needs.append(
                SurvivalNeed(
                    key="weapon",
                    label_zh="缺武器",
                    detail_zh=f"附近箱子有{chest_sword.item}，直接取用",
                    skill_id="chest",
                    params={"action": "withdraw", "item": chest_sword.item, "count": 1, "maxDistance": 20},
                    say_zh="我手头没剑，先去旁边箱子里拿一把防身！",
                )
            )
        elif cobble >= 2 and _can_craft_3x3_wood_tool(observation, counts, planks_needed=0, sticks_needed=1):
            needs.append(
                SurvivalNeed(
                    key="weapon",
                    label_zh="缺武器",
                    detail_zh="材料够直接做石剑",
                    skill_id="craft_item",
                    params={"item": "stone_sword", "count": 1},
                    say_zh="我先顺手合把石剑防身！",
                )
            )
        elif _can_craft_3x3_wood_tool(observation, counts, planks_needed=2, sticks_needed=1):
            needs.append(
                SurvivalNeed(
                    key="weapon",
                    label_zh="缺武器",
                    detail_zh="材料够直接做木剑",
                    skill_id="craft_item",
                    params={"item": "wooden_sword", "count": 1},
                    say_zh="我先合把木剑防身~",
                )
            )
        else:
            needs.append(
                SurvivalNeed(
                    key="weapon",
                    label_zh="缺武器",
                    detail_zh="缺木头，需先砍4根原木做木剑",
                    skill_id="collect_blocks",
                    params={"block": "oak_log", "count": 4, "radius": 32},
                    say_zh="我手头还没武器，先去砍几根木头做把剑！",
                )
            )

    # 2. Pickaxe (minimum: 1 pickaxe — prefer nearby chest before crafting/chopping)
    if not has_pickaxe:
        chest_pick = find_nearby_chest_item(_PICKAXES, observation, world_memory)
        if chest_pick is not None:
            needs.append(
                SurvivalNeed(
                    key="pickaxe",
                    label_zh="缺镐子",
                    detail_zh=f"附近箱子有{chest_pick.item}，直接取用",
                    skill_id="chest",
                    params={"action": "withdraw", "item": chest_pick.item, "count": 1, "maxDistance": 20},
                    say_zh="我包里没镐子，去旁边箱子拿一把！",
                )
            )
        elif cobble >= 3 and _can_craft_3x3_wood_tool(observation, counts, planks_needed=0, sticks_needed=2):
            needs.append(
                SurvivalNeed(
                    key="pickaxe",
                    label_zh="缺镐子",
                    detail_zh="材料够直接做石镐",
                    skill_id="craft_item",
                    params={"item": "stone_pickaxe", "count": 1},
                    say_zh="我先合把石镐，待会儿好挖矿！",
                )
            )
        elif _can_craft_3x3_wood_tool(observation, counts, planks_needed=3, sticks_needed=2):
            needs.append(
                SurvivalNeed(
                    key="pickaxe",
                    label_zh="缺镐子",
                    detail_zh="材料够直接做木镐",
                    skill_id="craft_item",
                    params={"item": "wooden_pickaxe", "count": 1},
                    say_zh="我先顺手做把木镐~",
                )
            )
        else:
            needs.append(
                SurvivalNeed(
                    key="pickaxe",
                    label_zh="缺镐子",
                    detail_zh="缺木头，需先砍原木做木镐",
                    skill_id="collect_blocks",
                    params={"block": "oak_log", "count": 4, "radius": 32},
                    say_zh="我还没镐子，去旁边砍点木头做一把！",
                )
            )

    # 3. Torches (minimum: 4 torches — prefer nearby chest torches/coal before mining)
    if torches < MIN_TORCHES:
        chest_torch = find_nearby_chest_item(("torch",), observation, world_memory)
        chest_coal = find_nearby_chest_item(("coal", "charcoal"), observation, world_memory) if coal == 0 else None
        if chest_torch is not None:
            take = min(8, chest_torch.count)
            needs.append(
                SurvivalNeed(
                    key="torch",
                    label_zh="缺火把",
                    detail_zh=f"附近箱子有火把x{chest_torch.count}，直接取用",
                    skill_id="chest",
                    params={"action": "withdraw", "item": "torch", "count": take, "maxDistance": 20},
                    say_zh="我包里火把不多了，先从旁边箱子拿几根！",
                )
            )
        elif coal >= 1 and (sticks >= 1 or wood_eq >= 2):
            needs.append(
                SurvivalNeed(
                    key="torch",
                    label_zh="缺火把",
                    detail_zh=f"背包已有煤x{coal}和木料，可直接合成4根火把",
                    skill_id="craft_item",
                    params={"item": "torch", "count": 4},
                    say_zh="我包里正好有煤和木棍，先合几根火把照亮！",
                )
            )
        elif chest_coal is not None:
            take = min(8, chest_coal.count)
            needs.append(
                SurvivalNeed(
                    key="torch",
                    label_zh="缺火把",
                    detail_zh=f"附近箱子有{chest_coal.item}x{chest_coal.count}，先取煤做火把",
                    skill_id="chest",
                    params={"action": "withdraw", "item": chest_coal.item, "count": take, "maxDistance": 20},
                    say_zh="箱子里有煤炭，我先拿点出来做火把和当燃料！",
                )
            )
        elif has_pickaxe and (
            day_phase in ("dusk", "night")
            or (isinstance(light_level, (int, float)) and light_level <= 8)
            or coal == 0
        ):
            needs.append(
                SurvivalNeed(
                    key="torch",
                    label_zh="缺火把",
                    detail_zh="缺煤，有镐可就近挖露面煤矿做火把",
                    skill_id="collect_blocks",
                    params={"block": "coal_ore", "count": 2, "radius": 24},
                    say_zh="咱们缺火把，我去附近看看有没有露面煤矿挖点！",
                )
            )
        else:
            needs.append(
                SurvivalNeed(
                    key="torch",
                    label_zh="缺火把",
                    detail_zh="缺煤和镐子",
                    skill_id=None,
                )
            )

    # 4. Edible food (minimum: 4 non-rotten foods — prefer nearby chest before hunting)
    if good_food < MIN_GOOD_FOOD:
        chest_food = find_nearby_chest_item(_GOOD_FOODS_PRIORITY, observation, world_memory)
        livestock = _nearest_visible_livestock(observation, max_dist=20.0)
        if chest_food is not None:
            take = min(8, chest_food.count)
            needs.append(
                SurvivalNeed(
                    key="food",
                    label_zh="缺口粮",
                    detail_zh=f"附近箱子有{chest_food.item}x{chest_food.count}，直接取用",
                    skill_id="chest",
                    params={"action": "withdraw", "item": chest_food.item, "count": take, "maxDistance": 20},
                    say_zh="我身上口粮快没了，先去旁边箱子拿点吃的！",
                )
            )
        elif livestock and day_phase != "night":
            needs.append(
                SurvivalNeed(
                    key="food",
                    label_zh="缺口粮",
                    detail_zh=f"附近有{livestock}可顺手打2只补肉",
                    skill_id="attack_mob",
                    params={"target": livestock, "count": 2, "radius": 20},
                    say_zh="我包里没啥正经吃的，顺手去打两只猎物补点肉！",
                )
            )
        else:
            needs.append(
                SurvivalNeed(
                    key="food",
                    label_zh="缺口粮",
                    detail_zh="目前缺可食用食物(仅腐肉不算)",
                    skill_id=None,
                )
            )

    # 5. Opportunistic upgrade: wooden sword -> stone sword when cobblestone already in pocket
    if has_sword and not has_stone_or_better_sword and cobble >= 2:
        if _can_craft_3x3_wood_tool(observation, counts, planks_needed=0, sticks_needed=1):
            needs.append(
                SurvivalNeed(
                    key="upgrade_sword",
                    label_zh="可升级石剑",
                    detail_zh="圆石已够，可直接把木剑升级为石剑",
                    skill_id="craft_item",
                    params={"item": "stone_sword", "count": 1},
                    say_zh="圆石凑够啦，我顺手把木剑升级成石剑！",
                )
            )

    return needs


def recommend_survival_action(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
    *,
    max_host_distance: float = 24.0,
    allow_outdoor_forage: bool = False,
) -> SurvivalNeed | None:
    """Pick one safe autonomous survival action when the bot is idle, safe, and near host.

    By default (``allow_outdoor_forage=False``), unprompted self-supply performs
    non-disruptive in-inventory crafting (``craft_item``), scarce nearby ``coal_ore``
    collection when exposed coal is visibly nearby, and safe daytime hunting of 1-2
    nearby visible livestock (``attack_mob``) when low on edible food — never
    unilaterally wandering off to chop trees or dig stone tunnels without player approval.
    """
    if not isinstance(observation, Mapping):
        return None
    bot = observation.get("bot")
    host = observation.get("host")
    if not isinstance(bot, Mapping) or not isinstance(host, Mapping) or not host.get("present"):
        return None
    if observation.get("currentTask") is not None:
        return None
    health = bot.get("health")
    if isinstance(health, (int, float)) and float(health) <= 10.0:
        return None
    if bot.get("onFire") is True or bot.get("inWater") is True:
        return None
    host_dist = host.get("distance")
    if isinstance(host_dist, (int, float)) and float(host_dist) > max_host_distance:
        return None
    inv = observation.get("inventory")
    if isinstance(inv, list) and len(inv) >= 34:
        return None
    entities = observation.get("entities")
    if isinstance(entities, list):
        for ent in entities:
            if not isinstance(ent, Mapping):
                continue
            if ent.get("category") == "hostile":
                d = ent.get("distance")
                if isinstance(d, (int, float)) and float(d) <= 10.0:
                    return None
    world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
    nearby_res = world.get("nearbyResources") if isinstance(world, Mapping) else None
    nearby_names = {
        _bare(str(r.get("name") or ""))
        for r in (nearby_res if isinstance(nearby_res, list) else [])
        if isinstance(r, Mapping) and r.get("name")
    }
    for need in assess_survival_needs(observation, world_memory=world_memory):
        if need.skill_id is None:
            continue
        if allow_outdoor_forage:
            return need
        if need.skill_id == "craft_item":
            return need
        if need.skill_id == "chest" and need.params.get("action") == "withdraw":
            return need
        if (
            need.skill_id == "attack_mob"
            and _bare(str(need.params.get("target") or "")) in _LIVESTOCK
        ):
            return need
        if (
            need.skill_id == "collect_blocks"
            and _bare(str(need.params.get("block") or "")) in ("coal_ore", "deepslate_coal_ore")
            and ("coal_ore" in nearby_names or "deepslate_coal_ore" in nearby_names)
        ):
            return need
    return None


@dataclass(frozen=True)
class OreStockSpec:
    key: str
    label_zh: str
    ore_blocks: tuple[str, ...]
    stock_items: tuple[str, ...]
    storage_blocks: tuple[str, ...]
    target: int
    priority: int  # higher = rarer / preferred first


ORE_STOCK_SPECS: tuple[OreStockSpec, ...] = (
    OreStockSpec("ancient_debris", "远古残骸", ("ancient_debris",), ("ancient_debris", "netherite_scrap", "netherite_ingot"), ("netherite_block",), target=8, priority=100),
    OreStockSpec("diamond", "钻石", ("diamond_ore", "deepslate_diamond_ore"), ("diamond",), ("diamond_block",), target=8, priority=90),
    OreStockSpec("emerald", "绿宝石", ("emerald_ore", "deepslate_emerald_ore"), ("emerald",), ("emerald_block",), target=6, priority=80),
    OreStockSpec("gold", "金", ("gold_ore", "deepslate_gold_ore"), ("raw_gold", "gold_ingot"), ("gold_block", "raw_gold_block"), target=12, priority=70),
    OreStockSpec("iron", "铁", ("iron_ore", "deepslate_iron_ore"), ("raw_iron", "iron_ingot"), ("iron_block", "raw_iron_block"), target=24, priority=60),
    OreStockSpec("coal", "煤", ("coal_ore", "deepslate_coal_ore"), ("coal", "charcoal"), ("coal_block",), target=24, priority=50),
    OreStockSpec("redstone", "红石", ("redstone_ore", "deepslate_redstone_ore"), ("redstone",), ("redstone_block",), target=12, priority=40),
    OreStockSpec("lapis", "青金石", ("lapis_ore", "deepslate_lapis_ore"), ("lapis_lazuli",), ("lapis_block",), target=12, priority=35),
    OreStockSpec("copper", "铜", ("copper_ore", "deepslate_copper_ore"), ("raw_copper", "copper_ingot"), ("copper_block", "raw_copper_block"), target=16, priority=30),
)
_ORE_SPEC_BY_BLOCK: dict[str, OreStockSpec] = {
    blk: spec for spec in ORE_STOCK_SPECS for blk in spec.ore_blocks
}


def combined_resource_counts(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
) -> dict[str, int]:
    """Sum item counts across Bot's current inventory/equipment AND remembered chests."""
    counts = _counts_with_equipment(observation)
    if world_memory is not None:
        list_chests = getattr(world_memory, "list_chests", None)
        if callable(list_chests):
            try:
                for chest in list_chests():
                    for entry in getattr(chest, "items", ()) or ():
                        if not isinstance(entry, Mapping):
                            continue
                        name = entry.get("name")
                        cnt = entry.get("count")
                        if isinstance(name, str) and name and isinstance(cnt, int) and cnt > 0:
                            bare = _bare(name)
                            counts[bare] = counts.get(bare, 0) + cnt
            except Exception:
                pass
    return counts


def ore_deficit_for_block(
    block_name: str,
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
) -> tuple[int, int, int, OreStockSpec] | None:
    """Return (current_stock, target, deficit, spec) for an ore block using inventory + chests."""
    spec = _ORE_SPEC_BY_BLOCK.get(_bare(block_name))
    if spec is None:
        return None
    totals = combined_resource_counts(observation, world_memory)
    stock = sum(totals.get(item, 0) for item in spec.stock_items) + (
        sum(totals.get(blk, 0) for blk in spec.storage_blocks) * 9
    )
    deficit = max(0, spec.target - stock)
    return stock, spec.target, deficit, spec


def format_ore_stock_zh(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
) -> str:
    """Compact 1-line summary of combined (backpack + chest memory) ore stocks and deficits."""
    totals = combined_resource_counts(observation, world_memory)
    pieces: list[str] = []
    for key in ("coal", "iron", "copper", "gold", "diamond"):
        spec = next(s for s in ORE_STOCK_SPECS if s.key == key)
        stock = sum(totals.get(item, 0) for item in spec.stock_items) + (
            sum(totals.get(blk, 0) for blk in spec.storage_blocks) * 9
        )
        deficit = max(0, spec.target - stock)
        tag = "足" if deficit == 0 else f"缺{deficit}"
        pieces.append(f"{spec.label_zh}{stock}/{spec.target}({tag})")
    src = "背包+仓库" if world_memory is not None else "背包"
    return f"矿石库存({src})：" + "、".join(pieces)


def format_survival_needs_zh(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
) -> str:
    """Compact 1-line summary of minimum survival supply gaps for LLM prompts."""
    needs = assess_survival_needs(observation, world_memory=world_memory)
    if not needs:
        return "最低生存物资：齐备（武器/镐/火把/口粮均满足）"
    parts = [f"{n.label_zh}({n.detail_zh})" for n in needs[:4]]
    return "最低生存缺口：" + "；".join(parts)


__all__ = [
    "SurvivalNeed",
    "MIN_TORCHES",
    "MIN_GOOD_FOOD",
    "assess_survival_needs",
    "recommend_survival_action",
    "format_survival_needs_zh",
]
