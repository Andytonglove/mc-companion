"""Combat-archetype entity encoding (v2).

Instead of one slot per species, this groups entities by *combat logic* and
keeps numeric traits + special modifiers.  The vector is:

    32 archetype one-hot + 14 traits + 12 modifiers = 58

The old ``entity_types.type_vector`` (64 species + 14 traits = 78) is left
untouched so existing 170-d checkpoints remain loadable; new typed target-lock
models use this module.
"""
from __future__ import annotations

import numpy as np

from .entity_types import STATS, TRAITS

# 32 slots, including reserved room for future combat classes.
CLASSES = [
    "unknown",
    "player",
    # passive / neutral
    "passive_animal",
    "passive_aquatic",
    "passive_flying",
    "neutral_melee",
    "neutral_special",
    # melee
    "melee_slow",
    "melee_fast",
    "melee_swarm",
    "melee_charge",
    "melee_heavy",
    "melee_jump",
    # ranged
    "ranged_bow",
    "ranged_crossbow",
    "ranged_potion",
    "ranged_fireball",
    "ranged_laser",
    "ranged_levitate",
    "ranged_wind",
    "ranged_spit",
    # special
    "explosive",
    "summoner",
    "flying_swoop",
    "boss_wither",
    "boss_dragon",
    "boss_warden",
    "other",
    "reserved_0",
    "reserved_1",
    "reserved_2",
    "reserved_3",
]
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}
CLASS_SIZE = len(CLASSES)
TRAIT_SIZE = len(TRAITS)
MODIFIERS = [
    "burn_in_day",
    "fire_immune",
    "aquatic",
    "trident_throw",
    "poison",
    "wither_effect",
    "slowness",
    "hunger",
    "teleport",
    "charge",
    "split",
    "boss_phase",
]
MODIFIER_SIZE = len(MODIFIERS)
VECTOR_SIZE = CLASS_SIZE + TRAIT_SIZE + MODIFIER_SIZE

CLASS_MAP = {
    "unknown": "unknown",
    "player": "player",
    # passive
    "cow": "passive_animal", "pig": "passive_animal", "sheep": "passive_animal",
    "chicken": "passive_animal", "rabbit": "passive_animal", "horse": "passive_animal",
    "donkey": "passive_animal", "mule": "passive_animal", "cat": "passive_animal",
    "ocelot": "passive_animal", "fox": "passive_animal", "goat": "passive_animal",
    "camel": "passive_animal", "sniffer": "passive_animal", "armadillo": "passive_animal",
    "frog": "passive_animal",
    "cod": "passive_aquatic", "salmon": "passive_aquatic",
    "tropical_fish": "passive_aquatic", "pufferfish": "passive_aquatic",
    "squid": "passive_aquatic", "glow_squid": "passive_aquatic",
    "turtle": "passive_aquatic", "axolotl": "passive_aquatic", "tadpole": "passive_aquatic",
    "bat": "passive_flying", "parrot": "passive_flying",
    # neutral
    "wolf": "neutral_melee", "polar_bear": "neutral_melee", "panda": "neutral_melee",
    "zombified_piglin": "neutral_melee", "piglin": "neutral_melee", "bee": "neutral_melee",
    "enderman": "neutral_special",
    "llama": "ranged_spit",
    # melee
    "zombie": "melee_slow", "husk": "melee_slow", "drowned": "melee_slow",
    "zombie_villager": "melee_slow",
    "spider": "melee_fast", "cave_spider": "melee_fast",
    "silverfish": "melee_swarm", "endermite": "melee_swarm",
    "hoglin": "melee_charge", "zoglin": "melee_charge", "ravager": "melee_charge",
    "vindicator": "melee_heavy", "piglin_brute": "melee_heavy", "wither_skeleton": "melee_heavy",
    "slime": "melee_jump", "magma_cube": "melee_jump",
    # ranged
    "skeleton": "ranged_bow", "stray": "ranged_bow", "bogged": "ranged_bow",
    "pillager": "ranged_crossbow",
    "witch": "ranged_potion",
    "blaze": "ranged_fireball", "ghast": "ranged_fireball",
    "guardian": "ranged_laser", "elder_guardian": "ranged_laser",
    "shulker": "ranged_levitate",
    "breeze": "ranged_wind",
    # special
    "creeper": "explosive",
    "evoker": "summoner",
    "phantom": "flying_swoop",
    "wither": "boss_wither",
    "ender_dragon": "boss_dragon",
    "warden": "boss_warden",
}

# name -> modifier names
MODIFIER_MAP = {
    "zombie": ["burn_in_day"],
    "skeleton": ["burn_in_day"],
    "drowned": ["burn_in_day", "aquatic", "trident_throw"],
    "stray": ["slowness"],
    "bogged": ["poison"],
    "husk": ["hunger"],
    "wither_skeleton": ["wither_effect", "fire_immune"],
    "zombified_piglin": ["fire_immune"],
    "blaze": ["fire_immune"],
    "ghast": ["fire_immune"],
    "magma_cube": ["fire_immune", "split"],
    "slime": ["split"],
    "cave_spider": ["poison"],
    "bee": ["poison"],
    "pufferfish": ["poison"],
    "enderman": ["teleport"],
    "hoglin": ["charge"],
    "zoglin": ["charge"],
    "ravager": ["charge"],
    "guardian": ["aquatic"],
    "elder_guardian": ["aquatic"],
    "turtle": ["aquatic"],
    "axolotl": ["aquatic"],
    "cod": ["aquatic"], "salmon": ["aquatic"],
    "tropical_fish": ["aquatic"], "pufferfish": ["aquatic"],
    "squid": ["aquatic"], "glow_squid": ["aquatic"], "tadpole": ["aquatic"],
    "wither": ["boss_phase", "wither_effect", "fire_immune"],
    "ender_dragon": ["boss_phase"],
    "warden": ["boss_phase"],
}


def _key(name: str | None) -> str:
    return (name or "unknown").lower().replace("minecraft:", "").replace(" ", "_")


def _class_for(name: str) -> str:
    key = _key(name)
    if key in CLASS_MAP:
        return CLASS_MAP[key]
    if key in ("zombie_villager",):
        return "melee_slow"
    return "other"


def archetype_vector(name: str | None) -> np.ndarray:
    """Return 58-d [32 archetype | 14 traits | 12 modifiers]."""
    key = _key(name)
    out = np.zeros(VECTOR_SIZE, dtype=np.float32)
    out[CLASS_INDEX[_class_for(key)]] = 1.0
    stats = STATS.get(key, STATS["cow"])
    trait_offset = CLASS_SIZE
    for i, value in enumerate(stats):
        # Same broad normalization as the old typed vector, but keep in [0,1].
        denom = 100.0 if i in (0, 1, 2, 3) else 10.0
        out[trait_offset + i] = min(1.0, float(value) / denom)
    mod_offset = CLASS_SIZE + TRAIT_SIZE
    for mod in MODIFIER_MAP.get(key, ()):
        out[mod_offset + MODIFIERS.index(mod)] = 1.0
    return out
