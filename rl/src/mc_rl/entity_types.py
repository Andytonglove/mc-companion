"""Entity-type registry: one-hot category + numeric traits.

Covers the 1.21.6 attackable mobs, passive animals and players. Unknown
entities fall back to the last one-hot slot and generic traits.
"""
from __future__ import annotations

import numpy as np

TYPES = [
    "unknown", "player",
    # hostile
    "zombie", "husk", "drowned", "skeleton", "stray", "bogged", "wither_skeleton",
    "creeper", "spider", "cave_spider", "enderman", "witch", "pillager", "vindicator",
    "evoker", "ravager", "phantom", "blaze", "ghast", "slime", "magma_cube",
    "silverfish", "endermite", "guardian", "elder_guardian", "shulker", "piglin",
    "piglin_brute", "zombified_piglin", "hoglin", "zoglin", "warden", "breeze",
    "wither", "ender_dragon",
    # passive / neutral
    "cow", "pig", "sheep", "chicken", "rabbit", "horse", "donkey", "mule", "llama",
    "wolf", "cat", "ocelot", "fox", "panda", "polar_bear", "turtle", "axolotl",
    "bee", "parrot", "bat", "squid", "glow_squid", "cod", "salmon", "tropical_fish",
    "pufferfish", "frog", "tadpole", "goat", "camel", "sniffer", "armadillo",
]
# 64 slots; append unknown/trailing zeros if list is shorter.
SIZE = 64
TRAITS = [
    "max_hp", "armor", "damage", "attack_range", "speed", "height", "width",
    "ranged", "explosive", "flying", "undead", "arthropod", "illager", "passive",
]
TRAIT_SIZE = len(TRAITS)
VECTOR_SIZE = SIZE + TRAIT_SIZE
_INDEX = {name: i for i, name in enumerate(TYPES)}
STATS = {
    "player": (20, 0, 6, 3, 1, 1.8, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "zombie": (20, 2, 3, 2.6, 0.23, 1.95, 0.6, 0, 0, 0, 1, 0, 0, 0),
    "husk": (20, 2, 3, 2.6, 0.23, 1.95, 0.6, 0, 0, 0, 1, 0, 0, 0),
    "drowned": (20, 2, 3, 2.6, 0.23, 1.95, 0.6, 0, 0, 0, 1, 0, 0, 0),
    "skeleton": (20, 0, 2, 10, 0.25, 1.99, 0.6, 1, 0, 0, 1, 0, 0, 0),
    "stray": (20, 0, 2, 10, 0.25, 1.99, 0.6, 1, 0, 0, 1, 0, 0, 0),
    "bogged": (16, 0, 2, 10, 0.25, 1.99, 0.6, 1, 0, 0, 1, 0, 0, 0),
    "wither_skeleton": (20, 2, 3, 2.6, 0.25, 2.4, 0.7, 0, 0, 0, 1, 0, 0, 0),
    "creeper": (20, 0, 0, 3, 0.25, 1.7, 0.6, 0, 1, 0, 0, 0, 0, 0),
    "spider": (16, 0, 2, 2.6, 0.3, 0.9, 1.4, 0, 0, 0, 0, 1, 0, 0),
    "cave_spider": (12, 0, 2, 2.6, 0.3, 0.5, 1.4, 0, 0, 0, 0, 1, 0, 0),
    "enderman": (40, 0, 7, 3, 0.3, 2.9, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "witch": (26, 0, 5, 8, 0.25, 1.95, 0.6, 1, 0, 0, 0, 0, 0, 0),
    "pillager": (24, 0, 5, 10, 0.25, 1.95, 0.6, 1, 0, 0, 0, 0, 1, 0),
    "vindicator": (24, 0, 7, 2.6, 0.25, 1.95, 0.6, 0, 0, 0, 0, 0, 1, 0),
    "evoker": (24, 0, 6, 10, 0.25, 1.95, 0.6, 1, 0, 0, 0, 0, 1, 0),
    "ravager": (100, 0, 12, 2.6, 0.3, 2.2, 1.9, 0, 0, 0, 0, 0, 1, 0),
    "phantom": (20, 0, 2, 2.6, 0.3, 0.5, 0.9, 0, 0, 1, 0, 0, 0, 0),
    "blaze": (20, 0, 6, 10, 0.25, 1.8, 0.6, 1, 0, 1, 0, 0, 0, 0),
    "ghast": (10, 0, 8, 20, 0.2, 4, 4, 1, 0, 1, 0, 0, 0, 0),
    "slime": (16, 0, 2, 2.6, 0.25, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    "magma_cube": (16, 0, 3, 2.6, 0.25, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    "silverfish": (8, 0, 1, 2.6, 0.3, 0.3, 0.4, 0, 0, 0, 0, 1, 0, 0),
    "endermite": (8, 0, 2, 2.6, 0.3, 0.3, 0.4, 0, 0, 0, 0, 0, 0, 0),
    "guardian": (30, 0, 6, 15, 0.25, 0.85, 0.85, 1, 0, 0, 0, 0, 0, 0),
    "elder_guardian": (80, 0, 8, 15, 0.25, 2, 2, 1, 0, 0, 0, 0, 0, 0),
    "shulker": (30, 0, 4, 15, 0.2, 1, 1, 1, 0, 0, 0, 0, 0, 0),
    "piglin": (16, 0, 5, 2.6, 0.25, 1.95, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "piglin_brute": (50, 0, 7, 2.6, 0.25, 1.95, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "zombified_piglin": (20, 2, 5, 2.6, 0.25, 1.95, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "hoglin": (40, 0, 6, 2.6, 0.3, 1.4, 1.4, 0, 0, 0, 0, 0, 0, 0),
    "zoglin": (40, 0, 6, 2.6, 0.3, 1.4, 1.4, 0, 0, 0, 0, 0, 0, 0),
    "warden": (500, 0, 30, 3, 0.3, 2.9, 0.9, 0, 0, 0, 0, 0, 0, 0),
    "breeze": (30, 0, 3, 10, 0.3, 1.8, 0.6, 1, 0, 0, 0, 0, 0, 0),
    "wither": (300, 0, 8, 10, 0.3, 3.5, 3, 1, 0, 1, 0, 0, 0, 0),
    "ender_dragon": (200, 0, 10, 10, 0.3, 3.5, 3, 1, 0, 1, 0, 0, 0, 0),
    "cow": (10, 0, 1, 2, 0.1, 1.4, 0.9, 0, 0, 0, 0, 0, 0, 1),
    "pig": (10, 0, 1, 2, 0.1, 0.9, 0.9, 0, 0, 0, 0, 0, 0, 1),
    "sheep": (8, 0, 1, 2, 0.1, 1.3, 0.9, 0, 0, 0, 0, 0, 0, 1),
    "chicken": (4, 0, 1, 2, 0.1, 0.7, 0.4, 0, 0, 0, 0, 0, 0, 1),
    "rabbit": (3, 0, 1, 2, 0.1, 0.5, 0.4, 0, 0, 0, 0, 0, 0, 1),
    "horse": (20, 0, 1, 2, 0.1, 1.6, 1.4, 0, 0, 0, 0, 0, 0, 1),
    "wolf": (8, 0, 4, 2, 0.1, 0.85, 0.6, 0, 0, 0, 0, 0, 0, 0),
    "cat": (10, 0, 1, 2, 0.1, 0.7, 0.6, 0, 0, 0, 0, 0, 0, 1),
    "fox": (10, 0, 1, 2, 0.1, 0.7, 0.6, 0, 0, 0, 0, 0, 0, 1),
    "panda": (20, 0, 1, 2, 0.1, 1.25, 1.3, 0, 0, 0, 0, 0, 0, 1),
    "polar_bear": (30, 0, 4, 2, 0.1, 1.4, 1.4, 0, 0, 0, 0, 0, 0, 0),
    "turtle": (30, 0, 1, 2, 0.1, 0.4, 1.2, 0, 0, 0, 0, 0, 0, 1),
    "axolotl": (14, 0, 1, 2, 0.1, 0.4, 0.6, 0, 0, 0, 0, 0, 0, 1),
    "bee": (10, 0, 2, 2, 0.1, 0.6, 0.6, 0, 0, 1, 0, 1, 0, 0),
    "parrot": (6, 0, 1, 2, 0.1, 0.9, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "bat": (6, 0, 0, 2, 0.1, 0.9, 0.5, 0, 0, 1, 0, 0, 0, 1),
    "squid": (10, 0, 0, 2, 0.1, 0.8, 0.8, 0, 0, 0, 0, 0, 0, 1),
    "glow_squid": (10, 0, 0, 2, 0.1, 0.8, 0.8, 0, 0, 0, 0, 0, 0, 1),
    "cod": (3, 0, 0, 2, 0.1, 0.3, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "salmon": (3, 0, 0, 2, 0.1, 0.4, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "tropical_fish": (3, 0, 0, 2, 0.1, 0.4, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "pufferfish": (3, 0, 1, 2, 0.1, 0.4, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "frog": (10, 0, 1, 2, 0.1, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 1),
    "tadpole": (6, 0, 0, 2, 0.1, 0.3, 0.3, 0, 0, 0, 0, 0, 0, 1),
    "goat": (10, 0, 2, 2, 0.1, 0.9, 0.9, 0, 0, 0, 0, 0, 0, 1),
    "camel": (32, 0, 1, 2, 0.1, 2.4, 1.7, 0, 0, 0, 0, 0, 0, 1),
    "sniffer": (14, 0, 1, 2, 0.1, 1.75, 1.9, 0, 0, 0, 0, 0, 0, 1),
    "armadillo": (12, 0, 1, 2, 0.1, 0.7, 0.7, 0, 0, 0, 0, 0, 0, 1),
}

def _vec_for(name: str) -> np.ndarray:
    out = np.zeros(VECTOR_SIZE, dtype=np.float32)
    key = name.lower().replace("minecraft:", "").replace(" ", "_")
    idx = _INDEX.get(key, 0)
    out[idx] = 1.0
    stats = STATS.get(key, STATS["cow"])
    for i, value in enumerate(stats):
        out[SIZE + i] = min(1.0, float(value) / 100.0 if i in (0, 1, 2, 3) else float(value) / 10.0)
    return out

def type_vector(name: str | None) -> np.ndarray:
    return _vec_for(name or "unknown")
