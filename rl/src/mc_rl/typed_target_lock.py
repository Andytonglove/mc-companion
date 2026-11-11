"""Typed target-lock env: 102-d multi-slot obs + per-slot 58-d type vectors.

Observation:
    102 (multi-mob target-lock obs)
    + 4 slots * 58 (32 archetype one-hot + 14 traits + 12 modifiers)
    = 334

Action: TargetLockEnv 8 heads (target + forward + strafe + attack + shield +
jump + sprint + use); yaw/pitch are fixed neutral and the bridge does the
lookAt lock.  The type block is appended for every one of the four entity slots
(including ally/empty slots), so the target head sees each entity's combat
archetype before selecting it.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from mc_rl.entity_archetypes import VECTOR_SIZE, archetype_vector
from mc_rl.multi_mob_modes import TargetLockEnv

SLOTS = 4
OBS_SIZE = 334
TYPE_BLOCK = SLOTS * VECTOR_SIZE


class TypedTargetLockEnv(TargetLockEnv):
    def __init__(self, host: str = "127.0.0.1", port: int = 8910):
        super().__init__(host=host, port=port)
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), dtype=np.float32)

    def _type_block(self) -> np.ndarray:
        out = np.zeros((SLOTS, VECTOR_SIZE), dtype=np.float32)
        for i, ent in enumerate(list(self.client.entities or [])[:SLOTS]):
            out[i] = archetype_vector(ent.get("name"))
        return out.reshape(-1)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._type_block()]).astype(np.float32), info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        typed = np.concatenate([np.asarray(obs, dtype=np.float32), self._type_block()]).astype(np.float32)
        return typed, reward, done, truncated, info


class RandomizedTypedTargetLockEnv(TypedTargetLockEnv):
    """Typed target-lock env with per-episode target count/type/HP/position randomization."""

    def __init__(self, *args, max_targets: int = 3, types=("zombie", "skeleton", "spider"),
                 min_targets: int = 1, health_range=(8, 20), jitter: float = 1.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_targets = max(1, min(4, int(max_targets)))
        self.min_targets = max(1, min(self.max_targets, int(min_targets)))
        self.types = tuple(types)
        self.health_range = tuple(health_range)
        self.jitter = float(jitter)

    def reset(self, **kwargs):
        seed = kwargs.pop("seed", None)
        rng = np.random.default_rng(seed)
        n = int(rng.integers(self.min_targets, self.max_targets + 1))
        types = [str(rng.choice(self.types)) for _ in range(n)]
        healths = [int(rng.integers(self.health_range[0], self.health_range[1] + 1)) for _ in range(n)]
        base = [[5, 0], [-4, 4], [0, -5], [-5, -4]]
        positions = []
        for i in range(n):
            bx, bz = base[i % len(base)]
            positions.append([bx + float(rng.uniform(-self.jitter, self.jitter)),
                              bz + float(rng.uniform(-self.jitter, self.jitter))])
        options = dict(kwargs.pop("options", {}) or {})
        options.update({"targets": n, "types": types, "healths": healths, "positions": positions})
        return super().reset(seed=seed, options=options, **kwargs)
