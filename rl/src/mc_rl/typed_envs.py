"""Wrap 92-dim combat envs with entity-type one-hot + traits (168 dims)."""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from .entity_types import VECTOR_SIZE, type_vector
from .mask import MaskedCombatEnv
from .selfplay_unified_env import SelfPlayUnifiedEnv
from .selfplay_env import SelfPlayEnv


class TypedCombatEnv(MaskedCombatEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._type = np.zeros(VECTOR_SIZE, dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (92 + VECTOR_SIZE,), dtype=np.float32)

    def _augment(self, obs):
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._type]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._type = type_vector(self.opponent)
        return self._augment(obs), info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        return self._augment(obs), r, term, trunc, info


class TypedSelfPlayEnv(SelfPlayUnifiedEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._type = type_vector("player")
        self.observation_space = spaces.Box(-np.inf, np.inf, (92 + VECTOR_SIZE,), dtype=np.float32)

    def _augment(self, obs):
        return np.concatenate([np.asarray(obs, dtype=np.float32), self._type]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        return self._augment(obs), info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        return self._augment(obs), r, term, trunc, info
