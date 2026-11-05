"""Staged attack curriculum using action masks."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from mc_rl.env import COMBAT_FEATURE_NAMES

I = {n: i for i, n in enumerate(COMBAT_FEATURE_NAMES)}

class StagedAttackEnv(gym.Wrapper):
    def __init__(self, env, stage_attack=2000, stage_mix=4000, close_dist=0.25):
        super().__init__(env)
        self.stage_attack = int(stage_attack)
        self.stage_mix = int(stage_mix)
        self.close_dist = float(close_dist)
        self.seen = 0
        self._obs = np.zeros(170, dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([6, 3, 2])

    def reset(self, **kwargs):
        o, info = self.env.reset(**kwargs)
        self._obs = np.asarray(o, dtype=np.float32)
        return o, info

    def step(self, action):
        out = self.env.step(action)
        self._obs = np.asarray(out[0], dtype=np.float32)
        self.seen += 1
        return out

    def action_masks(self) -> np.ndarray:
        # flattened [move(6), combat(3), jump(2)]
        mask = np.ones(11, dtype=bool)
        close = float(self._obs[I['distance']]) <= self.close_dist
        if self.seen < self.stage_attack:
            if close:
                mask[6] = False   # none
                mask[8] = False   # shield
                mask[7] = True    # attack
            else:
                mask[7] = False   # don't attack from far
                mask[8] = False
                mask[6] = True    # none; allow move
        elif self.seen < self.stage_mix:
            if close:
                mask[6] = False
                mask[7] = True
                mask[8] = True
        return mask
