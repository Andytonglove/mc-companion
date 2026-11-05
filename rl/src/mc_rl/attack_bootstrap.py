"""Force attack exploration by masking non-attack combat actions."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces

class ForcedAttackEnv(gym.Wrapper):
    def __init__(self, env, force_steps: int = 1500):
        super().__init__(env)
        self.force_steps = int(force_steps)
        self.seen_steps = 0
        self.action_space = spaces.MultiDiscrete([6, 3, 2])

    def action_masks(self) -> np.ndarray:
        # flattened [move(6), combat(3), jump(2)]
        mask = np.ones(11, dtype=bool)
        if self.seen_steps < self.force_steps:
            mask[6] = False  # combat none
            mask[8] = False  # combat shield
            mask[7] = True   # combat attack
        return mask

    def step(self, action):
        out = self.env.step(action)
        self.seen_steps += 1
        return out
