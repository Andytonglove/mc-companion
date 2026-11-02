"""Flat semantic action wrapper over TypedSelfPlayEnv.

RL chooses 13 high-level actions; the wrapper handles yaw/pitch aiming.
"""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from mc_rl.env import COMBAT_FEATURE_NAMES
I = {n: i for i, n in enumerate(COMBAT_FEATURE_NAMES)}

class DiscreteCombatEnv(gym.ActionWrapper):
    ACTIONS = (
        'noop', 'forward', 'back', 'left', 'right', 'attack',
        'forward_attack', 'left_attack', 'right_attack',
        'back_attack', 'jump_attack', 'sprint_attack', 'shield',
    )
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))
        self._obs = np.zeros(170, dtype=np.float32)

    def reset(self, **kwargs):
        o, info = self.env.reset(**kwargs)
        self._obs = np.asarray(o, dtype=np.float32)
        return o, info

    def _aim(self, a):
        yaw = float(self._obs[I['yawError']]) * np.pi
        pitch = float(self._obs[I['pitchError']]) * (np.pi / 2)
        y = 3
        if yaw > 0.25: y = 6
        elif yaw > 0.08: y = 5
        elif yaw > 0.02: y = 4
        elif yaw < -0.25: y = 0
        elif yaw < -0.08: y = 1
        elif yaw < -0.02: y = 2
        p = 0 if pitch < -0.08 else (2 if pitch > 0.08 else 1)
        a[2] = y; a[3] = p

    def action(self, act):
        a = np.zeros(9, dtype=np.int64)
        self._aim(a)
        k = int(act)
        if k == 1: a[0] = 1
        elif k == 2: a[0] = 2
        elif k == 3: a[1] = 1
        elif k == 4: a[1] = 2
        elif k == 5: a[4] = 1
        elif k == 6: a[0] = 1; a[4] = 1
        elif k == 7: a[1] = 1; a[4] = 1
        elif k == 8: a[1] = 2; a[4] = 1
        elif k == 9: a[0] = 2; a[4] = 1
        elif k == 10: a[6] = 1; a[4] = 1
        elif k == 11: a[0] = 1; a[7] = 1; a[4] = 1
        elif k == 12: a[5] = 1
        return a

    def step(self, act):
        o, r, term, trunc, info = self.env.step(self.action(act))
        self._obs = np.asarray(o, dtype=np.float32)
        return o, r, term, trunc, info
