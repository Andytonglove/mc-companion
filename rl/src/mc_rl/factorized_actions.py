"""Factorized combat actions: move x combat x jump.

Move:   0 none, 1 forward, 2 back, 3 left, 4 right, 5 sprint-forward
Combat: 0 none, 1 attack, 2 shield
Jump:   0 no, 1 yes

The wrapper keeps automatic yaw/pitch aiming and maps the three branches onto
the bridge's existing 9-field action vector. Unlike the flat 13-action wrapper,
shield can be held while moving/rotating; attack can also be combined with
movement without enumerating every combination as a separate action.
"""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from mc_rl.env import COMBAT_FEATURE_NAMES
I = {n: i for i, n in enumerate(COMBAT_FEATURE_NAMES)}
MOVE_NONE, MOVE_FORWARD, MOVE_BACK, MOVE_LEFT, MOVE_RIGHT, MOVE_SPRINT = range(6)
COMBAT_NONE, COMBAT_ATTACK, COMBAT_SHIELD = range(3)

class FactorizedCombatEnv(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.MultiDiscrete([6, 3, 2])
        self._obs = np.zeros(170, dtype=np.float32)

    def reset(self, **kwargs):
        o, info = self.env.reset(**kwargs)
        self._obs = np.asarray(o, dtype=np.float32)
        return o, info

    def _aim(self, a: np.ndarray) -> None:
        yaw = float(self._obs[I['yawError']]) * np.pi
        pitch = float(self._obs[I['pitchError']]) * (np.pi / 2)
        y = 3
        if yaw > 0.25: y = 6
        elif yaw > 0.08: y = 5
        elif yaw > 0.02: y = 4
        elif yaw < -0.25: y = 0
        elif yaw < -0.08: y = 1
        elif yaw < -0.02: y = 2
        a[2] = y
        a[3] = 0 if pitch < -0.08 else (2 if pitch > 0.08 else 1)

    def action(self, act):
        move, combat, jump = (int(x) for x in np.asarray(act).reshape(-1))
        if not (0 <= move < 6 and 0 <= combat < 3 and 0 <= jump < 2):
            raise ValueError(f'invalid factorized action {(move, combat, jump)}')
        a = np.zeros(9, dtype=np.int64)
        self._aim(a)
        if move == MOVE_FORWARD:
            a[0] = 1
        elif move == MOVE_BACK:
            a[0] = 2
        elif move == MOVE_LEFT:
            a[1] = 1
        elif move == MOVE_RIGHT:
            a[1] = 2
        elif move == MOVE_SPRINT:
            a[0] = 1; a[7] = 1
        if combat == COMBAT_ATTACK:
            a[4] = 1
        elif combat == COMBAT_SHIELD:
            a[5] = 1
        if jump == 1:
            a[6] = 1
        return a

    def step(self, act):
        o, r, term, trunc, info = self.env.step(self.action(act))
        self._obs = np.asarray(o, dtype=np.float32)
        return o, r, term, trunc, info
