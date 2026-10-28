"""Lightweight action preprocessor for combat rollouts.

SB3's MaskablePPO is not available in this environment, so this wrapper
rewrites clearly invalid combat actions before they reach the bridge.  It does
not change the observation or action spaces.
"""

from __future__ import annotations

import numpy as np

from .env import COMBAT_FEATURE_NAMES, MinecraftEnv

_INDEX = {name: index for index, name in enumerate(COMBAT_FEATURE_NAMES)}
_HEAD_FORWARD = 0
_HEAD_STRAFE = 1
_HEAD_ATTACK = 4
_HEAD_SHIELD = 5
_HEAD_USE = 8


class MaskedCombatEnv(MinecraftEnv):
    """MinecraftEnv with deterministic combat action masking."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_observation: np.ndarray | None = None

    def reset(self, *args, **kwargs):
        observation, info = super().reset(*args, **kwargs)
        self._last_observation = np.asarray(observation, dtype=np.float32).copy()
        return observation, info

    def step(self, action):
        action = np.asarray(action, dtype=np.int64).copy()
        observation = self._last_observation
        if observation is not None and self.task == "combat" and action.shape == (9,):
            if float(observation[_INDEX["offhandShield"]]) < 0.5:
                action[_HEAD_SHIELD] = 0
            action[_HEAD_USE] = 0
            in_range = float(observation[_INDEX["inAttackRange"]]) > 0.5
            visible = float(observation[_INDEX["visible"]]) > 0.5
            cooldown = float(observation[_INDEX["attackCooldown"]])
            if not (in_range and visible) or cooldown < 0.999:
                action[_HEAD_ATTACK] = 0
            boundary = float(observation[_INDEX["boundaryDistance"]]) * 12.0
            if boundary < 1.0:
                # Backpedal toward the arena centre instead of walking out.
                self_x = float(observation[_INDEX["selfX"]]) * 12.0
                self_z = float(observation[_INDEX["selfZ"]]) * 12.0
                yaw = float(observation[_INDEX["selfYaw"]]) * np.pi
                forward_x, forward_z = -np.sin(yaw), -np.cos(yaw)
                center_dot = forward_x * (-self_x) + forward_z * (-self_z)
                action[_HEAD_FORWARD] = 1 if center_dot >= 0 else 2
                action[_HEAD_STRAFE] = 0
        result = super().step(action)
        self._last_observation = np.asarray(result[0], dtype=np.float32).copy()
        return result
