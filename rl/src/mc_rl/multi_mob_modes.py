"""Action-mode wrappers for the multi-mob target-selection experiments.

A = TargetLockEnv: target head only; yaw/pitch are fixed neutral and the bridge
    performs a full lookAt lock on the selected target.
B = MicroLockEnv: target head + yaw/pitch direction head; the bridge only
    performs a fine lock when the target is already inside a 20-degree cone.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from mc_rl.multi_mob_env import MultiMobEnv

# target + forward + strafe + attack + shield + jump + sprint + use
TARGET_LOCK_NVEC = (5, 3, 3, 2, 2, 2, 2, 3)


class TargetLockEnv(MultiMobEnv):
    """Entity targeting + full automatic lock; no learned yaw/pitch."""

    def __init__(self, host='127.0.0.1', port=8910):
        super().__init__(host=host, port=port, assist='full')
        self.action_space = spaces.MultiDiscrete(TARGET_LOCK_NVEC)

    def step(self, action):
        a = np.asarray(action).reshape(-1).astype(int)
        if a.shape != (len(TARGET_LOCK_NVEC),):
            raise ValueError(f'TargetLockEnv expects {len(TARGET_LOCK_NVEC)} heads, got {a.shape}')
        full = np.asarray([a[0], a[1], a[2], 3, 1, a[3], a[4], a[5], a[6], a[7]], dtype=np.int64)
        return super().step(full)


class MicroLockEnv(MultiMobEnv):
    """Target head + direction head; assist applies only inside a 20-degree cone."""

    def __init__(self, host='127.0.0.1', port=8910):
        super().__init__(host=host, port=port, assist='micro')
