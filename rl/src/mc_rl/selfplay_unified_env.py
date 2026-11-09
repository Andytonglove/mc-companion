"""Adapter: 40-dim self-play observations -> 92-dim combat observation."""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from .env import COMBAT_FEATURE_NAMES, MinecraftEnv
from .selfplay_env import SelfPlayEnv

_INDEX = {name: i for i, name in enumerate(COMBAT_FEATURE_NAMES)}
SIZE = len(COMBAT_FEATURE_NAMES)


def map_observation(obs40: np.ndarray, *, self_yaw: float = 0.0, self_pitch: float = 0.0) -> np.ndarray:
    """Map the live self-play 40-vector into the combat-v2 92-vector.

    Player targets are encoded as targetOther with targetHeight=1.8 so the
    existing mob policy can consume them without a new model head.
    """
    o = np.asarray(obs40, dtype=np.float32)
    out = np.zeros(SIZE, dtype=np.float32)
    def put(name, value):
        if name in _INDEX:
            out[_INDEX[name]] = float(value)
    dist = float(o[2]) * 12.0
    yaw = float(o[3]) * np.pi
    pitch = float(o[4]) * (np.pi / 2)
    put('selfHealth', o[0])
    put('selfAbsorption', 0.0)
    put('selfFood', 1.0)
    put('armorPoints', 0.0)
    put('weaponDamage', 6.0 / 10.0)
    put('weaponSpeed', 4.0 / 4.0)
    put('shieldActive', 0.0)
    put('attackCooldown', o[12])
    put('onGround', o[8])
    put('velocityForward', o[9])
    put('velocityRight', o[10])
    put('velocityY', o[11])
    put('selfX', o[5])
    put('selfZ', o[6])
    put('boundaryDistance', o[7])
    put('targetPresent', 1.0)
    put('targetZombie', 0.0)
    put('targetSkeleton', 0.0)
    put('targetCreeper', 0.0)
    put('targetOther', 1.0)  # player target
    put('distance', min(1.0, dist / 16.0))
    put('targetDx', (dist * np.sin(yaw)) / 16.0)
    put('targetDz', (dist * np.cos(yaw)) / 16.0)
    put('targetDy', 0.0)
    put('yawError', yaw / np.pi)
    put('pitchError', pitch / (np.pi / 2))
    put('visible', 1.0)
    put('targetVelocityForward', o[15])
    put('targetVelocityRight', o[16])
    put('targetHealth', o[1])
    put('estimatedTargetHealth', o[1])
    put('targetHealthUncertainty', 0.2)
    put('estimatedTargetReady', 0.5)
    put('targetReadyUncertainty', 1.0)
    put('inAttackRange', o[13])
    put('targetArmorPoints', 0.0)
    put('targetWeaponClass', 2.0 / 2.0)  # sword class
    put('ageSinceTargetSwing', o[28])
    put('ageSinceTargetHit', o[28])
    put('targetAttacksLast2s', 1.0 if o[28] < 0.5 else 0.0)
    put('recentSelfDamage', o[24])
    put('recentTargetDamage', o[25])
    put('projectileAge', 1.0)
    put('projectileThreat', 0.0)
    put('fuseEstimate', 0.0)
    put('timeRemaining', o[23])
    put('edgeForward', 1.0 - o[29])
    put('edgeBack', 1.0 - o[32])
    put('edgeLeft', 1.0 - o[30])
    put('edgeRight', 1.0 - o[31])
    put('frontBlocked', o[29])
    put('jumpReady', o[33])
    put('sprintActive', o[34])
    put('selfYaw', self_yaw / np.pi)
    put('selfPitch', self_pitch / (np.pi / 2))
    put('selfFireTicks', 0.0)
    put('targetHeight', (o[38] * 2.0) / 2.0)
    put('usingItem', 0.0)
    put('bowDrawTicks', 0.0)
    put('arrowCount', 0.0)
    put('selectedItemClass', 1.0 / 3.0)  # sword class
    put('offhandShield', 0.0)
    put('projectileInFlight', 0.0)
    put('lastProjectileAge', 1.0)
    put('aimArc', 0.0)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


class SelfPlayUnifiedEnv(SelfPlayEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(-1.0, 1.0, (SIZE,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.last_raw = obs.copy()
        return map_observation(obs, self_yaw=self.self_yaw, self_pitch=self.self_pitch), info

    def step(self, action):
        obs, reward, term, trunc, info = super().step(action)
        self.last_raw = obs.copy()
        return map_observation(obs, self_yaw=self.self_yaw, self_pitch=self.self_pitch), reward, term, trunc, info
