"""Guarded-policy rule tests (no live bridge)."""

from __future__ import annotations

import unittest

import numpy as np

from support import zero_obs

from mc_rl.env import ACTION_NVEC, EnvConfigError
from mc_rl.guard import apply_duel_guard
from mc_rl.imitation import teacher_action


class DuelGuardTest(unittest.TestCase):
    def test_aim_heads_come_from_the_teacher(self) -> None:
        obs = zero_obs(0)
        obs[3] = 0.2  # yaw error
        obs[4] = 0.2  # pitch error
        action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        guarded = apply_duel_guard(action, obs)
        teacher = teacher_action(obs, "duel", duel_style="kite")
        self.assertEqual(int(guarded[2]), int(teacher[2]))
        self.assertEqual(int(guarded[3]), int(teacher[3]))

    def test_shield_is_forced_when_not_attacking(self) -> None:
        obs = zero_obs(0)
        action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        guarded = apply_duel_guard(action, obs)
        self.assertEqual(int(guarded[4]), 0)
        self.assertEqual(int(guarded[5]), 1)

    def test_attack_is_preserved(self) -> None:
        obs = zero_obs(0)
        obs[2] = 2.6 / 12
        obs[7] = 1.0
        obs[8] = 1.0
        obs[30] = 1.0
        obs[15] = 1.0
        action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        action[4] = 1
        guarded = apply_duel_guard(action, obs)
        self.assertEqual(int(guarded[4]), 1)
        self.assertEqual(int(guarded[5]), 0, "shield stays down on an attack step")

    def test_rejects_bad_shape_and_style(self) -> None:
        action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        with self.assertRaises(EnvConfigError):
            apply_duel_guard(action, np.zeros(47, dtype=np.float32))
        with self.assertRaises(EnvConfigError):
            apply_duel_guard(action, zero_obs(0), duel_style="berserk")


if __name__ == "__main__":
    unittest.main()
