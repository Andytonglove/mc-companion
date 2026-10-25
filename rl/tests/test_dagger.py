"""DAgger rollout/labelling tests (no live bridge, no BC training)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from support import FakeModel, FakeRLEnv

from mc_rl.dagger import DaggerConfig, _stack_rollouts, rollout_episode
from mc_rl.env import ACTION_NVEC, OBSERVATION_SIZE, EnvConfigError
from mc_rl.imitation import teacher_action


class DaggerRolloutTest(unittest.TestCase):
    def test_rollout_labels_learner_states_with_teacher_actions(self) -> None:
        env = FakeRLEnv(episode_len=3, outcomes=["kill"])
        model = FakeModel(action=[1, 0, 3, 0, 1, 0, 0, 0])
        bucket, meta = rollout_episode(
            env,
            model,
            seed=7,
            task="duel",
            options={"task": "duel", "stage": "stationary"},
            max_steps=10,
        )
        self.assertEqual(len(bucket["observations"]), 3)
        self.assertEqual(np.asarray(bucket["actions"]).shape, (3, len(ACTION_NVEC)))
        self.assertEqual(meta["outcome"], "kill")
        self.assertTrue(meta["complete"])
        for observation, action in zip(bucket["observations"], bucket["actions"]):
            np.testing.assert_array_equal(action, teacher_action(observation, "duel"))

    def test_local_step_limit_is_marked_not_claimed_as_terminal(self) -> None:
        env = FakeRLEnv(episode_len=50, outcomes=["kill"])
        model = FakeModel()
        _, meta = rollout_episode(
            env,
            model,
            seed=7,
            task="duel",
            options={"task": "duel", "stage": "stationary"},
            max_steps=4,
        )
        self.assertEqual(meta["reason"], "local-step-limit")
        self.assertEqual(meta["outcome"], "incompleteOther")
        self.assertFalse(meta["complete"])


class StackingTest(unittest.TestCase):
    def test_aggregation_appends_rollouts_to_the_base_dataset(self) -> None:
        base = {
            "observations": np.zeros((2, OBSERVATION_SIZE), dtype=np.float32),
            "actions": np.zeros((2, len(ACTION_NVEC)), dtype=np.int64),
            "episodeIds": np.asarray(["base-1", "base-1"]),
            "rewards": np.zeros(2, dtype=np.float32),
            "terminated": np.asarray([False, True]),
            "truncated": np.asarray([False, False]),
        }
        bucket = {
            "observations": [np.ones(OBSERVATION_SIZE, dtype=np.float32)],
            "actions": [np.ones(len(ACTION_NVEC), dtype=np.int64)],
            "episodeIds": ["dagger-1"],
            "rewards": [0.5],
            "terminated": [False],
            "truncated": [False],
        }
        arrays = _stack_rollouts([bucket], base)
        self.assertEqual(arrays["observations"].shape, (3, OBSERVATION_SIZE))
        self.assertEqual(arrays["actions"].shape, (3, len(ACTION_NVEC)))
        self.assertEqual(arrays["episodeIds"].tolist(), ["base-1", "base-1", "dagger-1"])
        self.assertEqual(float(arrays["rewards"][-1]), 0.5)


class DaggerConfigTest(unittest.TestCase):
    def test_validate_rejects_task_stage_mismatch_and_bad_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "d.npz"
            model = root / "m.zip"
            dataset.write_bytes(b"x")
            model.write_bytes(b"x")
            config = DaggerConfig(dataset=dataset, model=model, run_dir=root / "run")
            config.rounds = 0
            with self.assertRaises(EnvConfigError):
                config.validate()
            config.rounds = 1
            config.task = "navigate"
            config.stage = "pursuit"
            with self.assertRaises(EnvConfigError):
                config.validate()


if __name__ == "__main__":
    unittest.main()
