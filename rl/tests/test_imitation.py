"""Teacher-rule, demonstration and offline-BC tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from support import FakeBridge, FakeRLEnv, build_bc_dataset, zero_obs

from mc_rl.artifacts import RunDirectoryExistsError, read_json
from mc_rl.env import ACTION_NVEC, OBSERVATION_SIZE
from mc_rl.imitation import (
    BCConfig,
    CollectConfig,
    DatasetError,
    OfflineEnv,
    collect_demonstrations,
    load_dataset,
    split_episodes,
    teacher_action,
    train_bc,
)


def _obs(**values: float) -> np.ndarray:
    observation = zero_obs(0)
    for index, value in values.items():
        observation[int(index[1:])] = value
    return observation


class TeacherRuleTest(unittest.TestCase):
    def test_shape_and_ranges(self) -> None:
        action = teacher_action(np.zeros(OBSERVATION_SIZE, dtype=np.float32))
        self.assertEqual(action.shape, (len(ACTION_NVEC),))
        self.assertEqual(action.dtype, np.int64)
        self.assertTrue(np.all(action >= 0))
        self.assertTrue(np.all(action < np.asarray(ACTION_NVEC)))
        with self.assertRaises(Exception):
            teacher_action(np.zeros(31, dtype=np.float32))
        bad = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        bad[3] = np.nan
        with self.assertRaises(Exception):
            teacher_action(bad)

    def test_yaw_rule_sign_and_magnitude(self) -> None:
        # obs[3] is normalized yaw error: >0.015 and magnitude >0.06 -> ±4;
        # between 0.015 and 0.06 -> ±3; inside deadband -> 0.
        cases = {
            0.07: (4, 0, 2),
            -0.07: (1, 2, 0),
            0.03: (3, 0, 2),
            -0.03: (2, 2, 0),
            0.015: (0, 0, 0),
            -0.015: (0, 0, 0),
        }
        for yaw, (expected_yaw, expected_pitch, _) in cases.items():
            with self.subTest(yaw=yaw):
                action = teacher_action(_obs(o3=yaw))
                self.assertEqual(int(action[2]), expected_yaw)

    def test_pitch_rule(self) -> None:
        self.assertEqual(int(teacher_action(_obs(o4=0.1))[3]), 2)
        self.assertEqual(int(teacher_action(_obs(o4=-0.1))[3]), 1)
        self.assertEqual(int(teacher_action(_obs(o4=0.03))[3]), 0)
        self.assertEqual(int(teacher_action(_obs(o4=-0.02))[3]), 0)

    def test_distance_rule(self) -> None:
        # distance = obs[2] * 12; >2.4 forward, <1.7 backward, otherwise stop.
        self.assertEqual(int(teacher_action(_obs(o2=0.3))[0]), 1)
        self.assertEqual(int(teacher_action(_obs(o2=0.1))[0]), 2)
        # Avoid exact float32 boundary values: 0.2f * 12 slightly exceeds 2.4.
        self.assertEqual(int(teacher_action(_obs(o2=0.19))[0]), 0)

    def test_attack_gate_and_always_zero_heads(self) -> None:
        ready = _obs(o2=0.15, o3=0.02, o4=0.05, o7=0.99, o8=1.0)
        action = teacher_action(ready)
        self.assertEqual(int(action[4]), 1)
        self.assertEqual(int(action[1]), 0)  # strafe always 0
        self.assertEqual(int(action[5]), 0)  # shield always 0

        blockers = {
            "cooldown": {"o7": 0.9},
            "invisible": {"o8": 0.0},
            "yaw": {"o3": 0.09},
            "pitch": {"o4": 0.2},
            "distance": {"o2": 0.3},  # 3.6 > 3.2
        }
        for name, override in blockers.items():
            with self.subTest(blocker=name):
                values = {"o2": 0.15, "o3": 0.02, "o4": 0.05, "o7": 0.99, "o8": 1.0}
                values.update(override)
                self.assertEqual(int(teacher_action(_obs(**values))[4]), 0)


class CollectionTest(unittest.TestCase):
    def test_complete_collection_stores_pre_action_observations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bridge = FakeBridge(terminal_at=4, terminal_reason="kill", kill_confirmed=True)
            env = bridge.make_env(seed=42)
            result = collect_demonstrations(
                CollectConfig(run_dir=root / "demos", episodes=2, max_steps=10, seed=2000),
                env=env,
            )
            self.assertEqual(result["status"], "complete")
            self.assertTrue(result["complete"])
            self.assertEqual(result["episodesCompleted"], 2)
            self.assertEqual(result["totalSteps"], 8)
            self.assertEqual(result["kills"], 2)
            self.assertEqual(result["killsObserved"], 2)
            self.assertTrue(result["claimsKills"])
            self.assertTrue((root / "demos" / "demonstrations.npz").is_file())
            self.assertTrue((root / "demos" / "meta.json").is_file())
            self.assertEqual(
                len(list((root / "demos" / "partial").glob("episode_*.npz"))), 2
            )

            with np.load(root / "demos" / "demonstrations.npz", allow_pickle=False) as data:
                self.assertEqual(data["observations"].shape, (8, OBSERVATION_SIZE))
                self.assertEqual(data["actions"].shape, (8, len(ACTION_NVEC)))
                self.assertEqual(data["episodeIds"].shape, (8,))
                self.assertEqual(data["rewards"].dtype, np.float32)
                self.assertEqual(data["terminated"].dtype, np.bool_)
                self.assertEqual(data["truncated"].dtype, np.bool_)
                meta = json.loads(str(data["meta"]))
                # Stored observation is the PRE-action observation and action is
                # the teacher's action for that same observation.
                self.assertTrue(np.allclose(data["observations"][0], zero_obs(0)))
                self.assertTrue(np.array_equal(data["actions"][0], teacher_action(zero_obs(0))))
                self.assertTrue(np.allclose(data["observations"][1], zero_obs(1)))
                self.assertTrue(np.array_equal(data["actions"][1], teacher_action(zero_obs(1))))
            self.assertEqual(meta["source"], "scripted-expert-live-demonstrations")
            self.assertEqual(meta["task"], "duel")
            self.assertFalse(meta["training"])
            self.assertEqual([entry["seed"] for entry in meta["episodes"]], [2000, 2001])
            self.assertTrue(all(entry["complete"] for entry in meta["episodes"]))
            reset_seeds = [
                entry["body"]["seed"]
                for entry in bridge.requests
                if entry["path"] == "/reset"
            ]
            self.assertEqual(reset_seeds, [2000, 2001])
            # The demo env released the bridge owner exactly once.
            self.assertEqual(bridge.stop_calls, 1)

    def test_local_step_limit_marks_incomplete_and_never_claims_kills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeRLEnv(episode_len=10, outcomes=["kill"])
            result = collect_demonstrations(
                CollectConfig(run_dir=root / "demos", episodes=2, max_steps=2, seed=2000),
                env=env,
            )
            self.assertEqual(result["status"], "incomplete")
            self.assertFalse(result["complete"])
            self.assertEqual(result["episodesCompleted"], 0)
            self.assertEqual(result["kills"], 0)
            self.assertEqual(result["killsObserved"], 0)
            self.assertFalse(result["claimsKills"])
            self.assertEqual(result["totalSteps"], 4)
            with np.load(root / "demos" / "demonstrations.npz", allow_pickle=False) as data:
                meta = json.loads(str(data["meta"]))
            self.assertFalse(meta["training"])
            self.assertFalse(meta["complete"])
            self.assertEqual(meta["kills"], 0)
            self.assertFalse(meta["claimsKills"])
            self.assertTrue(all(not entry["complete"] for entry in meta["episodes"]))
            self.assertTrue(all(entry["reason"] == "local-step-limit" for entry in meta["episodes"]))

    def test_step_failure_marks_run_failed_without_retry(self) -> None:
        class FaultingEnv(FakeRLEnv):
            def step(self, action):
                self.step_calls += 1
                raise RuntimeError("simulated bridge fault")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FaultingEnv(episode_len=5)
            result = collect_demonstrations(
                CollectConfig(run_dir=root / "demos", episodes=3, max_steps=5, seed=2000),
                env=env,
            )
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["totalSteps"], 0)
            self.assertEqual(env.reset_seeds, [2000])  # one reset, then no retry
            self.assertTrue(result["errors"])
            self.assertEqual(result["errors"][0]["type"], "RuntimeError")
            self.assertFalse(result["claimsKills"])
            self.assertTrue((root / "demos" / "demonstrations.npz").is_file())

    def test_fresh_collection_directory_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeRLEnv(episode_len=2, outcomes=["kill"])
            collect_demonstrations(
                CollectConfig(run_dir=root / "demos", episodes=1, max_steps=2, seed=2000),
                env=env,
            )
            with self.assertRaises(RunDirectoryExistsError):
                collect_demonstrations(
                    CollectConfig(run_dir=root / "demos", episodes=1, max_steps=2, seed=2000),
                    env=FakeRLEnv(episode_len=2, outcomes=["kill"]),
                )


class SplitTest(unittest.TestCase):
    def test_episode_level_split_is_deterministic_and_disjoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bc_dataset(Path(tmp) / "demos.npz", episodes=48, steps_per_episode=2)
            dataset = load_dataset(path)
            first = split_episodes(dataset, 42)
            second = split_episodes(dataset, 42)
            self.assertEqual(first["trainEpisodes"], second["trainEpisodes"])
            self.assertEqual(first["holdoutEpisodes"], second["holdoutEpisodes"])
            self.assertEqual(first["holdoutEpisodeCount"], 10)  # ceil(20% of 48)
            self.assertEqual(first["trainEpisodeCount"], 38)
            self.assertFalse(set(first["trainEpisodes"]) & set(first["holdoutEpisodes"]))
            self.assertGreater(first["holdoutTransitions"], 0)
            self.assertEqual(
                first["trainTransitions"] + first["holdoutTransitions"],
                dataset.arrays["observations"].shape[0],
            )
            # Every transition of one episode sits wholly on one side.
            ids = np.asarray(dataset.arrays["episodeIds"])
            for episode in first["holdoutEpisodes"]:
                mask = ids == episode
                self.assertTrue(np.all(np.isin(np.flatnonzero(mask), first["holdoutIndices"])))


class CombatTeacherRuleTest(unittest.TestCase):
    def test_combat_teacher_accepts_80_dim(self) -> None:
        obs = np.zeros(80, dtype=np.float32)
        action = teacher_action(obs, "combat", opponent="zombie")
        self.assertEqual(action.shape, (8,))

    def test_combat_teacher_rejects_wrong_size(self) -> None:
        with self.assertRaises(Exception):
            teacher_action(zero_obs(0), "combat", opponent="zombie")


class KiteTeacherRuleTest(unittest.TestCase):
    def test_kite_attacks_when_ready_in_range_and_aimed(self) -> None:
        obs = _obs(o2=2.6 / 12, o7=1.0, o8=1.0, o30=1.0, o15=1.0)
        action = teacher_action(obs, "duel", duel_style="kite")
        self.assertEqual(int(action[4]), 1)
        self.assertEqual(int(action[5]), 0)

    def test_kite_shields_when_on_cooldown(self) -> None:
        obs = _obs(o2=2.6 / 12, o7=0.3, o8=1.0, o30=1.0, o15=1.0)
        action = teacher_action(obs, "duel", duel_style="kite")
        self.assertEqual(int(action[4]), 0)
        self.assertEqual(int(action[5]), 1)

    def test_kite_retreats_once_after_taking_a_hit(self) -> None:
        obs = _obs(o2=1.5 / 12, o7=1.0, o8=1.0, o30=1.0, o15=1.0, o16=0.4)
        action = teacher_action(obs, "duel", duel_style="kite")
        self.assertEqual(int(action[4]), 0, "do not counter-attack while hurt")
        self.assertEqual(int(action[5]), 1)
        self.assertEqual(int(action[0]), 2, "back off to break the combo")

    def test_unknown_duel_style_is_rejected(self) -> None:
        with self.assertRaises(Exception):
            teacher_action(zero_obs(0), "duel", duel_style="berserk")


class NavigateTeacherRuleTest(unittest.TestCase):
    def test_nav_teacher_turns_toward_goal(self) -> None:
        obs = _obs(**{"o36": 0.5, "o37": 0.5, "o35": 0.5})
        action = teacher_action(obs, "navigate")
        self.assertEqual(action.shape, (len(ACTION_NVEC),))
        self.assertIn(int(action[2]), (1, 4), "large positive yaw error must turn left")
        self.assertEqual(int(action[0]), 0, "do not walk forward while facing away")
        self.assertEqual(int(action[4]), 0, "navigation never attacks")

    def test_nav_teacher_walks_and_jumps(self) -> None:
        obs = _obs(**{"o36": 0.0, "o37": 1.0, "o35": 20 / 24, "o38": 1.0, "o45": 1.0})
        action = teacher_action(obs, "navigate")
        self.assertEqual(int(action[0]), 1, "facing the goal means forward")
        self.assertEqual(int(action[6]), 1, "gap ahead + jumpReady triggers a jump")
        self.assertEqual(int(action[7]), 1, "long straight run sprints")

    def test_nav_teacher_rejects_bad_shape(self) -> None:
        with self.assertRaises(Exception):
            teacher_action(np.zeros(OBSERVATION_SIZE - 1, dtype=np.float32), "navigate")


class BCTrainingTest(unittest.TestCase):
    def test_basic_bc_metrics_and_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = build_bc_dataset(root / "demos.npz", episodes=6, steps_per_episode=12)
            metrics = train_bc(
                BCConfig(
                    dataset=dataset_path,
                    run_dir=root / "bc",
                    epochs=2,
                    batch_size=8,
                    learning_rate=0.001,
                    seed=42,
                )
            )
            self.assertEqual(metrics["status"], "completed")
            self.assertGreater(metrics["bcUpdates"], 0)
            self.assertEqual(metrics["bc_updates"], metrics["bcUpdates"])
            self.assertTrue(metrics["imitationUpdated"])
            self.assertTrue(metrics["imitation_updated"])
            self.assertFalse(metrics["trainingUpdated"])
            self.assertFalse(metrics["training_updated"])
            self.assertFalse(metrics["ppoTrainingUpdated"])
            self.assertEqual(metrics["ppo"]["nUpdates"], 0)
            self.assertEqual(metrics["ppo"]["numTimesteps"], 0)
            self.assertEqual(metrics["offlineEnv"]["resetCalls"], 0)
            self.assertEqual(metrics["offlineEnv"]["stepCalls"], 0)
            self.assertEqual(metrics["source"], "scripted-expert-live-demonstrations")
            self.assertEqual(metrics["teacherSource"], "scripted-diagnostic-v1")
            self.assertEqual(metrics["split"]["holdoutEpisodeCount"], 2)
            self.assertEqual(metrics["split"]["trainEpisodeCount"], 4)
            self.assertEqual(len(metrics["evaluation"]["perHead"]), len(ACTION_NVEC))
            self.assertIn("jointAccuracy", metrics["evaluation"])
            self.assertIn("precision", metrics["evaluation"]["attack"])
            self.assertIn("recall", metrics["evaluation"]["attack"])
            self.assertIsNotNone(metrics["loss"]["bestHoldout"])
            self.assertEqual(metrics["selectedEpoch"], metrics["loss"]["selectedEpoch"])

            for name in ("bc_policy.zip", "latest.zip", "metrics.json", "config.json", "bc_training.jsonl"):
                self.assertTrue((root / "bc" / name).is_file(), name)
            reloaded = PPO.load(str(root / "bc" / "bc_policy.zip"), device="cpu")
            self.assertEqual(reloaded.num_timesteps, 0)
            self.assertEqual(int(reloaded._n_updates), 0)

    def test_eval_schedule_and_best_holdout_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = build_bc_dataset(root / "demos.npz", episodes=6, steps_per_episode=12)
            metrics = train_bc(
                BCConfig(
                    dataset=dataset_path,
                    run_dir=root / "bc",
                    epochs=26,
                    batch_size=8,
                    seed=7,
                )
            )
            history = metrics["loss"]["evaluationHistory"]
            self.assertEqual([entry["epoch"] for entry in history], [1, 25, 26])
            losses = [entry["holdoutLoss"] for entry in history]
            self.assertAlmostEqual(metrics["loss"]["bestHoldout"], min(losses))
            self.assertIn(metrics["selectedEpoch"], (1, 25, 26))
            selected = next(
                entry for entry in history if entry["epoch"] == metrics["selectedEpoch"]
            )
            self.assertAlmostEqual(selected["holdoutLoss"], metrics["loss"]["bestHoldout"])
            self.assertAlmostEqual(metrics["evaluation"]["loss"], metrics["loss"]["bestHoldout"])
            self.assertEqual(metrics["bcUpdates"], 26 * 6)  # 48 train transitions / batch 8

    def test_bc_fresh_directory_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = build_bc_dataset(root / "demos.npz", episodes=4, steps_per_episode=4)
            config = BCConfig(dataset=dataset_path, run_dir=root / "bc", epochs=1, batch_size=8)
            train_bc(config)
            with self.assertRaises(RunDirectoryExistsError):
                train_bc(config)

    def test_offline_env_asserts_on_reset_and_step(self) -> None:
        env = OfflineEnv()
        self.assertEqual(env.observation_space.shape, (OBSERVATION_SIZE,))
        self.assertEqual(env.action_space.nvec.tolist(), list(ACTION_NVEC))
        with self.assertRaises(AssertionError):
            env.reset()
        with self.assertRaises(AssertionError):
            env.step(np.zeros(6, dtype=np.int64))
        self.assertEqual(env.reset_calls, 1)
        self.assertEqual(env.step_calls, 1)


class DatasetValidationTest(unittest.TestCase):
    def test_rejects_wrong_source_and_training_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrong_source = build_bc_dataset(
                root / "wrong-source.npz", episodes=2, steps_per_episode=2, source="random"
            )
            with self.assertRaises(DatasetError):
                load_dataset(wrong_source)
            training_true = build_bc_dataset(
                root / "training-true.npz",
                episodes=2,
                steps_per_episode=2,
                meta_extra={"training": True},
            )
            with self.assertRaises(DatasetError):
                load_dataset(training_true)

    def test_rejects_bad_shapes_and_ranges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good = load_dataset(build_bc_dataset(root / "good.npz", episodes=2, steps_per_episode=2))
            meta = np.asarray(json.dumps(good.meta))
            base = {key: value.copy() for key, value in good.arrays.items()}
            base["meta"] = meta

            bad_actions = {key: value.copy() for key, value in base.items()}
            bad_actions["actions"][0, 0] = 99
            np.savez(root / "bad-actions.npz", **bad_actions)
            with self.assertRaises(DatasetError):
                load_dataset(root / "bad-actions.npz")

            bad_obs = {key: value.copy() for key, value in base.items()}
            bad_obs["observations"] = bad_obs["observations"][:, :31]
            np.savez(root / "bad-obs.npz", **bad_obs)
            with self.assertRaises(DatasetError):
                load_dataset(root / "bad-obs.npz")

            bad_range = {key: value.copy() for key, value in base.items()}
            bad_range["observations"][0, 0] = 2.0
            np.savez(root / "bad-range.npz", **bad_range)
            with self.assertRaises(DatasetError):
                load_dataset(root / "bad-range.npz")

    def test_rejects_single_episode_for_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = build_bc_dataset(Path(tmp) / "demos.npz", episodes=1, steps_per_episode=4)
            with self.assertRaises(DatasetError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
