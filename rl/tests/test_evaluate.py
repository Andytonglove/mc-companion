"""Evaluation classification, seed-order and labelling tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from support import FakeModel, FakeRLEnv

from mc_rl.artifacts import RunDirectoryExistsError, read_json
from mc_rl.evaluate import (
    EvalConfig,
    classify_episode,
    infer_model_label,
    run_evaluation,
)


class ClassificationTest(unittest.TestCase):
    def test_kill_requires_confirmation_or_reason(self) -> None:
        self.assertEqual(classify_episode(True, False, {"killConfirmed": True})["outcome"], "kill")
        self.assertEqual(classify_episode(False, True, {"reason": "kill"})["outcome"], "kill")

    def test_target_dead_alone_is_not_a_kill_or_timeout(self) -> None:
        result = classify_episode(
            False,
            True,
            {"reason": "target-lost-unconfirmed", "targetDead": True},
        )
        self.assertEqual(result["outcome"], "unconfirmed")
        self.assertFalse(result["killConfirmed"])
        self.assertFalse(result["timeout"])

    def test_bare_truncation_is_not_timeout(self) -> None:
        result = classify_episode(False, True, {"reason": None})
        self.assertEqual(result["outcome"], "incompleteOther")
        self.assertFalse(result["timeout"])

    def test_explicit_timeout(self) -> None:
        self.assertEqual(classify_episode(False, True, {"reason": "timeout"})["outcome"], "timeout")
        self.assertEqual(classify_episode(False, True, {"timeout": True})["outcome"], "timeout")

    def test_out_of_arena_separate_from_death(self) -> None:
        result = classify_episode(
            True, False, {"reason": "out-of-arena", "outOfArena": True, "death": False}
        )
        self.assertEqual(result["outcome"], "outOfArena")
        self.assertFalse(result["death"])
        self.assertTrue(result["terminated"])

    def test_death(self) -> None:
        self.assertEqual(
            classify_episode(True, False, {"reason": "death", "death": True})["outcome"], "death"
        )


class EvaluationRunTest(unittest.TestCase):
    def test_model_evaluation_seed_order_and_outcomes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created: list[FakeRLEnv] = []

            def factory() -> FakeRLEnv:
                env = FakeRLEnv(
                    episode_len=2,
                    outcomes=["kill", "target-lost", "timeout", "ooa", "death"],
                )
                created.append(env)
                return env

            model = FakeModel()
            evaluation = run_evaluation(
                EvalConfig(
                    run_dir=root / "eval",
                    episodes=5,
                    seed=42,
                    seed_offset=10000,
                    model_label="bc",
                    max_steps=10,
                ),
                model=model,
                env_factory=factory,
            )

            expected_seeds = [10042, 10043, 10044, 10045, 10046]
            self.assertEqual(evaluation["seeds"], expected_seeds)
            self.assertEqual(created[0].reset_seeds, expected_seeds)
            self.assertEqual(evaluation["model"]["label"], "bc")
            self.assertTrue(evaluation["model"]["deterministic"])
            self.assertFalse(evaluation["model"]["teacherUsed"])
            self.assertFalse(evaluation["teacherUsed"])

            outcomes = [row["outcome"] for row in evaluation["model"]["rows"]]
            self.assertEqual(outcomes, ["kill", "unconfirmed", "timeout", "outOfArena", "death"])
            aggregates = evaluation["model"]["aggregates"]
            self.assertEqual(aggregates["kills"], 1)
            self.assertEqual(aggregates["unconfirmed"], 1)
            self.assertEqual(aggregates["timeouts"], 1)
            self.assertEqual(aggregates["outOfArena"], 1)
            self.assertEqual(aggregates["deaths"], 1)
            self.assertEqual(aggregates["incompleteOther"], 0)
            self.assertIsNone(evaluation["baseline"])

            self.assertEqual(len(model.predict_calls), 10)  # 5 episodes x 2 steps
            self.assertTrue(all(call["deterministic"] for call in model.predict_calls))
            for row in evaluation["model"]["rows"]:
                self.assertGreaterEqual(row["damageDealt"], 0.0)
                self.assertGreater(row["attackRequests"], 0)

            self.assertTrue((root / "eval" / "evaluation.json").is_file())
            self.assertTrue((root / "eval" / "config.json").is_file())
            self.assertTrue((root / "eval" / "health.json").is_file())
            stored = read_json(root / "eval" / "evaluation.json")
            self.assertEqual(stored["status"], "completed")
            self.assertEqual(stored["seeds"], expected_seeds)
            self.assertFalse(stored["teacherUsed"])
            self.assertIn("kill requires", " ".join(stored["notes"]))

    def test_random_baseline_uses_same_seed_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created: list[FakeRLEnv] = []

            def factory() -> FakeRLEnv:
                env = FakeRLEnv(episode_len=2, outcomes=["target-lost"])
                created.append(env)
                return env

            evaluation = run_evaluation(
                EvalConfig(
                    run_dir=root / "eval",
                    episodes=3,
                    seed=42,
                    seed_offset=10000,
                    random_baseline=True,
                    model_label="ppo",
                    max_steps=10,
                ),
                model=FakeModel(),
                env_factory=factory,
            )
            expected_seeds = [10042, 10043, 10044]
            self.assertEqual(len(created), 2)
            self.assertEqual(created[0].reset_seeds, expected_seeds)
            self.assertEqual(created[1].reset_seeds, expected_seeds)
            self.assertEqual(evaluation["baseline"]["label"], "random")
            self.assertFalse(evaluation["baseline"]["deterministic"])
            self.assertEqual(
                [row["outcome"] for row in evaluation["baseline"]["rows"]],
                ["unconfirmed", "unconfirmed", "unconfirmed"],
            )
            self.assertEqual(evaluation["model"]["aggregates"]["kills"], 0)

    def test_random_only_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evaluation = run_evaluation(
                EvalConfig(
                    run_dir=root / "eval",
                    episodes=2,
                    seed=42,
                    seed_offset=0,
                    random_baseline=True,
                ),
                env_factory=lambda: FakeRLEnv(episode_len=2, outcomes=["kill"]),
            )
            self.assertIsNone(evaluation["model"])
            self.assertEqual(evaluation["baseline"]["label"], "random")
            self.assertEqual(evaluation["baseline"]["aggregates"]["kills"], 2)
            self.assertEqual(evaluation["seeds"], [42, 43])

    def test_fresh_run_directory_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = EvalConfig(
                run_dir=root / "eval",
                episodes=1,
                random_baseline=True,
            )
            run_evaluation(
                config,
                env_factory=lambda: FakeRLEnv(episode_len=2, outcomes=["kill"]),
            )
            with self.assertRaises(RunDirectoryExistsError):
                run_evaluation(
                    config,
                    env_factory=lambda: FakeRLEnv(episode_len=2, outcomes=["kill"]),
                )


class RealModelLoadTest(unittest.TestCase):
    def test_ppo_checkpoint_is_loaded_and_labelled_ppo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vec = DummyVecEnv([lambda: FakeRLEnv(episode_len=2, outcomes=["kill"])])
            model = PPO(
                "MlpPolicy",
                vec,
                n_steps=128,
                batch_size=64,
                n_epochs=5,
                gamma=0.99,
                seed=1,
                device="cpu",
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
            )
            checkpoint = root / "model.zip"
            model.save(str(checkpoint))
            vec.close()
            evaluation = run_evaluation(
                EvalConfig(
                    model=checkpoint,
                    run_dir=root / "eval",
                    episodes=2,
                    seed=42,
                    seed_offset=10000,
                ),
                env_factory=lambda: FakeRLEnv(episode_len=2, outcomes=["kill", "timeout"]),
            )
            self.assertEqual(evaluation["model"]["label"], "ppo")
            self.assertEqual(evaluation["model"]["path"], str(checkpoint))
            self.assertEqual(
                [row["outcome"] for row in evaluation["model"]["rows"]],
                ["kill", "timeout"],
            )
            self.assertEqual(evaluation["seeds"], [10042, 10043])


class LabelTest(unittest.TestCase):
    def test_bc_policy_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bc-new" / "bc_policy.zip"
            path.parent.mkdir()
            path.write_bytes(b"x")
            self.assertEqual(infer_model_label(path), "bc")

    def test_ppo_bc_finetune_stays_ppo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "ppo-bc-new"
            run_dir.mkdir()
            (run_dir / "final.zip").write_bytes(b"x")
            (run_dir / "metrics.json").write_text(
                json.dumps({"kind": "ppo", "nUpdatesThisRun": 80}), encoding="utf-8"
            )
            self.assertEqual(infer_model_label(run_dir / "final.zip"), "ppo")

    def test_sidecar_bc_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "some-run"
            run_dir.mkdir()
            (run_dir / "final.zip").write_bytes(b"x")
            (run_dir / "metrics.json").write_text(
                json.dumps({"kind": "bc", "imitationUpdated": True}), encoding="utf-8"
            )
            self.assertEqual(infer_model_label(run_dir / "final.zip"), "bc")

    def test_default_is_ppo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "plain"
            run_dir.mkdir()
            (run_dir / "final.zip").write_bytes(b"x")
            self.assertEqual(infer_model_label(run_dir / "final.zip"), "ppo")


if __name__ == "__main__":
    unittest.main()
