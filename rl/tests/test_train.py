"""Tests for PPO training accounting, artifacts and resume checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from support import FakeRLEnv

from mc_rl.artifacts import RunDirectoryExistsError, read_json
from mc_rl.train import (
    DEFAULT_HYPERPARAMS,
    ResumeCompatibilityError,
    TrainConfig,
    run_training,
)


def _config(run_dir: Path, **overrides) -> TrainConfig:
    base = dict(
        run_dir=run_dir,
        total_timesteps=256,
        walltime_seconds=30.0,
        checkpoint_freq=64,
        learning_rate=0.0003,
        ent_coef=0.01,
        stage="stationary",
        seed=42,
        tensorboard=False,
    )
    base.update(overrides)
    return TrainConfig(**base)


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class TrainingAccountingTest(unittest.TestCase):
    def test_two_rollouts_real_updates_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            env = FakeRLEnv(episode_len=8, outcomes=["kill"])
            metrics = run_training(_config(run_dir), env=env)

            self.assertEqual(metrics["status"], "completed")
            self.assertEqual(metrics["successfulTransitions"], 256)
            self.assertEqual(metrics["initialNUpdates"], 0)
            self.assertEqual(metrics["finalNUpdates"], 10)
            self.assertEqual(metrics["nUpdatesThisRun"], 10)
            self.assertTrue(metrics["trainingUpdated"])
            self.assertTrue(metrics["policyUpdated"])
            self.assertEqual(metrics["numTimestepsThisRun"], 256)
            self.assertFalse(metrics["timestepsRoundedUpByRollout"])

            # The five required run artifacts plus SB3 progress and models.
            for name in (
                "config.json",
                "health.json",
                "metrics.json",
                "training.jsonl",
                "monitor.csv",
                "episodes.jsonl",
                "sb3/progress.csv",
                "final.zip",
                "latest.zip",
            ):
                with self.subTest(artifact=name):
                    self.assertTrue((run_dir / name).is_file(), name)

            # Checkpoints every 64 successful transitions.
            expected = [f"checkpoint_{step:09d}.zip" for step in (64, 128, 192, 256)]
            on_disk = sorted(path.name for path in run_dir.glob("checkpoint_*.zip"))
            self.assertEqual(on_disk, sorted(expected))
            self.assertEqual(metrics["checkpoints"], expected)
            self.assertEqual(metrics["latestCheckpoint"], "latest.zip")

            events = _events(run_dir / "training.jsonl")
            event_names = [event["event"] for event in events]
            self.assertIn("run_start", event_names)
            self.assertIn("training_start", event_names)
            self.assertEqual(event_names.count("rollout_start"), 2)
            self.assertEqual(event_names.count("rollout_end"), 2)
            self.assertIn("policy_updated", event_names)
            self.assertEqual(event_names.count("checkpoint"), 4)
            self.assertEqual(event_names[-1], "run_end")
            checkpoint_event = next(event for event in events if event["event"] == "checkpoint")
            self.assertIn("may precede", checkpoint_event["note"])

            bridge_records = _events(run_dir / "episodes.jsonl")
            self.assertEqual(len(bridge_records), 32)
            self.assertTrue(all(record["complete"] for record in bridge_records))
            self.assertEqual(metrics["episodes"]["bridgeEpisodes"], 32)
            self.assertEqual(metrics["episodes"]["kills"], 32)
            self.assertEqual(metrics["episodes"]["incompleteFragments"], 0)
            self.assertEqual(metrics["episodes"]["monitorEpisodes"], 32)

            monitor_text = (run_dir / "monitor.csv").read_text(encoding="utf-8")
            self.assertIn("r,l,t", monitor_text)
            self.assertEqual(env.close_calls, 1)

            stored = read_json(run_dir / "metrics.json")
            self.assertEqual(stored["nUpdatesThisRun"], 10)
            self.assertTrue(stored["trainingUpdated"])

            # The saved model is loadable and has the exact architecture.
            model = PPO.load(str(run_dir / "final.zip"), device="cpu")
            self.assertEqual(model.n_steps, DEFAULT_HYPERPARAMS["n_steps"])
            self.assertEqual(model.batch_size, DEFAULT_HYPERPARAMS["batch_size"])
            self.assertEqual(model.n_epochs, DEFAULT_HYPERPARAMS["n_epochs"])

    def test_policy_updated_requires_next_rollout_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            env = FakeRLEnv(episode_len=8, outcomes=["kill"])
            metrics = run_training(
                _config(run_dir, total_timesteps=128, checkpoint_freq=256), env=env
            )
            self.assertEqual(metrics["status"], "completed")
            self.assertEqual(metrics["nUpdatesThisRun"], 5)
            self.assertTrue(metrics["trainingUpdated"])
            # The only rollout's PPO.train() runs after its rollout_end, and no
            # later rollout_start exists to confirm it in this short run.
            self.assertFalse(metrics["policyUpdated"])
            events = _events(run_dir / "training.jsonl")
            self.assertNotIn("policy_updated", [event["event"] for event in events])

    def test_fresh_run_refusal_preserves_existing_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_training(_config(run_dir, total_timesteps=0, checkpoint_freq=256), env=FakeRLEnv())
            before = (run_dir / "config.json").read_text(encoding="utf-8")
            with self.assertRaises(RunDirectoryExistsError):
                run_training(_config(run_dir, total_timesteps=0), env=FakeRLEnv())
            self.assertEqual((run_dir / "config.json").read_text(encoding="utf-8"), before)


class TensorBoardArtifactTest(unittest.TestCase):
    def test_progress_csv_and_event_file_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_training(
                _config(root / "run", total_timesteps=0, tensorboard=True),
                env=FakeRLEnv(),
            )
            sb3 = root / "run" / "sb3"
            self.assertTrue((sb3 / "progress.csv").is_file())
            events = list(sb3.glob("events.out.tfevents.*"))
            self.assertTrue(events, "TensorBoard event file was not created")


class WalltimeTest(unittest.TestCase):
    def test_walltime_truncation_is_honest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            env = FakeRLEnv(episode_len=8, outcomes=["kill"])
            metrics = run_training(
                _config(run_dir, total_timesteps=256, walltime_seconds=0.0), env=env
            )
            self.assertEqual(metrics["status"], "walltime_truncated")
            self.assertEqual(metrics["successfulTransitions"], 1)
            self.assertEqual(metrics["nUpdatesThisRun"], 0)
            self.assertFalse(metrics["trainingUpdated"])
            self.assertFalse(metrics["policyUpdated"])
            # A not-yet-finished bridge episode is a marked fragment, not a fake episode.
            records = _events(run_dir / "episodes.jsonl")
            self.assertEqual(len(records), 1)
            self.assertFalse(records[0]["complete"])
            self.assertTrue(records[0]["fragment"])
            self.assertEqual(records[0]["reason"], "client-stopped-before-terminal")
            self.assertEqual(metrics["episodes"]["bridgeEpisodes"], 0)
            self.assertEqual(metrics["episodes"]["incompleteFragments"], 1)
            self.assertTrue((run_dir / "final.zip").is_file())
            self.assertIn("walltime_stop", [event["event"] for event in _events(run_dir / "training.jsonl")])


class ResumeTest(unittest.TestCase):
    def _make_checkpoint(
        self,
        path: Path,
        *,
        n_steps: int = 128,
        net_arch: dict[str, list[int]] | None = None,
    ) -> None:
        env = FakeRLEnv(episode_len=8, outcomes=["kill"])
        vec = DummyVecEnv([lambda: env])
        model = PPO(
            "MlpPolicy",
            vec,
            learning_rate=0.0003,
            n_steps=n_steps,
            batch_size=64,
            n_epochs=5,
            gamma=0.99,
            ent_coef=0.01,
            seed=42,
            device="cpu",
            policy_kwargs={"net_arch": net_arch or {"pi": [64, 64], "vf": [64, 64]}},
            verbose=0,
        )
        model.learn(total_timesteps=128, progress_bar=False)
        model.save(str(path))
        vec.close()

    def test_compatible_resume_preserves_counters_and_overrides_lr(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.zip"
            self._make_checkpoint(source)
            run_dir = root / "resumed"
            env = FakeRLEnv(episode_len=8, outcomes=["kill"])
            metrics = run_training(
                _config(
                    run_dir,
                    total_timesteps=128,
                    checkpoint_freq=256,
                    learning_rate=0.00005,
                    ent_coef=0.001,
                    resume=source,
                ),
                env=env,
            )
            self.assertTrue(metrics["resumed"])
            self.assertEqual(metrics["initialNUpdates"], 5)
            self.assertEqual(metrics["finalNUpdates"], 10)
            self.assertEqual(metrics["nUpdatesThisRun"], 5)
            self.assertTrue(metrics["trainingUpdated"])
            self.assertEqual(metrics["initialNumTimesteps"], 128)
            self.assertEqual(metrics["finalNumTimesteps"], 256)
            self.assertEqual(metrics["resume"]["learningRateOverride"], 0.00005)
            self.assertEqual(metrics["resume"]["entCoefOverride"], 0.001)
            # A new environment must be reset despite reset_num_timesteps=False.
            self.assertGreaterEqual(env.reset_calls, 1)
            reloaded = PPO.load(str(run_dir / "final.zip"), device="cpu")
            self.assertAlmostEqual(float(reloaded.learning_rate), 0.00005)
            self.assertAlmostEqual(float(reloaded.ent_coef), 0.001)
            self.assertEqual(int(reloaded.num_timesteps), 256)

    def test_resume_net_arch_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.zip"
            self._make_checkpoint(source, net_arch={"pi": [32, 32], "vf": [32, 32]})
            run_dir = root / "bad-arch"
            with self.assertRaises(ResumeCompatibilityError):
                run_training(
                    _config(
                        run_dir,
                        total_timesteps=0,
                        checkpoint_freq=256,
                        resume=source,
                    ),
                    env=FakeRLEnv(),
                )
            metrics = read_json(run_dir / "metrics.json")
            self.assertEqual(metrics["status"], "failed")
            self.assertIn("net_arch", metrics["error"]["message"])
            self.assertFalse((run_dir / "final.zip").exists())

    def test_resume_hyperparameter_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.zip"
            self._make_checkpoint(source, n_steps=64)
            run_dir = root / "bad-resume"
            with self.assertRaises(ResumeCompatibilityError):
                run_training(
                    _config(
                        run_dir,
                        total_timesteps=0,
                        checkpoint_freq=256,
                        resume=source,
                    ),
                    env=FakeRLEnv(),
                )
            metrics = read_json(run_dir / "metrics.json")
            self.assertEqual(metrics["status"], "failed")
            self.assertIn("n_steps", metrics["error"]["message"])
            self.assertFalse(metrics["trainingUpdated"])
            self.assertFalse((run_dir / "final.zip").exists())


class ConfigValidationTest(unittest.TestCase):
    def test_invalid_config_fails_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            for override in (
                {"total_timesteps": -1},
                {"checkpoint_freq": 0},
                {"learning_rate": 0.0},
                {"ent_coef": -0.1},
                {"stage": "flying"},
                {"device": "cuda"},
                {"num_threads": 0},
                {"walltime_seconds": -1},
            ):
                with self.subTest(override=override):
                    with self.assertRaises(Exception):
                        run_training(_config(run_dir, **override), env=FakeRLEnv())
            self.assertFalse(run_dir.exists())


if __name__ == "__main__":
    unittest.main()
