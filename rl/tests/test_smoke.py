"""Smoke-run diagnostics tests (never learning results)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from support import FakeRLEnv

from mc_rl.artifacts import RunDirectoryExistsError, read_json
from mc_rl.env import ACTION_NVEC
from mc_rl.smoke import SmokeConfig, run_smoke


class SmokeTest(unittest.TestCase):
    def test_scripted_smoke_marks_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeRLEnv(episode_len=4, outcomes=["kill"])
            doc = run_smoke(
                SmokeConfig(run_dir=root / "smoke", policy="scripted", steps=8, seed=42),
                env=env,
            )
            self.assertEqual(doc["status"], "completed")
            self.assertEqual(doc["policy"], "scripted")
            self.assertFalse(doc["training"])
            self.assertFalse(doc["learning"])
            self.assertFalse(doc["claimsLearning"])
            self.assertFalse(doc["scoreEligible"])
            self.assertFalse(doc["killsAreModelScore"])
            self.assertEqual(doc["stepsExecuted"], 8)
            self.assertEqual(doc["episodes"], 2)
            self.assertEqual(doc["outcomes"]["kill"], 2)
            self.assertEqual(doc["killsObserved"], 2)
            self.assertEqual(env.reset_seeds, [42, 43])
            self.assertEqual(env.close_calls, 1)
            self.assertTrue((root / "smoke" / "smoke.json").is_file())
            self.assertTrue((root / "smoke" / "smoke_episodes.jsonl").is_file())
            stored = read_json(root / "smoke" / "smoke.json")
            self.assertFalse(stored["training"])
            self.assertEqual(stored["policy"], "scripted")

    def test_random_smoke_with_partial_final_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = FakeRLEnv(episode_len=3, outcomes=["target-lost"])
            doc = run_smoke(
                SmokeConfig(run_dir=root / "smoke", policy="random", steps=7, seed=10),
                env=env,
            )
            self.assertEqual(doc["status"], "completed")
            self.assertEqual(doc["policy"], "random")
            self.assertEqual(doc["stepsExecuted"], 7)
            self.assertEqual(doc["episodes"], 3)
            self.assertEqual(doc["outcomes"]["unconfirmed"], 2)
            self.assertEqual(doc["outcomes"]["incompleteOther"], 1)
            self.assertEqual(doc["episodeRows"][-1]["reason"], "local-step-limit")
            self.assertFalse(doc["episodeRows"][-1]["complete"])
            self.assertEqual(env.reset_seeds, [10, 11, 12])
            self.assertTrue(
                all(
                    action.shape == (len(ACTION_NVEC),)
                    for action in env.actions
                )
            )

    def test_fresh_smoke_directory_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = SmokeConfig(run_dir=root / "smoke", steps=2, policy="random")
            run_smoke(config, env=FakeRLEnv(episode_len=2))
            with self.assertRaises(RunDirectoryExistsError):
                run_smoke(config, env=FakeRLEnv(episode_len=2))


if __name__ == "__main__":
    unittest.main()
