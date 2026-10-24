"""Tests for atomic artifact IO and fresh-run-directory guards."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from support import write_token_file  # noqa: F401  (ensures src/ on sys.path)

from mc_rl import artifacts
from mc_rl.artifacts import (
    ArtifactError,
    RunDirectoryExistsError,
    append_jsonl,
    artifact_path,
    atomic_copy_file,
    atomic_write_json,
    atomic_write_npz,
    checkpoint_filename,
    prepare_run_dir,
    read_json,
    validate_artifact_name,
)


class ArtifactNameTest(unittest.TestCase):
    def test_rejects_traversal_and_non_basenames(self) -> None:
        for bad in (
            "../evil.json",
            "a/b.json",
            "..\\evil.json",
            "/tmp/evil.json",
            "..",
            ".",
            "",
            "~/evil.json",
            "nul\x00.json",
        ):
            with self.subTest(name=bad):
                with self.assertRaises(ArtifactError):
                    validate_artifact_name(bad)

    def test_accepts_plain_basenames(self) -> None:
        for good in ("config.json", "checkpoint_000000256.zip", "training.jsonl", "a b.npz"):
            self.assertEqual(validate_artifact_name(good), good)

    def test_artifact_path_stays_in_run_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            run_dir.mkdir()
            self.assertEqual(artifact_path(run_dir, "metrics.json"), run_dir / "metrics.json")
            with self.assertRaises(ArtifactError):
                artifact_path(run_dir, "../outside.json")


class FreshRunTest(unittest.TestCase):
    def test_empty_dir_is_fresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = prepare_run_dir(Path(tmp) / "run", markers=("config.json",))
            self.assertTrue(run_dir.is_dir())

    def test_marker_blocks_reuse_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = prepare_run_dir(Path(tmp) / "run", markers=("config.json",))
            atomic_write_json(run_dir / "config.json", {"x": 1})
            before = (run_dir / "config.json").read_text()
            with self.assertRaises(RunDirectoryExistsError):
                prepare_run_dir(run_dir, markers=("config.json",))
            self.assertEqual((run_dir / "config.json").read_text(), before)

    def test_default_train_markers_block_expected_artifacts(self) -> None:
        for marker in ("config.json", "latest.zip", "monitor.csv", "episodes.jsonl"):
            with self.subTest(marker=marker):
                with tempfile.TemporaryDirectory() as tmp:
                    run_dir = Path(tmp) / "run"
                    run_dir.mkdir()
                    (run_dir / marker).write_text("x")
                    with self.assertRaises(RunDirectoryExistsError):
                        prepare_run_dir(run_dir)


class AtomicWriteTest(unittest.TestCase):
    def test_json_write_has_no_temp_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            atomic_write_json(path, {"b": 2, "a": [1, 2, 3]})
            self.assertEqual(read_json(path), {"a": [1, 2, 3], "b": 2})
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name.startswith(".tmp-")]
            self.assertEqual(leftovers, [])

    def test_failed_json_write_preserves_old_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.json"
            atomic_write_json(path, {"ok": True})
            with self.assertRaises(ValueError):
                atomic_write_json(path, {"nan": float("nan")})
            self.assertEqual(read_json(path), {"ok": True})
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name.startswith(".tmp-")]
            self.assertEqual(leftovers, [])

    def test_npz_roundtrip_is_unpickled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.npz"
            arrays = {
                "observations": np.zeros((3, 32), dtype=np.float32),
                "actions": np.ones((3, 6), dtype=np.int64),
                "meta": np.asarray(json.dumps({"source": "x"})),
            }
            atomic_write_npz(path, arrays)
            with np.load(path, allow_pickle=False) as loaded:
                self.assertEqual(
                    sorted(loaded.files), ["actions", "meta", "observations"]
                )
                self.assertEqual(json.loads(str(loaded["meta"])), {"source": "x"})
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name.startswith(".tmp-")]
            self.assertEqual(leftovers, [])

    def test_npz_rejects_object_arrays_and_preserves_old_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.npz"
            atomic_write_npz(path, {"x": np.zeros(2, dtype=np.float32)})
            with self.assertRaises(ArtifactError):
                atomic_write_npz(path, {"x": np.asarray([{"a": 1}], dtype=object)})
            with np.load(path, allow_pickle=False) as loaded:
                self.assertEqual(loaded["x"].tolist(), [0.0, 0.0])

    def test_atomic_copy_and_no_temp_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.bin"
            source.write_bytes(b"hello")
            target = Path(tmp) / "target.bin"
            atomic_copy_file(source, target)
            self.assertEqual(target.read_bytes(), b"hello")
            leftovers = [p.name for p in Path(tmp).iterdir() if p.name.startswith(".tmp-")]
            self.assertEqual(leftovers, [])


class JsonlAndNamingTest(unittest.TestCase):
    def test_append_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "training.jsonl"
            append_jsonl(path, {"event": "start", "n": 1})
            append_jsonl(path, {"event": "end", "n": 2})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual([json.loads(line)["event"] for line in lines], ["start", "end"])

    def test_append_jsonl_rejects_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            with self.assertRaises(ValueError):
                append_jsonl(path, {"loss": float("nan")})
            self.assertFalse(path.exists())

    def test_checkpoint_names(self) -> None:
        self.assertEqual(checkpoint_filename(256), "checkpoint_000000256.zip")
        self.assertEqual(checkpoint_filename(0), "checkpoint_000000000.zip")
        for bad in (-1, 10**9, True, 1.5):
            with self.subTest(value=bad):
                with self.assertRaises(ArtifactError):
                    checkpoint_filename(bad)


if __name__ == "__main__":
    unittest.main()
