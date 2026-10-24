"""Atomic artifact IO and fresh-run-directory guards.

All run directories written by this package keep the same discipline:

* a run directory is created fresh and a second run may not overwrite the
  artifacts of an earlier one (``prepare_run_dir`` checks known marker files);
* every JSON/NPZ/model/config write goes to a temporary file in the *same*
  directory, is flushed and ``fsync``-ed, and is then published with
  :func:`os.replace` so a crash never leaves a half-written artifact at the
  final path;
* artifact names are plain basenames: path traversal (``../``), absolute
  paths and nested names are rejected instead of being silently joined.

The helpers in this module do not know about Minecraft or HTTP; they are
shared by ``train``, ``imitation``, ``evaluate`` and ``smoke``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = [
    "ArtifactError",
    "RunDirectoryExistsError",
    "BC_RUN_MARKERS",
    "DEMO_RUN_MARKERS",
    "EVAL_RUN_MARKERS",
    "SMOKE_RUN_MARKERS",
    "TRAIN_RUN_MARKERS",
    "append_jsonl",
    "artifact_path",
    "atomic_copy_file",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_json_in",
    "atomic_write_npz",
    "atomic_write_npz_in",
    "atomic_write_text",
    "checkpoint_filename",
    "write_config_json",
    "write_health_json",
    "write_metrics_json",
    "iso_now",
    "prepare_run_dir",
    "read_json",
    "read_npz",
    "save_model_atomic",
    "sha256_file",
    "validate_artifact_name",
]

LATEST_NAME = "latest.zip"

# A run directory is considered "already used" if any of these exist.  The
# train set mirrors spec 11.2 ("已有 config/latest/monitor/episodes 拒绝") and
# additionally protects the other artifacts this package writes.
TRAIN_RUN_MARKERS: tuple[str, ...] = (
    "config.json",
    "health.json",
    "metrics.json",
    "training.jsonl",
    "monitor.csv",
    "episodes.jsonl",
    "latest.zip",
    "final.zip",
    "sb3",
)
DEMO_RUN_MARKERS: tuple[str, ...] = (
    "config.json",
    "health.json",
    "meta.json",
    "demonstrations.npz",
    "collection.jsonl",
    "partial",
)
BC_RUN_MARKERS: tuple[str, ...] = (
    "config.json",
    "metrics.json",
    "bc_training.jsonl",
    "bc_policy.zip",
    "latest.zip",
)
EVAL_RUN_MARKERS: tuple[str, ...] = (
    "config.json",
    "health.json",
    "evaluation.json",
)
SMOKE_RUN_MARKERS: tuple[str, ...] = (
    "config.json",
    "health.json",
    "smoke.json",
)


class ArtifactError(RuntimeError):
    """Base error for artifact/run-directory contract violations."""


class RunDirectoryExistsError(ArtifactError):
    """A fresh run directory was requested but an earlier run already used it."""


def iso_now() -> str:
    """UTC ISO-8601 timestamp used in run metadata."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_artifact_name(name: str) -> str:
    """Return *name* if it is a safe single path component, else raise.

    Only plain basenames are accepted: no ``/``, no ``\\``, no ``..``, no
    NUL, and no absolute/``~`` paths.  This is the guard used before joining a
    caller-supplied name onto a run directory.
    """

    if not isinstance(name, str):
        raise ArtifactError(f"artifact name must be str, got {type(name).__name__}")
    if name in ("", ".", ".."):
        raise ArtifactError(f"invalid artifact name: {name!r}")
    if "\x00" in name:
        raise ArtifactError("artifact name must not contain NUL")
    if "/" in name or "\\" in name:
        raise ArtifactError(f"artifact name must be a basename, got {name!r}")
    if os.sep and os.sep in name:
        raise ArtifactError(f"artifact name must be a basename, got {name!r}")
    if os.altsep and os.altsep in name:
        raise ArtifactError(f"artifact name must be a basename, got {name!r}")
    if Path(name).name != name:
        raise ArtifactError(f"artifact name must be a basename, got {name!r}")
    if name.startswith("~"):
        raise ArtifactError(f"artifact name must not look like a home path: {name!r}")
    return name


def _reject_parent_references(path: Path) -> None:
    parts = path.parts
    if any(part == ".." for part in parts):
        raise ArtifactError(f"path must not contain '..': {path}")
    if "\x00" in str(path):
        raise ArtifactError("path must not contain NUL")


def prepare_run_dir(
    run_dir: str | os.PathLike[str],
    *,
    markers: Iterable[str] | None = None,
    fresh: bool = True,
) -> Path:
    """Create a run directory and refuse to reuse one that already has artifacts.

    ``markers`` defaults to :data:`TRAIN_RUN_MARKERS`.  When ``fresh`` is true
    and any marker exists, :class:`RunDirectoryExistsError` is raised *before*
    anything is written, so an earlier experiment cannot be overwritten by
    accident.
    """

    path = Path(run_dir).expanduser()
    _reject_parent_references(path)
    if path.exists() and not path.is_dir():
        raise ArtifactError(f"run path exists but is not a directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    if fresh:
        selected = tuple(TRAIN_RUN_MARKERS if markers is None else markers)
        existing = [name for name in selected if (path / name).exists()]
        if existing:
            raise RunDirectoryExistsError(
                f"refusing to reuse run directory {path}: already contains {', '.join(existing)}"
            )
    return path


def artifact_path(run_dir: str | os.PathLike[str], name: str) -> Path:
    """Join a validated basename onto *run_dir*."""

    validate_artifact_name(name)
    base = Path(run_dir).expanduser()
    _reject_parent_references(base)
    target = base / name
    # If run_dir resolves through a symlink the parent check still compares the
    # canonical directory, not an unrelated path.
    try:
        if target.parent.resolve() != base.resolve():
            raise ArtifactError(f"artifact path escapes run directory: {target}")
    except OSError as exc:  # pragma: no cover - defensive
        raise ArtifactError(f"cannot resolve artifact path {target}: {exc}") from exc
    return target


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _temp_path(directory: Path, *, suffix: str) -> Path:
    fd, tmp = tempfile.mkstemp(dir=str(directory), prefix=".tmp-", suffix=suffix)
    os.close(fd)
    return Path(tmp)


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    """Write *data* to *path* via same-directory temp file + fsync + os.replace."""

    target = Path(path).expanduser()
    _reject_parent_references(target)
    if not target.name:
        raise ArtifactError(f"invalid target path: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(target.parent, suffix=target.suffix or ".tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def atomic_write_text(path: str | os.PathLike[str], text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    """Serialize *obj* with strict JSON (no NaN/Infinity) and write atomically."""

    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def atomic_write_json_in(run_dir: str | os.PathLike[str], name: str, obj: Any) -> Path:
    return atomic_write_json(artifact_path(run_dir, name), obj)


def write_config_json(run_dir: str | os.PathLike[str], obj: Any) -> Path:
    """Write the run's ``config.json`` atomically."""

    return atomic_write_json_in(run_dir, "config.json", obj)


def write_health_json(run_dir: str | os.PathLike[str], obj: Any) -> Path:
    """Write the run's ``health.json`` atomically."""

    return atomic_write_json_in(run_dir, "health.json", obj)


def write_metrics_json(run_dir: str | os.PathLike[str], obj: Any) -> Path:
    """Write the run's ``metrics.json`` atomically."""

    return atomic_write_json_in(run_dir, "metrics.json", obj)


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(Path(path).expanduser(), "r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path: str | os.PathLike[str], record: Any) -> Path:
    """Append one compact JSON record and fsync it.

    JSONL is used for event streams (training/training.jsonl, episodes.jsonl,
    collection.jsonl); appending one line at a time keeps a crashed run's log
    readable up to the last completed event.  ``NaN``/``Infinity`` are
    rejected so downstream aggregates cannot silently poison JSON readers.
    """

    target = Path(path).expanduser()
    _reject_parent_references(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
    return target


def _validate_npz_arrays(arrays: Mapping[str, Any], *, allow_pickle: bool) -> dict[str, np.ndarray]:
    if not isinstance(arrays, Mapping) or not arrays:
        raise ArtifactError("NPZ payload must be a non-empty mapping of name -> ndarray")
    clean: dict[str, np.ndarray] = {}
    for raw_name, value in arrays.items():
        name = validate_artifact_name(str(raw_name))
        if not isinstance(value, np.ndarray):
            raise ArtifactError(f"NPZ array {name!r} must be a numpy ndarray")
        if not allow_pickle and value.dtype.hasobject:
            raise ArtifactError(f"NPZ array {name!r} has object dtype; allow_pickle=False forbids it")
        clean[name] = value
    return clean


def atomic_write_npz(
    path: str | os.PathLike[str],
    arrays: Mapping[str, np.ndarray],
    *,
    allow_pickle: bool = False,
) -> Path:
    """Write an ``.npz`` archive atomically with ``allow_pickle=False`` by default."""

    target = Path(path).expanduser()
    _reject_parent_references(target)
    if target.suffix != ".npz":
        raise ArtifactError(f"NPZ target must end with .npz: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    clean = _validate_npz_arrays(arrays, allow_pickle=allow_pickle)
    tmp = _temp_path(target.parent, suffix=".npz")
    try:
        with open(tmp, "wb") as handle:
            np.savez(handle, allow_pickle=allow_pickle, **clean)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def atomic_write_npz_in(
    run_dir: str | os.PathLike[str],
    name: str,
    arrays: Mapping[str, np.ndarray],
    *,
    allow_pickle: bool = False,
) -> Path:
    return atomic_write_npz(artifact_path(run_dir, name), arrays, allow_pickle=allow_pickle)


def read_npz(path: str | os.PathLike[str], *, allow_pickle: bool = False) -> dict[str, np.ndarray]:
    """Load every array from an ``.npz`` file with pickle disabled."""

    target = Path(path).expanduser()
    with np.load(target, allow_pickle=allow_pickle) as data:
        return {key: data[key] for key in data.files}


def atomic_copy_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> Path:
    """Copy *src* to *dst* atomically (temp in dst's directory + fsync + replace)."""

    source = Path(src).expanduser()
    if not source.is_file():
        raise ArtifactError(f"source file does not exist: {source}")
    target = Path(dst).expanduser()
    _reject_parent_references(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path(target.parent, suffix=target.suffix or ".tmp")
    try:
        with open(source, "rb") as reader, open(tmp, "wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def checkpoint_filename(step: int) -> str:
    """Return ``checkpoint_XXXXXXXXX.zip`` for a non-negative transition count."""

    if isinstance(step, bool) or not isinstance(step, int):
        raise ArtifactError(f"checkpoint step must be int, got {type(step).__name__}")
    if step < 0 or step >= 10**9:
        raise ArtifactError(f"checkpoint step out of range: {step}")
    return f"checkpoint_{step:09d}.zip"


def save_model_atomic(
    model: Any,
    path: str | os.PathLike[str],
    *,
    latest_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Save a Stable-Baselines3 model atomically.

    SB3 writes a ZIP archive itself, so the model is first written to a
    uniquely-named ``.zip`` file in the same directory, fsynced, and then
    published with :func:`os.replace`.  When ``latest_path`` is supplied the
    already-published checkpoint is copied there atomically too (one model
    serialization, two durable names).
    """

    target = Path(path).expanduser()
    _reject_parent_references(target)
    if target.suffix != ".zip":
        raise ArtifactError(f"model target must end with .zip: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp-model-{uuid.uuid4().hex}.zip"
    try:
        model.save(str(tmp))
        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise ArtifactError(f"model.save did not produce a non-empty archive: {tmp}")
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, target)
        _fsync_dir(target.parent)
        if latest_path is not None:
            atomic_copy_file(target, latest_path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(Path(path).expanduser(), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_summary(values: Sequence[float]) -> dict[str, Any]:
    """Small helper for truthful aggregate blocks (kept JSON-safe)."""

    numbers = [float(v) for v in values]
    if not numbers:
        return {"count": 0, "sum": 0.0, "mean": None, "min": None, "max": None}
    return {
        "count": len(numbers),
        "sum": sum(numbers),
        "mean": sum(numbers) / len(numbers),
        "min": min(numbers),
        "max": max(numbers),
    }
