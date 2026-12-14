"""Version-1 coordinator checkpoint with an exclusive writer lock.

Structure (all keys required in a v1 file)::

    {
      "version": 1,
      "sessionId": str | null,
      "cursor": int,
      "commands": {"<commandId>": {...}},
      "outbox": [...],
      "budget": {...}
    }

``intentRevision`` and ``connectedOnce`` are additive fields used by this
implementation (a v1 file without them is still accepted with defaults).

Safety rules from spec 8.1:

* the sidecar ``<file>.lock`` is locked with ``flock`` on Unix and a byte lock
  on Windows; a second writer is refused instead of silently sharing state;
* a corrupt or unknown-version file raises :class:`CheckpointCorrupt` - it is
  never reset, because resetting would forget claimed commands and outbox
  identities;
* writes go to a temporary file in the same directory, are serialised with
  ``allow_nan=False``, flushed, fsynced and then ``os.replace``d atomically.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from ..protocol import loads_strict

STATE_VERSION = 1
_REQUIRED_KEYS = ("version", "sessionId", "cursor", "commands", "outbox", "budget")


class CheckpointError(RuntimeError):
    """Base class for checkpoint failures."""


class CheckpointLocked(CheckpointError):
    """Another writer already owns the checkpoint lock."""


class CheckpointCorrupt(CheckpointError):
    """The checkpoint exists but cannot be trusted; never reset silently."""


def new_state() -> dict[str, Any]:
    """A fresh, empty v1 checkpoint state."""
    return {
        "version": STATE_VERSION,
        "sessionId": None,
        "intentRevision": 0,
        "cursor": 0,
        "connectedOnce": False,
        "commands": {},
        "outbox": [],
        "budget": {},
    }


def _validate_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise CheckpointCorrupt("checkpoint root must be a JSON object")
    for key in _REQUIRED_KEYS:
        if key not in state:
            raise CheckpointCorrupt(f"checkpoint lacks required key {key!r}")
    if state.get("version") != STATE_VERSION:
        raise CheckpointCorrupt(
            f"unsupported checkpoint version {state.get('version')!r}"
        )
    session_id = state.get("sessionId")
    if session_id is not None and not isinstance(session_id, str):
        raise CheckpointCorrupt("sessionId must be a string or null")
    revision = state.get("intentRevision", 0)
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
        raise CheckpointCorrupt("intentRevision must be a non-negative integer")
    cursor = state.get("cursor")
    if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
        raise CheckpointCorrupt("cursor must be a non-negative integer")
    if not isinstance(state.get("commands"), Mapping):
        raise CheckpointCorrupt("commands must be an object")
    for key, value in state["commands"].items():
        if not isinstance(key, str) or not isinstance(value, Mapping):
            raise CheckpointCorrupt("commands entries must be objects keyed by id")
    if not isinstance(state.get("outbox"), list):
        raise CheckpointCorrupt("outbox must be an array")
    for entry in state["outbox"]:
        if not isinstance(entry, Mapping):
            raise CheckpointCorrupt("outbox entries must be objects")
    if not isinstance(state.get("budget"), Mapping):
        raise CheckpointCorrupt("budget must be an object")
    if "connectedOnce" in state and not isinstance(state["connectedOnce"], bool):
        raise CheckpointCorrupt("connectedOnce must be a boolean")
    normalised = dict(state)
    normalised.setdefault("intentRevision", 0)
    normalised.setdefault("connectedOnce", False)
    return normalised


def _lock_file(handle) -> None:
    """Take an exclusive, non-blocking lock on the open lock file."""
    if os.name == "nt":  # pragma: no cover - exercised on Windows
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return
    import fcntl

    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock_file(handle) -> None:
    if os.name == "nt":  # pragma: no cover - exercised on Windows
        import msvcrt

        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        return
    import fcntl

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


@dataclass
class _LockHandle:
    path: Path
    handle: Any


class CheckpointStore:
    """Read/write one checkpoint file under an exclusive lock."""

    def __init__(self, path: str | os.PathLike[str], *, create_parents: bool = True) -> None:
        self.path = Path(path)
        self.create_parents = create_parents
        self._lock: _LockHandle | None = None
        self._thread_lock = threading.RLock()

    @property
    def lock_path(self) -> Path:
        return self.path.parent / (self.path.name + ".lock")

    # -- lifecycle ----------------------------------------------------------
    def acquire(self) -> "CheckpointStore":
        """Acquire the writer lock; raises :class:`CheckpointLocked`."""
        with self._thread_lock:
            if self._lock is not None:
                return self
            if self.create_parents:
                self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                handle = open(self.lock_path, "a+b")
            except OSError as exc:
                raise CheckpointError(f"cannot open checkpoint lock: {exc}") from exc
            try:
                if os.name == "nt":  # pragma: no cover - exercised on Windows
                    handle.seek(0, os.SEEK_END)
                    if handle.tell() == 0:
                        handle.write(b"0")
                        handle.flush()
                _lock_file(handle)
            except (BlockingIOError, PermissionError, OSError) as exc:
                handle.close()
                raise CheckpointLocked(
                    f"checkpoint is already locked by another writer: {self.lock_path}"
                ) from exc
            self._lock = _LockHandle(self.lock_path, handle)
            return self

    def release(self) -> None:
        with self._thread_lock:
            if self._lock is None:
                return
            _unlock_file(self._lock.handle)
            self._lock.handle.close()
            self._lock = None

    def __enter__(self) -> "CheckpointStore":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    # -- read/write ---------------------------------------------------------
    def load(self) -> dict[str, Any]:
        """Load the checkpoint; a missing file yields a fresh state."""
        with self._thread_lock:
            if not self.path.exists():
                return new_state()
            try:
                text = self.path.read_text(encoding="utf-8")
            except OSError as exc:
                raise CheckpointCorrupt(f"cannot read checkpoint: {exc}") from exc
            if not text.strip():
                raise CheckpointCorrupt("checkpoint file is empty")
            try:
                state = loads_strict(text)
            except ValueError as exc:
                raise CheckpointCorrupt(f"checkpoint is not valid JSON: {exc}") from exc
            return _validate_state(state)

    def save(self, state: Mapping[str, Any]) -> None:
        """Validate and atomically replace the checkpoint file."""
        with self._thread_lock:
            validated = _validate_state(state)
            try:
                serialised = json.dumps(
                    validated,
                    ensure_ascii=False,
                    allow_nan=False,
                    indent=1,
                    sort_keys=True,
                )
            except (TypeError, ValueError) as exc:
                raise CheckpointError(f"checkpoint cannot be serialised: {exc}") from exc
            self._atomic_write(serialised.encode("utf-8"))

    def _atomic_write(self, data: bytes) -> None:
        parent = self.path.parent
        if self.create_parents:
            parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=str(parent), prefix=self.path.name + ".", suffix=".tmp"
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                try:
                    if os.name != "nt":
                        os.chmod(temp_path, 0o600)
                except OSError:
                    pass
            except OSError:  # pragma: no cover - best effort on exotic FS
                pass
            os.replace(temp_path, self.path)
            temp_path = None  # type: ignore[assignment]
            self._fsync_dir(parent)
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    @staticmethod
    def _fsync_dir(parent: Path) -> None:
        if os.name == "nt":  # pragma: no cover - Windows has no dir fsync
            return
        try:
            fd = os.open(str(parent), os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def update(self, mutator: Callable[[dict[str, Any]], Any]) -> Any:
        """Load, mutate and save under one lock; returns the mutator result."""
        with self._thread_lock:
            state = self.load()
            result = mutator(state)
            self.save(state)
            return result

    def exists(self) -> bool:
        return self.path.exists()


__all__ = [
    "CheckpointStore",
    "CheckpointError",
    "CheckpointLocked",
    "CheckpointCorrupt",
    "new_state",
    "STATE_VERSION",
]
