"""Checkpoint tests: lock, corruption, atomic write, update."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from mc_planner.arbiter.checkpoint import (
    CheckpointCorrupt,
    CheckpointError,
    CheckpointLocked,
    CheckpointStore,
    new_state,
)


def _state(store: CheckpointStore, **overrides):
    state = store.load()
    state.update(overrides)
    return state


def test_missing_file_yields_fresh_state(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json")
    state = store.load()
    assert state["version"] == 1
    assert state["sessionId"] is None
    assert state["cursor"] == 0
    assert state["commands"] == {} and state["outbox"] == []
    assert isinstance(state["budget"], dict)


def test_save_and_load_roundtrip(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json")
    state = _state(store)
    state["sessionId"] = "s-1"
    state["cursor"] = 7
    state["commands"]["3"] = {"commandId": 3, "phase": "monitoring"}
    state["outbox"] = [{"messageId": "m-1", "status": "pending"}]
    store.save(state)
    loaded = store.load()
    assert loaded["sessionId"] == "s-1"
    assert loaded["cursor"] == 7
    assert loaded["commands"]["3"]["phase"] == "monitoring"
    assert loaded["outbox"][0]["messageId"] == "m-1"


def test_save_creates_parent_directories(tmp_path):
    store = CheckpointStore(tmp_path / "nested" / "runs" / "coordinator.json")
    store.save(new_state())
    assert store.path.is_file()


def test_corrupt_json_raises_and_is_not_reset(tmp_path):
    path = tmp_path / "coordinator.json"
    path.write_text("{not json", encoding="utf-8")
    store = CheckpointStore(path)
    with pytest.raises(CheckpointCorrupt):
        store.load()
    assert path.read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda state: state.pop("commands"),
        lambda state: state.update(version=2),
        lambda state: state.update(cursor=-1),
        lambda state: state.update(commands=[]),
        lambda state: state.update(outbox={}),
        lambda state: state.update(budget=[]),
        lambda state: state.update(sessionId=7),
        lambda state: state["commands"].update({"1": "nope"}),
    ],
)
def test_structural_corruption_raises(tmp_path, mutate):
    path = tmp_path / "coordinator.json"
    state = new_state()
    state["commands"] = {}
    mutate(state)
    path.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(CheckpointCorrupt):
        CheckpointStore(path).load()


def test_nan_in_checkpoint_is_corrupt_and_never_accepted(tmp_path):
    path = tmp_path / "coordinator.json"
    path.write_text(
        '{"version":1,"sessionId":null,"cursor":0,"commands":{},"outbox":[],'
        '"budget":{"rollingSpentUsd":NaN}}',
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorrupt):
        CheckpointStore(path).load()


def test_duplicate_json_keys_are_corrupt(tmp_path):
    path = tmp_path / "coordinator.json"
    path.write_text(
        '{"version":1,"version":1,"sessionId":null,"cursor":0,"commands":{},'
        '"outbox":[],"budget":{}}',
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorrupt):
        CheckpointStore(path).load()


def test_save_refuses_non_finite_values(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json")
    state = new_state()
    state["budget"] = {"x": float("nan")}
    with pytest.raises(CheckpointError):
        store.save(state)
    assert not store.path.exists()


def test_writes_are_atomic_via_temp_file_and_replace(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path / "coordinator.json")
    calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        calls.append((Path(src), Path(dst)))
        assert Path(src).parent == Path(dst).parent
        assert Path(src).exists()
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    store.save(new_state())
    assert calls, "os.replace was not used"
    assert calls[0][1] == store.path
    leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_saved_file_is_private(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json")
    store.save(new_state())
    mode = stat.S_IMODE(store.path.stat().st_mode)
    assert mode & 0o777 == 0o600


def test_second_writer_is_refused(tmp_path):
    path = tmp_path / "coordinator.json"
    first = CheckpointStore(path).acquire()
    try:
        with pytest.raises(CheckpointLocked):
            CheckpointStore(path).acquire()
    finally:
        first.release()
    # After release a new writer may take over.
    second = CheckpointStore(path).acquire()
    second.release()


def test_lock_sidecar_name_and_release(tmp_path):
    path = tmp_path / "coordinator.json"
    store = CheckpointStore(path)
    store.acquire()
    assert store.lock_path == path.parent / (path.name + ".lock")
    assert store.lock_path.exists()
    store.release()
    with store.acquire() as locked:
        assert locked is store
    store.release()


def test_context_manager_releases_lock(tmp_path):
    path = tmp_path / "coordinator.json"
    with CheckpointStore(path):
        with pytest.raises(CheckpointLocked):
            CheckpointStore(path).acquire()
    CheckpointStore(path).acquire().release()


def test_update_loads_mutates_and_saves(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json").acquire()

    def mutate(state):
        state["cursor"] = 5
        return "done"

    assert store.update(mutate) == "done"
    assert store.load()["cursor"] == 5
    store.release()


def test_save_error_does_not_leave_corrupt_target(tmp_path):
    store = CheckpointStore(tmp_path / "coordinator.json")
    store.save(new_state())
    good = store.path.read_text(encoding="utf-8")
    bad = new_state()
    bad["budget"] = {"bad": object()}
    with pytest.raises(CheckpointError):
        store.save(bad)
    assert store.path.read_text(encoding="utf-8") == good


def test_explicit_relative_path_stays_relative_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = CheckpointStore("planner/runs/coordinator.json")
    store.save(new_state())
    assert (tmp_path / "planner" / "runs" / "coordinator.json").is_file()
    assert str(store.path) == "planner/runs/coordinator.json"
