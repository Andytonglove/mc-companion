"""Cross-language HTTP chain against the Node in-memory fixture (spec 14.2).

This module is skipped unless ``MC_INTEGRATION_READY`` points at the JSON file
the executor fixture writes (``{"baseUrl": "http://127.0.0.1:<port>"}``):

    node dist/test/fixtures/coordinatorServer.js "$PWD/../planner/runs/http-ready.json"
    MC_INTEGRATION_READY="$PWD/runs/http-ready.json" \
      .venv/bin/python -B -m pytest tests/test_http_chain.py -q -p no:cacheprovider

The fixture uses the real TypeScript bridge/scheduler with in-memory game
actions and a mock model; this test therefore exercises the actual HTTP
contract, not Minecraft behaviour and not model quality.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

from mc_planner import daemon
from mc_planner.bridge.client import BridgeClient

READY_PATH = os.environ.get("MC_INTEGRATION_READY")


def _base_url() -> str | None:
    if not READY_PATH:
        return None
    path = Path(READY_PATH)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    base_url = payload.get("baseUrl")
    return base_url if isinstance(base_url, str) and base_url else None


BASE_URL = _base_url()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        BASE_URL is None,
        reason="MC_INTEGRATION_READY JSON with baseUrl was not provided",
    ),
]


def client() -> BridgeClient:
    assert BASE_URL is not None
    return BridgeClient(BASE_URL, timeout_s=5.0)


def test_fixture_speaks_v1_and_advertises_plans():
    with client() as bridge:
        health = bridge.health()
        assert health.schema_version == "1"
        assert health.ok
        assert "plans" in health.capabilities
        assert "command-claims" in health.capabilities
        assert health.session_id
        state = bridge.state()
        assert isinstance(state.get("intentRevision"), int)


def test_unknown_plan_returns_the_unknown_envelope():
    with client() as bridge:
        status = bridge.get_plan(f"plan-does-not-exist-{uuid.uuid4().hex[:8]}")
        assert status.status == "unknown"
        assert status.revision == 0
        assert status.steps == []


def test_coordinator_once_drives_the_real_bridge(tmp_path):
    """Run the full Python coordinator against the Node fixture once.

    The fixture seeds one pending control command.  The stub planner (this test
    is about the HTTP chain, not model quality) builds a plan covering every
    recognised clause; the plan is accepted atomically and executed by the real
    TypeScript scheduler.  Resubmitting the checkpointed payload must return the
    200 duplicate receipt, proving the identity/idempotency contract across
    languages.
    """
    out = tmp_path / "report.json"
    checkpoint = tmp_path / "coordinator.json"
    rc = daemon.main(
        [
            "--base-url",
            BASE_URL,
            "--env-file",
            str(tmp_path / "missing.env"),
            "--checkpoint",
            str(checkpoint),
            "--poll-ms",
            "25",
            "--once",
            "--once-timeout",
            "15",
            "--stub",
            "--out",
            str(out),
        ],
        env={},
    )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["connected"] is True
    assert report["commands"], "the fixture command should have been claimed"
    command = report["commands"][0]
    assert command["phase"] == "done"
    assert command["planStatus"] == "done"
    assert report["errors"] == []

    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    payload = state["commands"][str(command["commandId"])]["payload"]
    assert payload["schemaVersion"] == "1"
    assert payload["requestId"].startswith("request-")
    assert payload["planId"].startswith("plan-")
    with client() as bridge:
        status = bridge.get_plan(payload["planId"])
        assert status.status == "done"
        assert status.steps and all(step.status == "success" for step in status.steps)
        duplicate = bridge.submit_plan(payload)
        assert duplicate.status_code == 200
        assert duplicate.duplicate is True
