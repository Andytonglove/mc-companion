"""Shared fixtures for the mc-planner test suite (no real network)."""

from __future__ import annotations

import json
import pathlib

import pytest

TESTS_DIR = pathlib.Path(__file__).resolve().parent
PLANNER_DIR = TESTS_DIR.parent
REPO_ROOT = PLANNER_DIR.parent
CASES_PATH = REPO_ROOT / "schemas" / "bridge" / "v1" / "cases.json"


@pytest.fixture(scope="session")
def cases() -> dict:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def fake_bridge():
    from helpers import FakeBridge, make_command

    return FakeBridge(commands=[make_command(1)])
