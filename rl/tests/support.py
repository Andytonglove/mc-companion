"""Shared test fixtures: in-process fake bridge and fake Gym environments.

The fake bridge speaks ``mc-rl-v2`` over ``httpx.MockTransport``; no socket,
server or network is used.  Tests import this module directly (unittest
discovery puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import gymnasium as gym  # noqa: E402
import httpx  # noqa: E402
from gymnasium import spaces  # noqa: E402

from mc_rl.env import (  # noqa: E402
    ACTION_NVEC,
    FEATURE_NAMES,
    OBSERVATION_SIZE,
    PROTOCOL_VERSION,
    MinecraftEnv,
)

TEST_TOKEN = "test-token-0123456789"


def valid_health() -> dict[str, Any]:
    return {
        "protocolVersion": PROTOCOL_VERSION,
        "ready": True,
        "fullReady": True,
        "observationSize": OBSERVATION_SIZE,
        "actionNvec": list(ACTION_NVEC),
        "actionTicks": 4,
        "actionTickMode": "hold-minimum-variable-step",
        "featureNames": list(FEATURE_NAMES),
        "tasks": [
            {"id": "duel", "stages": ["stationary", "pursuit"]},
            {"id": "navigate", "stages": []},
        ],
        "ownerActive": False,
        "server": {"host": "127.0.0.1", "gamePort": 25567, "rconPort": 25576},
        "isolated": True,
        "reason": None,
    }


def zero_obs(step: int = 0) -> np.ndarray:
    obs = np.zeros(OBSERVATION_SIZE, dtype=np.float32)
    obs[0] = 1.0
    obs[1] = 1.0
    obs[2] = min(0.9, 0.1 + 0.01 * step)
    obs[5] = 1.0
    obs[6] = 0.0
    obs[12] = 1.0
    obs[18] = 1.0
    obs[30] = 1.0
    return obs


class FakeBridge:
    """Small stateful bridge handler used with httpx.MockTransport.

    Behaviour knobs used by the tests:
    ``health`` (dict), ``terminal_at`` (int), ``step_queue`` (list of markers),
    ``reset_payload`` / ``step_payload_factory`` overrides, ``stop_status``.
    """

    def __init__(
        self,
        *,
        token: str = TEST_TOKEN,
        terminal_at: int = 3,
        terminal_reason: str = "kill",
        kill_confirmed: bool = True,
    ) -> None:
        self.token = token
        self.terminal_at = terminal_at
        self.terminal_reason = terminal_reason
        self.kill_confirmed = kill_confirmed
        self.health = valid_health()
        self.step_queue: list[str] = []
        self.reset_queue: list[str] = []
        self.stop_status: int | None = None
        self.reset_payload: dict[str, Any] | None = None
        self.reset_raw: bytes | None = None
        self.requests: list[dict[str, Any]] = []
        self.reset_calls = 0
        self.step_calls = 0
        self.stop_calls = 0
        self.episode_counter = 0
        self.episode_id: str | None = None
        self.step_id = 0
        self.last_seed: int | None = None
        self.last_stage: str | None = None
        self.last_task: str | None = None
        self.terminal_duplicate_receipts = 0

    # ------------------------------------------------------------------ handler
    def handler(self, request: httpx.Request) -> httpx.Response:
        body: Any = None
        if request.content:
            try:
                body = json.loads(request.content)
            except ValueError:
                body = "<invalid-json>"
        self.requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "headers": dict(request.headers),
                "body": body,
            }
        )
        token = request.headers.get("X-Training-Token")
        if token != self.token:
            return httpx.Response(401, json={"error": "unauthorized"})
        path = request.url.path
        if request.method == "GET" and path == "/health":
            return httpx.Response(200, json=self.health)
        if request.method != "POST":
            return httpx.Response(405, json={"error": "method not allowed"})
        client_id = request.headers.get("X-Training-Client")
        if client_id is None:
            return httpx.Response(400, json={"error": "missing X-Training-Client"})
        if path == "/stop":
            return self._stop()
        if path == "/reset":
            return self._reset(body)
        if path == "/step":
            return self._step(body)
        return httpx.Response(404, json={"error": "not found"})

    def _stop(self) -> httpx.Response:
        self.stop_calls += 1
        self.episode_id = None
        self.step_id = 0
        if self.stop_status is not None:
            return httpx.Response(self.stop_status, json={"error": "stop failed"})
        return httpx.Response(200, json={"stopped": True})

    def _reset(self, body: Any) -> httpx.Response:
        self.reset_calls += 1
        if self.reset_queue:
            marker = self.reset_queue.pop(0)
            if marker == "timeout":
                raise httpx.ReadTimeout("simulated reset timeout")
            if marker == "409":
                return httpx.Response(409, json={"error": "owner conflict"})
            if marker == "500":
                return httpx.Response(500, json={"error": "boom"})
        if not isinstance(body, dict):
            return httpx.Response(400, json={"error": "bad body"})
        self.last_seed = body.get("seed")
        self.last_stage = body.get("stage")
        self.last_task = body.get("task")
        self.episode_counter += 1
        self.episode_id = f"ep-{self.episode_counter}"
        self.step_id = 0
        info = {
            "episodeId": self.episode_id,
            "stepId": 0,
            "stage": self.last_stage,
            "task": self.last_task,
            "seed": self.last_seed,
        }
        if self.reset_raw is not None:
            return httpx.Response(
                200, content=self.reset_raw, headers={"content-type": "application/json"}
            )
        payload = {"observation": zero_obs(0).tolist(), "info": info}
        if self.reset_payload is not None:
            payload = self.reset_payload
        return httpx.Response(200, json=payload)

    def _step(self, body: Any) -> httpx.Response:
        self.step_calls += 1
        if self.step_queue:
            marker = self.step_queue.pop(0)
            if marker == "timeout":
                raise httpx.ReadTimeout("simulated step timeout")
            if marker == "500":
                return httpx.Response(500, json={"error": "boom"})
            if marker == "409":
                return httpx.Response(409, json={"error": "conflict"})
            if marker == "bad_flags":
                return httpx.Response(
                    200,
                    json={
                        "observation": zero_obs(self.step_id + 1).tolist(),
                        "reward": 0.0,
                        "terminated": True,
                        "truncated": True,
                        "info": {
                            "episodeId": self.episode_id,
                            "stepId": self.step_id + 1,
                        },
                    },
                )
            if marker == "bool_reward":
                return httpx.Response(
                    200,
                    json={
                        "observation": zero_obs(self.step_id + 1).tolist(),
                        "reward": True,
                        "terminated": False,
                        "truncated": False,
                        "info": {
                            "episodeId": self.episode_id,
                            "stepId": self.step_id + 1,
                        },
                    },
                )
            if marker == "bad_step_id":
                return httpx.Response(
                    200,
                    json={
                        "observation": zero_obs(self.step_id + 1).tolist(),
                        "reward": 0.0,
                        "terminated": False,
                        "truncated": False,
                        "info": {
                            "episodeId": self.episode_id,
                            "stepId": self.step_id + 7,
                        },
                    },
                )
            if marker == "bad_obs":
                return httpx.Response(
                    200,
                    json={
                        "observation": [0.0, 0.0],
                        "reward": 0.0,
                        "terminated": False,
                        "truncated": False,
                        "info": {
                            "episodeId": self.episode_id,
                            "stepId": self.step_id + 1,
                        },
                    },
                )
            raise AssertionError(f"unknown step marker {marker}")

        if not isinstance(body, dict):
            return httpx.Response(400, json={"error": "bad body"})
        if body.get("episodeId") != self.episode_id:
            return httpx.Response(409, json={"error": "stale episode"})
        expected = self.step_id + 1
        if body.get("stepId") != expected:
            return httpx.Response(409, json={"error": "bad stepId"})
        action = body.get("action")
        if not isinstance(action, list) or len(action) != len(ACTION_NVEC):
            return httpx.Response(400, json={"error": "bad action"})
        self.step_id = expected
        terminated = self.step_id >= self.terminal_at
        truncated = False
        info: dict[str, Any] = {
            "episodeId": self.episode_id,
            "stepId": self.step_id,
            "stage": self.last_stage,
            "seed": self.last_seed,
            "controlTicks": 4,
            "rewardComponents": {"targetDamage": 0.0, "selfDamage": 0.0},
            "reason": None,
            "killConfirmed": False,
        }
        if terminated:
            info["reason"] = self.terminal_reason
            info["killConfirmed"] = bool(self.kill_confirmed)
        return httpx.Response(
            200,
            json={
                "observation": zero_obs(self.step_id).tolist(),
                "reward": 0.25,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
            },
        )

    # ------------------------------------------------------------------ helpers
    def make_env(self, **kwargs: Any) -> MinecraftEnv:
        kwargs.setdefault("token", self.token)
        kwargs.setdefault("transport", httpx.MockTransport(self.handler))
        kwargs.setdefault("seed", 42)
        return MinecraftEnv("http://127.0.0.1:8890", **kwargs)

    def paths(self) -> list[str]:
        return [entry["path"] for entry in self.requests]


class FakeRLEnv(gym.Env):
    """Deterministic Gym env with the exact RL spaces.

    Each episode lasts ``episode_len`` steps and reports the configured
    ``outcome`` (cycled per episode).  The class records reset seeds so tests
    can assert evaluation seed ordering.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        episode_len: int = 4,
        outcomes: list[str] | None = None,
        close_error: bool = False,
    ) -> None:
        super().__init__()
        self.observation_space = spaces.Box(
            -1.0, 1.0, (OBSERVATION_SIZE,), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete(
            np.asarray(ACTION_NVEC, dtype=np.int64), dtype=np.int64
        )
        self.episode_len = episode_len
        self.outcomes = outcomes or ["kill"]
        self.close_error = close_error
        self.reset_calls = 0
        self.step_calls = 0
        self.close_calls = 0
        self.reset_seeds: list[Any] = []
        self.actions: list[np.ndarray] = []
        self.episode_id: str | None = None
        self.episode_seed: Any = None
        self.stage = "stationary"
        self._step = 0
        self._episode_index = 0

    @property
    def outcome(self) -> str:
        return self.outcomes[self._episode_index % len(self.outcomes)]

    def check_health(self, *, strict_features: bool = False) -> dict[str, Any]:
        health = valid_health()
        if strict_features:
            health["featureNames"] = list(FEATURE_NAMES)
        return health

    def reset(self, *, seed: Any = None, options: dict[str, Any] | None = None):
        self.reset_calls += 1
        self.reset_seeds.append(seed)
        self.episode_seed = seed
        self._episode_index = self.reset_calls - 1
        self._step = 0
        self.stage = (options or {}).get("stage", "stationary")
        self.episode_id = f"fake-ep-{self.reset_calls}"
        obs = zero_obs(0)
        return obs, {
            "episodeId": self.episode_id,
            "stepId": 0,
            "stage": self.stage,
            "seed": seed,
        }

    def step(self, action):
        raw = np.asarray(action)
        if raw.shape != (len(ACTION_NVEC),) or not np.issubdtype(raw.dtype, np.integer):
            raise AssertionError(f"FakeRLEnv received invalid action {action!r}")
        if np.any(raw < 0) or np.any(raw >= np.asarray(ACTION_NVEC)):
            raise AssertionError(f"FakeRLEnv received out-of-range action {action!r}")
        self.step_calls += 1
        self.actions.append(raw.astype(np.int64).copy())
        self._step += 1
        final = self._step >= self.episode_len
        outcome = self.outcome
        terminated = False
        truncated = False
        info: dict[str, Any] = {
            "episodeId": self.episode_id,
            "stepId": self._step,
            "stage": self.stage,
            "controlTicks": 4,
            "rewardComponents": {"targetDamage": 0.2, "selfDamage": 0.0},
            "reason": None,
            "killConfirmed": False,
        }
        if final:
            if outcome == "kill":
                terminated = True
                info["reason"] = "kill"
                info["killConfirmed"] = True
            elif outcome == "death":
                terminated = True
                info["reason"] = "death"
                info["death"] = True
            elif outcome == "ooa":
                terminated = True
                info["reason"] = "out-of-arena"
                info["outOfArena"] = True
                info["death"] = False
            elif outcome == "timeout":
                truncated = True
                info["reason"] = "timeout"
                info["timeout"] = True
            elif outcome == "target-lost":
                truncated = True
                info["reason"] = "target-lost-unconfirmed"
            elif outcome == "other":
                truncated = True
                info["reason"] = "other-truncation"
            else:
                raise AssertionError(f"unknown fake outcome {outcome!r}")
        obs = zero_obs(self._step)
        obs[0] = max(0.0, 1.0 - 0.02 * self._step)
        obs[1] = max(0.0, 1.0 - 0.03 * self._step)
        return obs, 0.1, terminated, truncated, info

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error:
            raise RuntimeError("fake close failure")


class FakeModel:
    """Minimal stand-in for PPO used by evaluate tests."""

    def __init__(self, action: list[int] | None = None) -> None:
        self.action = np.asarray(
            action or [1, 0, 3, 0, 1, 0, 0, 0], dtype=np.int64
        )
        self.predict_calls: list[dict[str, Any]] = []

    def predict(self, observation, deterministic: bool = False, **kwargs: Any):
        self.predict_calls.append(
            {"observation": np.asarray(observation).copy(), "deterministic": deterministic}
        )
        return self.action.copy(), None


def write_token_file(directory: Path, token: str = TEST_TOKEN) -> Path:
    path = directory / "bridge-token.txt"
    path.write_text(token + "\n", encoding="utf-8")
    return path


def build_bc_dataset(
    path: Path,
    *,
    episodes: int = 6,
    steps_per_episode: int = 12,
    source: str = "scripted-expert-live-demonstrations",
    seed: int = 7,
    meta_extra: dict[str, Any] | None = None,
) -> Path:
    """Write a small deterministic demonstration NPZ for BC tests."""

    rng = np.random.default_rng(seed)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    episode_ids: list[str] = []
    rewards: list[float] = []
    terminated: list[bool] = []
    truncated: list[bool] = []
    for episode in range(episodes):
        episode_id = f"demo-ep-{episode:03d}"
        for step in range(steps_per_episode):
            obs = zero_obs(step)
            obs[2] = min(0.9, 0.1 + 0.02 * step)
            obs[3] = 0.04 if step % 3 else -0.04
            obs[7] = 0.99 if step % 4 == 0 else 0.1
            obs[8] = 1.0
            action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
            action[0] = 1 if obs[2] > 0.2 else 0
            action[2] = 3 if obs[3] > 0 else 1
            action[3] = 2 if step % 2 else 1
            action[4] = 1 if obs[7] > 0.95 else 0
            observations.append(obs)
            actions.append(action)
            episode_ids.append(episode_id)
            rewards.append(float(rng.normal(0.0, 0.1)))
            terminated.append(step == steps_per_episode - 1)
            truncated.append(False)
    meta = {
        "source": source,
        "training": False,
        "teacher": "scripted-diagnostic-v1",
        "complete": True,
        "featureNames": list(FEATURE_NAMES),
        "actionNvec": list(ACTION_NVEC),
    }
    if meta_extra:
        meta.update(meta_extra)
    arrays = {
        "observations": np.stack(observations).astype(np.float32),
        "actions": np.stack(actions).astype(np.int64),
        "episodeIds": np.asarray(episode_ids, dtype=str),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated, dtype=bool),
        "truncated": np.asarray(truncated, dtype=bool),
        "meta": np.asarray(json.dumps(meta)),
    }
    np.savez(path, **arrays)
    return path
