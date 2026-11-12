"""2v2 N-bot target-head env over ``tools/nbot-bridge.mjs``.

Four player bots: A1 = learner, A2 = scripted ally, B1/B2 = scripted
opponents.  Only A1 is learned; A2/B1/B2 are driven by the bridge's scripted
policy (chase nearest living enemy, aim at RCON actual position, attack in
range).

Observation is the same typed target-lock vector used by the two-bot target
env, so ``runs/two-bot-target-8k/policy.zip`` can warm-start without any
adapter:

    102 (self + 4 entity slots + team) + 4 * 58 (archetype/traits/modifiers)

The four slots for A1 are fixed: [B1, B2, A2, empty].  Slot 2 is flagged
``isAlly`` by the bridge and is excluded from ``action_masks()`` together with
empty/dead slots.

Action is the 8-head target-lock vector: (target, forward, strafe, attack,
shield, jump, sprint, use).  The reward comes from the bridge and is the team
dense signal: damage to enemies minus 0.6 * damage taken by the team, -0.01 per
step, +10 when team B is wiped, -5 when team A is wiped / A1 dies.
"""
from __future__ import annotations

import json
import socket

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mc_rl.entity_archetypes import archetype_vector
from mc_rl.multi_entity import MULTI_OBS_SIZE, build_multi_obs

ACTION_NVEC = (5, 3, 3, 2, 2, 2, 2, 3)
TYPE_SIZE = 58
OBS_SIZE = MULTI_OBS_SIZE + 4 * TYPE_SIZE  # 334
TARGET_SLOTS = 5
DEFAULT_PORT = 8920


def team_reward(info: dict) -> float:
    """Dense team reward in the 2-bot target scale (mirrors nbot-rules.mjs)."""
    reward = (
        float(info.get("damageEnemies", 0.0))
        - 0.6 * (float(info.get("damageSelf", 0.0)) + float(info.get("damageAlly", 0.0)))
        - 0.01
    )
    if info.get("won"):
        reward += 10.0
    if info.get("lost"):
        reward -= 5.0
    return float(reward)


def _typed_obs(raw, entities) -> np.ndarray:
    """334-d obs: base multi-entity block + 4 archetype vectors.

    Absent slots (``present: false``) keep an all-zero type vector, matching a
    slot that was never passed.
    """
    ents = list(entities or [])[:4]
    base = build_multi_obs(np.asarray(raw, dtype=np.float32), ents)
    types = np.zeros((4, TYPE_SIZE), dtype=np.float32)
    for i, entity in enumerate(ents):
        if not bool(entity.get("present", True)):
            continue
        types[i] = archetype_vector(entity.get("name"))
    return np.concatenate([base, types.reshape(-1)]).astype(np.float32)


class NbotTargetEnv(gym.Env):
    """Gymnasium env for the 2v2 N-bot bridge (A1 learner, three scripted bots)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        timeout: float = 30.0,
        randomize: bool = False,
        randomize_distance=(2.5, 7.5),
        randomize_health=(10, 20),
        recompute_reward: bool = False,
    ):
        self.randomize = bool(randomize)
        self.randomize_distance = tuple(randomize_distance)
        self.randomize_health = tuple(randomize_health)
        self.recompute_reward = bool(recompute_reward)
        self._rng = np.random.default_rng(12345)
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._file = self._sock.makefile("rwb", buffering=0)
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self._obs = np.zeros(OBS_SIZE, dtype=np.float32)
        self._mask = np.array([1, 0, 0, 0, 0], dtype=np.int8)
        self._last_teacher_action = np.zeros(8, dtype=np.int64)
        self._done = False

    # -- protocol ---------------------------------------------------------
    def _request(self, request):
        self._file.write((json.dumps(request) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("nbot bridge closed")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def _build_obs(self, response) -> np.ndarray:
        return _typed_obs(response["obs"], response.get("entities"))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        request = {"cmd": "reset"}
        reset_options = {}
        if self.randomize:
            reset_options["distance"] = float(self._rng.uniform(*self.randomize_distance))
            lo, hi = int(self.randomize_health[0]), int(self.randomize_health[1])
            reset_options["healths"] = {
                "A1": int(self._rng.integers(lo, hi + 1)),
                "A2": int(self._rng.integers(lo, hi + 1)),
                "B1": int(self._rng.integers(lo, hi + 1)),
                "B2": int(self._rng.integers(lo, hi + 1)),
            }
        if options:
            reset_options.update(options)
        if reset_options:
            request["options"] = reset_options
        response = self._request(request)
        self._obs = self._build_obs(response)
        self._mask = np.asarray(response.get("targetMask", [1, 0, 0, 0, 0]), dtype=np.int8)
        info = response.get("info", {})
        self._last_teacher_action = np.asarray(response.get("teacherAction", info.get("teacherAction", np.zeros(8))), dtype=np.int64)
        self._done = False
        return self._obs, info

    def step(self, action):
        if self._done:
            raise RuntimeError("step after done")
        action_a1 = [int(value) for value in np.asarray(action).reshape(-1)]
        response = self._request({"cmd": "step", "action": action_a1})
        self._obs = self._build_obs(response)
        self._mask = np.asarray(response.get("targetMask", [1, 0, 0, 0, 0]), dtype=np.int8)
        self._done = bool(response.get("done"))
        info = dict(response.get("info", {}) or {})
        self._last_teacher_action = np.asarray(response.get("teacherAction", info.get("teacherAction", np.zeros(8))), dtype=np.int64)
        reward = team_reward(info) if self.recompute_reward else float(response.get("reward", 0.0))
        return self._obs, reward, self._done, False, info

    @property
    def last_teacher_action(self) -> np.ndarray:
        return self._last_teacher_action.copy()

    def action_masks(self) -> np.ndarray:
        """Target-head mask: no-target + living enemies; ally and empty masked."""
        return self._mask.copy()

    def close(self):
        try:
            self._file.write((json.dumps({"cmd": "close"}) + "\n").encode())
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
