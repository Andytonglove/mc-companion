"""Two-bot target-head self-play env over tools/selfplay-bridge.mjs.

Observation is the typed target-lock 334-d vector:
102 (self + 4 entity slots + team) + 4*58 (archetype/traits/modifiers).

Action is the 8-head target-lock action.  A is the learner; B is a frozen
RecurrentPPO opponent (or scripted if no opponent_path).
"""
from __future__ import annotations
import json, socket
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO

from mc_rl.entity_archetypes import archetype_vector
from mc_rl.multi_entity import MULTI_OBS_SIZE, build_multi_obs

ACTION_NVEC = (5, 3, 3, 2, 2, 2, 2, 3)
TYPE_SIZE = 58
OBS_SIZE = MULTI_OBS_SIZE + 4 * TYPE_SIZE  # 334


def _typed_obs(raw, entities) -> np.ndarray:
    base = build_multi_obs(np.asarray(raw, dtype=np.float32), list(entities or [])[:4])
    types = np.zeros((4, TYPE_SIZE), dtype=np.float32)
    for i, e in enumerate(list(entities or [])[:4]):
        types[i] = archetype_vector(e.get("name"))
    return np.concatenate([base, types.reshape(-1)]).astype(np.float32)


class TwoBotTargetEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, host: str = "127.0.0.1", port: int = 8899, timeout: float = 30.0,
                 opponent_path: str | None = None, opponent_paths=None,
                 randomize: bool = False, randomize_distance=(2.5, 7.5),
                 randomize_health=(10, 20)):
        paths = list(opponent_paths or ([] if not opponent_path else [opponent_path]))
        self._opponents = [RecurrentPPO.load(p, device="cpu") for p in paths]
        self._opponent = self._opponents[0] if self._opponents else None
        self.randomize = bool(randomize)
        self.randomize_distance = tuple(randomize_distance)
        self.randomize_health = tuple(randomize_health)
        self._rng = np.random.default_rng(12345)
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._file = self._sock.makefile("rwb", buffering=0)
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC)
        self._obsA = np.zeros(OBS_SIZE, dtype=np.float32)
        self._obsB = np.zeros(OBS_SIZE, dtype=np.float32)
        self._b_state = None
        self._b_start = np.ones((1,), dtype=bool)
        self._done = False

    def _request(self, req):
        self._file.write((json.dumps(req) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("two-bot bridge closed")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self._opponents:
            self._opponent = self._opponents[int(self._rng.integers(0, len(self._opponents)))]
        req = {"cmd": "reset"}
        if self.randomize:
            req["options"] = {
                "distance": float(self._rng.uniform(*self.randomize_distance)),
                "aHealth": int(self._rng.integers(int(self.randomize_health[0]), int(self.randomize_health[1]) + 1)),
                "bHealth": int(self._rng.integers(int(self.randomize_health[0]), int(self.randomize_health[1]) + 1)),
            }
        if options:
            req.setdefault("options", {}).update(options)
        r = self._request(req)
        self._obsA = _typed_obs(r["obs"], r.get("entities"))
        self._obsB = _typed_obs(r["obsB"], r.get("entitiesB"))
        self._b_state = None
        self._b_start = np.ones((1,), dtype=bool)
        self._done = False
        return self._obsA, r.get("info", {})

    def step(self, action):
        if self._done:
            raise RuntimeError("step after done")
        action_a = [int(x) for x in np.asarray(action).reshape(-1)]
        req = {"cmd": "step", "action": action_a}
        if self._opponent is not None:
            action_b, self._b_state = self._opponent.predict(
                self._obsB, state=self._b_state, episode_start=self._b_start, deterministic=True
            )
            self._b_start = np.zeros((1,), dtype=bool)
            req["actionB"] = [int(x) for x in np.asarray(action_b).reshape(-1)]
        r = self._request(req)
        self._obsA = _typed_obs(r["obs"], r.get("entities"))
        self._obsB = _typed_obs(r["obsB"], r.get("entitiesB"))
        self._done = bool(r.get("done"))
        info = dict(r.get("info", {}) or {})
        return self._obsA, float(r.get("reward", 0.0)), self._done, False, info

    def close(self):
        try:
            self._file.write((json.dumps({"cmd": "close"}) + "\n").encode())
        except OSError:
            pass
        self._sock.close()
