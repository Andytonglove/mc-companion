"""Gym env for the two-bot self-play bridge (A=policied, B=scripted)."""
from __future__ import annotations

import json
import socket
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from stable_baselines3 import PPO

from .env import ACTION_NVEC_COMBAT


class SelfPlayEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, host: str = "127.0.0.1", port: int = 8899, timeout: float = 30.0, opponent_path: str | None = None):
        self._opponent = PPO.load(opponent_path, device="cpu") if opponent_path else None
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._file = self._sock.makefile("rwb", buffering=0)
        self.observation_space = spaces.Box(-np.inf, np.inf, (40,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
        self._last_obs = np.zeros(40, dtype=np.float32)
        self._obs_b = np.zeros(40, dtype=np.float32)
        self.self_yaw = 0.0
        self.self_pitch = 0.0
        self._done = False

    def _request(self, req: dict[str, Any]) -> dict[str, Any]:
        self._file.write((json.dumps(req) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("self-play bridge closed the connection")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        req = {"cmd": "reset"}
        if options and options.get("opponent") is not None:
            req["opponent"] = int(options["opponent"])
        if options and options.get("max_steps") is not None:
            req["max_steps"] = int(options["max_steps"])
        response = self._request(req)
        self._last_obs = np.asarray(response["obs"], dtype=np.float32)
        self._obs_b = np.asarray(response.get("obsB", np.zeros(40)), dtype=np.float32)
        self.self_yaw = float(response.get("selfYaw", 0.0) or 0.0)
        self.self_pitch = float(response.get("selfPitch", 0.0) or 0.0)
        self._done = False
        return self._last_obs, response.get("info", {})

    def step(self, action):
        if self._done:
            raise RuntimeError("step called after done; call reset")
        req = {"cmd": "step", "action": [int(x) for x in np.asarray(action).reshape(-1)]}
        if self._opponent is not None:
            action_b, _ = self._opponent.predict(self._obs_b, deterministic=True)
            req["actionB"] = [int(x) for x in np.asarray(action_b).reshape(-1)]
        response = self._request(req)
        self._last_obs = np.asarray(response["obs"], dtype=np.float32)
        self._obs_b = np.asarray(response.get("obsB", self._obs_b), dtype=np.float32)
        self.self_yaw = float(response.get("selfYaw", 0.0) or 0.0)
        self.self_pitch = float(response.get("selfPitch", 0.0) or 0.0)
        reward = float(response["reward"])
        self._done = bool(response["done"])
        info = response.get("info", {})
        return self._last_obs, reward, self._done, False, info

    def close(self):
        try:
            self._file.write((json.dumps({"cmd": "close"}) + "\n").encode())
        except OSError:
            pass
        self._sock.close()
