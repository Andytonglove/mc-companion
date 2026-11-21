"""717-d B1-compatible wrapper over the existing 1vK multi-mob bridge.

This is the bridge to test whether the player-trained B1 pointer can transfer
to mobs without retraining.  The bridge owns one learner bot and K tagged mobs;
we repackage its 40-d obs + entity list into the same 717-d v2 observation used
by the NvN policy.
"""
from __future__ import annotations
import numpy as np
from gymnasium import spaces
from mc_rl.multi_mob_env import MultiMobClient
from mc_rl.nvn_target_env import V2_OBS_SIZE, build_nvn_obs

ACTION_NVEC = [8, 3, 3, 2, 2, 2, 2, 3]


class NvnMobEnv:
    def __init__(self, host: str = "127.0.0.1", port: int = 8910):
        self.client = MultiMobClient(host=host, port=port)
        self.observation_space = spaces.Box(-1.0, 1.0, (V2_OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.asarray(ACTION_NVEC, dtype=np.int64))
        self._obs = np.zeros(V2_OBS_SIZE, dtype=np.float32)
        self._done = False

    def _entities(self):
        out = []
        for e in self.client.entities:
            e = dict(e)
            if not e.get("isPlayer"):
                e["kind"] = str(e.get("name") or e.get("kind") or "unknown").lower()
            out.append(e)
        return out

    def _ingest(self, response):
        self._obs = build_nvn_obs(response.get("obs", []), self._entities(),
                                  self_yaw=float(response.get("selfYaw", 0.0) or 0.0), obs_v2=True)
        self._done = bool(response.get("done"))
        return dict(response.get("info", {}) or {})

    def reset(self, *, seed=None, options=None):
        last = None
        for attempt in range(3):
            try:
                response = self.client.reset(options=options or {})
                break
            except RuntimeError as exc:
                last = exc
                msg = str(exc)
                if "spawn" not in msg and "entity id missing" not in msg:
                    raise
                import time
                time.sleep(0.5 + attempt * 0.5)
        else:
            raise last
        info = self._ingest(response)
        return self._obs, info

    def step(self, action):
        a = np.asarray(action, dtype=np.int64).reshape(-1)
        slot = int(a[0])
        target_id = -1
        if 1 <= slot <= len(self.client.entities):
            target_id = int(self.client.entities[slot - 1]["id"])
        bridge_action = [int(a[1]), int(a[2]), 3, 1, int(a[3]), int(a[4]), int(a[5]), int(a[6])]
        response = self.client.step(target_id, bridge_action)
        info = self._ingest(response)
        return self._obs, float(response.get("reward", 0.0)), self._done, False, info
