"""Two-learner 2v2 wrapper for the NvN bridge.

A1 and A2 both send actions; the bridge returns observations for both.  The
shared policy, team reward and joint PPO loss are intentionally kept outside
this class so the same env can be used for evaluation or self-play training.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from mc_rl.nvn_target_env import ACTION_NVEC, V2_OBS_SIZE, NvnTargetEnv, build_nvn_obs


class NvnDualEnv(NvnTargetEnv):
    def __init__(self, port: int = 8930, sizes: dict | None = None, ego_centric: bool = False):
        super().__init__(port=port, sizes=sizes, obs_v2=True, ego_centric=ego_centric)
        self.observation_space = spaces.Box(-1.0, 1.0, (2, V2_OBS_SIZE), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.asarray(ACTION_NVEC + ACTION_NVEC, dtype=np.int64))

    def _a2_obs(self, response) -> np.ndarray:
        return build_nvn_obs(
            response.get("obsA2", []),
            response.get("entitiesA2"),
            self_yaw=float(response.get("selfYawA2", 0.0) or 0.0),
            obs_v2=True,
            ego_centric=self.ego_centric,
        )

    def reset(self, *, seed=None, options=None):
        opts = dict(options or {})
        opts.setdefault("teamTermination", True)
        opts.setdefault("cooperationReward", True)
        obs, info = super().reset(seed=seed, options=opts)
        a2 = self._a2_obs(self.last_response)
        return np.stack([obs, a2]), info

    def step(self, actions):
        a1 = np.asarray(actions[0], dtype=np.int64).tolist()
        a2 = np.asarray(actions[1], dtype=np.int64).tolist()
        response = self._request({"cmd": "step", "action": a1, "actionA2": a2})
        info = self._ingest(response)
        info["teacherAction"] = response.get("teacherAction")
        info["teacherActionA2"] = response.get("teacherActionA2")
        a2_obs = self._a2_obs(response)
        obs = np.stack([self._obs, a2_obs])
        return obs, response.get("reward", 0.0), self._done, False, info
