"""4-agent NvN env for one-sided league self-play.

The bridge can drive A1/A2 and B1/B2 as learners.  This wrapper exposes all
four 717-d observations and 8-head actions; reward is the existing A-team
reward from the bridge.
"""
from __future__ import annotations
import numpy as np
from gymnasium import spaces
from mc_rl.nvn_target_env import ACTION_NVEC, V2_OBS_SIZE, build_nvn_obs
from mc_rl.nvn_dual_env import NvnDualEnv

AGENTS = ("A1", "A2", "B1", "B2")


class NvnLeagueEnv(NvnDualEnv):
    def __init__(self, port: int = 8930, sizes: dict | None = None, ego_centric: bool = False):
        super().__init__(port=port, sizes=sizes or {"A": 2, "B": 2}, ego_centric=ego_centric)
        self.observation_space = spaces.Box(-1.0, 1.0, (4, V2_OBS_SIZE), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.asarray(ACTION_NVEC * 4, dtype=np.int64))

    def _agent_obs(self, response, key: str) -> np.ndarray:
        # A1 is the bridge's primary learner and uses unsuffixed keys
        # (obs/entities/selfYaw); A2/B1/B2 use the suffixed form.
        suffix = "" if key == "A1" else key
        return build_nvn_obs(
            response.get(f"obs{suffix}", []),
            response.get(f"entities{suffix}"),
            self_yaw=float(response.get(f"selfYaw{suffix}", 0.0) or 0.0),
            obs_v2=True,
            ego_centric=self.ego_centric,
        )

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._league_obs = np.stack([self._agent_obs(self.last_response, k) for k in AGENTS])
        return self._league_obs, info

    def step(self, actions):
        a = [np.asarray(x, dtype=np.int64).tolist() for x in actions]
        response = self._request({
            "cmd": "step",
            "action": a[0], "actionA2": a[1], "actionB1": a[2], "actionB2": a[3],
        })
        info = self._ingest(response)
        info["teacherAction"] = response.get("teacherAction")
        info["teacherActionA2"] = response.get("teacherActionA2")
        self._league_obs = np.stack([self._agent_obs(response, k) for k in AGENTS])
        return self._league_obs, float(response.get("reward", 0.0)), self._done, False, info
