"""Variable-N multi-learner wrapper over the unified ``tools/nvn-bridge.mjs``.

Supports 1v1 .. 4v4 with any subset of player bots (A1..A4, B1..B4) acting as
learners and optional Team-B mobs (via ``options['bMobs']``).  Observations and
actions are keyed by bot ID (e.g. ``{'A1': obs, 'A2': obs, 'A3': obs}``).
"""
from __future__ import annotations

import numpy as np

from mc_rl.nvn_target_env import NvnTargetEnv, build_nvn_obs


class NvnMultiEnv(NvnTargetEnv):
    """Dynamic multi-learner NvN environment (supports 1..8 concurrent learners)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8930,
        timeout: float = 60.0,
        sizes: dict | None = None,
        ego_centric: bool = True,
        self_equip: bool = False,
        self_equip_size: int = 0,
        spatial_grid: int = 0,
    ):
        super().__init__(
            host=host,
            port=port,
            timeout=timeout,
            sizes=sizes or {"A": 2, "B": 2},
            obs_v2=True,
            ego_centric=ego_centric,
        )
        self.self_equip_size = int(self_equip_size) if int(self_equip_size) > 0 else (4 if self_equip else 0)
        self.self_equip = self.self_equip_size > 0
        self.spatial_grid = int(spatial_grid)
        self._active_learners: list[str] = ["A1"]

    def _agent_obs(self, response: dict, key: str) -> np.ndarray:
        suffix = "" if key == "A1" else key
        se = response.get(f"selfEquip{suffix}") if self.self_equip else None
        if self.self_equip and se is None:
            se = [1.0, 0.6, 0.0, 1.0]
        tgrid = response.get(f"terrainGrid{suffix}") if self.spatial_grid > 0 else None
        return build_nvn_obs(
            response.get(f"obs{suffix}", []),
            response.get(f"entities{suffix}"),
            self_yaw=float(response.get(f"selfYaw{suffix}", 0.0) or 0.0),
            obs_v2=True,
            ego_centric=self.ego_centric,
            self_equip=se,
            self_equip_size=self.self_equip_size if self.self_equip else None,
            terrain_grid=tgrid,
            spatial_grid=self.spatial_grid,
        )

    def _collect_obs(self, response: dict) -> dict[str, np.ndarray]:
        return {key: self._agent_obs(response, key) for key in self._active_learners}

    @property
    def active_learners(self) -> list[str]:
        return list(self._active_learners)

    def reset(self, *, seed=None, options=None):
        opts = dict(options or {})
        opts.setdefault("teamTermination", True)
        _, info = super().reset(seed=seed, options=opts)
        controllers = (info.get("roster") or {}).get("controllers") or {}
        learners = [key for key, ctrl in controllers.items() if ctrl == "learner"]
        self._active_learners = learners or ["A1"]
        return self._collect_obs(self.last_response), info

    def step(self, actions: dict[str, np.ndarray | list[int]]):
        if self._done:
            raise RuntimeError("step after done")
        payload = {
            key: [int(v) for v in np.asarray(act).reshape(-1)]
            for key, act in actions.items()
        }
        primary = payload.get("A1", [0] * 8)
        response = self._request({
            "cmd": "step",
            "action": primary,
            "actions": payload,
        })
        info = self._ingest(response)
        obs_map = self._collect_obs(response)
        return obs_map, float(response.get("reward", 0.0)), self._done, False, info
