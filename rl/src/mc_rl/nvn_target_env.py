"""Dynamic-roster NvN target-head env over ``tools/nvn-bridge.mjs``.

One arena holds 1..4 bots per team (1v1 .. 4v4).  Team A's first bot is the
learner; every other bot is scripted by the bridge (a frozen checkpoint
controller is a planned follow-up, not part of this env yet).

Observation is the fixed max-7 typed token vector:

    7 (self) + 7 * 23 (entity slots) + 3 (team) + 7 * 58 (archetype) = 577

Slots are roster-stable: enemies first, then allies, then padding.  A dead bot
keeps its slot as ``present: false`` (all-zero row → masked), an ally is
present (``isAlly``) but target-masked.  ``entity_pointer.obs_to_tokens(obs,
max_entities=7)`` splits exactly this layout, and
``EntityPointerPolicy.forward_obs(obs, max_entities=7)`` consumes it.

Action is the 8-head target-lock vector:
``(target, forward, strafe, attack, shield, jump, sprint, use)`` where target
index 0 = no target and 1..7 are the entity slots above.  ``action_masks()``
returns the bridge's mask, so ``sb3_contrib`` maskable PPO can drive it
directly.

The reward comes from the bridge (dense team signal): damage to enemies minus
0.6 * team damage taken, -0.01 per step, +10 for wiping team B, -5 for wiping
team A / losing the learner.

Reset options are forwarded verbatim, e.g.::

    env.reset(options={"sizes": {"A": 2, "B": 3}, "distance": 4.0,
                       "healths": {"A1": 20, "B3": 12}, "maxSteps": 240})

``teams`` (explicit roster) is also accepted by the bridge.
"""
from __future__ import annotations

import json
import socket

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from mc_rl.entity_archetypes import VECTOR_SIZE, archetype_vector
from mc_rl.multi_entity import (
    EQUIPMENT_SIZE, SPECIAL_SIZE, SELF_SIZE, SLOT_SIZE, TEAM_SIZE, build_multi_obs,
    equipment_features, rotate_to_ego, special_features,
)

MAX_ENTITIES = 7
MAX_TEAM_SIZE = 4
TARGET_NVEC = MAX_ENTITIES + 1
"""8-head target-lock action: target, forward, strafe, attack, shield, jump, sprint, use."""
ACTION_NVEC = (TARGET_NVEC, 3, 3, 2, 2, 2, 2, 3)
TYPE_SIZE = VECTOR_SIZE
OBS_SIZE = SELF_SIZE + MAX_ENTITIES * SLOT_SIZE + TEAM_SIZE + MAX_ENTITIES * TYPE_SIZE  # 577 (v1)
V2_OBS_SIZE = OBS_SIZE + MAX_ENTITIES * (EQUIPMENT_SIZE + SPECIAL_SIZE)  # 717
DEFAULT_PORT = 8930
DEFAULT_SIZES = {"A": 2, "B": 2}
EMPTY_MASK = (1,) + (0,) * MAX_ENTITIES


def team_reward(info: dict) -> float:
    """Dense team reward in the 2-bot target scale (mirrors nvn-rules.mjs)."""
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


def build_spatial_grid(
    terrain_grid,
    entities,
    self_yaw: float = 0.0,
    *,
    grid_size: int = 11,
) -> np.ndarray:
    """Build ``(9, G, G)`` ego-centric 2.5D terrain + fixed-semantic entity overlay.

    Channels 0..4 come from JS ``terrainGrid`` (flat ``5 * G * G``):
      - ch0: floor_solid (y-1)
      - ch1: feet_solid  (y)
      - ch2: head_solid  (y+1, cover / LOS blocker)
      - ch3: ceil_solid  (y+2, cave low ceiling)
      - ch4: hazard      (lava/fire/water/magma/cactus/deep drop)
    Channels 5..8 are rasterized from ``entities`` in ego frame (with distant > R
    entities clamped to the perimeter cell so bow/ranged direction is preserved):
      - ch5: enemy_melee
      - ch6: enemy_ranged (bow == 1)
      - ch7: enemy_creeper (1.0 when fusing, 0.5 otherwise)
      - ch8: ally
    """
    g = int(grid_size)
    half = g // 2
    out = np.zeros((9, g, g), dtype=np.float32)
    if terrain_grid is not None:
        arr = np.asarray(terrain_grid, dtype=np.float32).reshape(-1)
        expected_t = 5 * g * g
        if arr.shape[0] >= expected_t:
            out[:5] = np.clip(arr[:expected_t].reshape(5, g, g), 0.0, 1.0)
        elif arr.shape[0] > 0:
            padded = np.zeros(expected_t, dtype=np.float32)
            padded[:arr.shape[0]] = arr
            out[:5] = np.clip(padded.reshape(5, g, g), 0.0, 1.0)
    else:
        # Flat-ground fallback if caller didn't supply terrainGrid: solid floor everywhere.
        out[0, :, :] = 1.0

    for entity in list(entities or [])[:MAX_ENTITIES]:
        if not bool(entity.get("present", True)):
            continue
        hp = entity.get("health")
        if hp is not None and float(hp) <= 0.0:
            continue
        dx = float(entity.get("dx", 0.0))
        dz = float(entity.get("dz", 0.0))
        ego_fwd, ego_right = rotate_to_ego(dx, dz, self_yaw)
        row = int(np.clip(round(half - ego_fwd), 0, g - 1))
        col = int(np.clip(round(half + ego_right), 0, g - 1))
        if bool(entity.get("isAlly", False)):
            out[8, row, col] = 1.0
            continue
        kind = str(entity.get("kind") or entity.get("type") or "").lower()
        if "creeper" in kind:
            fuse_val = 1.0 if bool(entity.get("creeperFuse", 0)) else 0.5
            out[7, row, col] = max(out[7, row, col], fuse_val)
        elif bool(entity.get("bow", 0)) or kind in ("skeleton", "stray", "pillager"):
            out[6, row, col] = 1.0
        else:
            out[5, row, col] = 1.0
    return out


def build_nvn_obs(
    raw,
    entities,
    self_yaw: float = 0.0,
    obs_v2: bool = False,
    ego_centric: bool = False,
    self_equip: list[float] | np.ndarray | None = None,
    self_equip_size: int | None = None,
    terrain_grid=None,
    spatial_grid: int = 0,
) -> np.ndarray:
    """577-d (v1), 717-d (v2), 721-d (v3), 729-d (v4), or 1818-d (v5 w/ 9x11x11 spatial grid)."""
    raw_arr = np.asarray(raw, dtype=np.float32)
    ents = list(entities or [])[:MAX_ENTITIES]
    allies = [entity.get("name") for entity in ents if entity.get("isAlly")]
    base = build_multi_obs(
        raw_arr,
        ents,
        max_entities=MAX_ENTITIES,
        allies=allies,
        self_yaw=self_yaw,
        ego_centric=ego_centric,
    )
    types = np.zeros((MAX_ENTITIES, TYPE_SIZE), dtype=np.float32)
    gear = np.zeros((MAX_ENTITIES, EQUIPMENT_SIZE), dtype=np.float32)
    special = np.zeros((MAX_ENTITIES, SPECIAL_SIZE), dtype=np.float32)
    for index, entity in enumerate(ents):
        if not bool(entity.get("present", True)):
            continue
        kind = entity.get("kind") or entity.get("type") or "player"
        types[index] = archetype_vector(kind)
        if obs_v2:
            gear[index] = equipment_features(entity)
            special[index] = special_features(entity)
    blocks = [base, types.reshape(-1)]
    if obs_v2:
        blocks += [gear.reshape(-1), special.reshape(-1)]
    if self_equip is not None:
        target_se = int(self_equip_size) if self_equip_size is not None else 4
        se_in = np.asarray(self_equip, dtype=np.float32).reshape(-1)
        if se_in.shape[0] < target_se:
            se = np.zeros(target_se, dtype=np.float32)
            se[:se_in.shape[0]] = se_in
            if se_in.shape[0] <= 4 and raw_arr.shape[0] >= 37:
                if target_se > 7:
                    se[4:8] = np.clip(raw_arr[29:33], 0.0, 1.0)
                if target_se > 10:
                    se[10] = float(np.clip(raw_arr[36], 0.0, 1.0))
                if target_se > 11:
                    se[11] = float(np.clip(raw_arr[24], 0.0, 1.0))
        else:
            se = se_in[:target_se]
        blocks.append(se)
    if int(spatial_grid) > 0:
        grid = build_spatial_grid(terrain_grid, ents, self_yaw=self_yaw, grid_size=int(spatial_grid))
        blocks.append(grid.reshape(-1))
    return np.concatenate(blocks).astype(np.float32)


class NvnTargetEnv(gym.Env):
    """Gymnasium env for the dynamic-roster NvN bridge (A1 learner)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
        timeout: float = 60.0,
        sizes: dict | None = None,
        learner: str | None = None,
        obs_v2: bool = False,
        ego_centric: bool = False,
    ):
        self.obs_v2 = bool(obs_v2)
        self.ego_centric = bool(ego_centric)
        self.default_sizes = dict(sizes) if sizes else dict(DEFAULT_SIZES)
        self._fixed_learner = learner
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._file = self._sock.makefile("rwb", buffering=0)
        self.observation_space = spaces.Box(
            -1.0, 1.0, (V2_OBS_SIZE if self.obs_v2 else OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(np.asarray(ACTION_NVEC, dtype=np.int64))
        self._obs = np.zeros(V2_OBS_SIZE if self.obs_v2 else OBS_SIZE, dtype=np.float32)
        self._mask = np.asarray(EMPTY_MASK, dtype=np.int8)
        self._last_teacher_action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
        self._roster: dict = {}
        self._team_hp: dict = {}
        self._team_hp_total: dict = {}
        self._done = False

    # -- protocol ---------------------------------------------------------
    def _request(self, request):
        self._file.write((json.dumps(request) + "\n").encode())
        line = self._file.readline()
        if not line:
            raise RuntimeError("nvn bridge closed")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def _ingest(self, response) -> dict:
        self.last_response = response
        self._obs = build_nvn_obs(
            response.get("obs", []),
            response.get("entities"),
            self_yaw=float(response.get("selfYaw", 0.0) or 0.0),
            obs_v2=self.obs_v2,
            ego_centric=self.ego_centric,
        )
        mask = np.asarray(response.get("targetMask", EMPTY_MASK), dtype=np.int8)
        if mask.shape != (TARGET_NVEC,):
            raise RuntimeError(f"targetMask must have {TARGET_NVEC} entries, got {mask.shape}")
        self._mask = mask
        self._done = bool(response.get("done"))
        info = dict(response.get("info", {}) or {})
        self._roster = dict(info.get("roster", {}) or {})
        self._team_hp = dict(info.get("teamHP", {}) or {})
        self._team_hp_total = dict(info.get("teamHPTotal", {}) or {})
        teacher = response.get("teacherAction", info.get("teacherAction", self._last_teacher_action))
        self._last_teacher_action = np.asarray(teacher, dtype=np.int64)
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        reset_options = {"sizes": dict(self.default_sizes)}
        if options:
            reset_options.update(options)
        response = self._request({"cmd": "reset", "options": reset_options})
        info = self._ingest(response)
        return self._obs, info

    def step(self, action):
        if self._done:
            raise RuntimeError("step after done")
        values = [int(value) for value in np.asarray(action).reshape(-1)]
        if len(values) != len(ACTION_NVEC):
            raise ValueError(f"expected {len(ACTION_NVEC)} action heads, got {len(values)}")
        response = self._request({"cmd": "step", "action": values})
        info = self._ingest(response)
        reward = float(response.get("reward", 0.0))
        return self._obs, reward, self._done, False, info

    @property
    def learner(self) -> str:
        return str(self._roster.get("learner") or self._fixed_learner or "A1")

    @property
    def roster(self) -> dict:
        return dict(self._roster)

    @property
    def team_hp(self) -> dict:
        return dict(self._team_hp)

    @property
    def team_hp_total(self) -> dict:
        return dict(self._team_hp_total)

    @property
    def last_teacher_action(self) -> np.ndarray:
        return self._last_teacher_action.copy()

    def action_masks(self) -> np.ndarray:
        """Target-head mask: no-target + living enemies; allies/padding masked."""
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
