"""Train a single shared-weight dynamic latent-role policy across 2v2 / 3v3 / 4v4.

Every A-team agent (A1..A4) runs the SAME ``RecurrentEntityPointerPolicy``
checkpoint with ``num_roles=K`` dynamic role inference from local observations
(no hardcoded slot IDs or A2 adapter).  A separate variable-N attention critic
(``EntityValueNet``) estimates per-agent values cleanly across arbitrary team
sizes, warmed up before actor updates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from mc_rl.entity_pointer import (
    EQUIPMENT_SIZE,
    EntityAttentionEncoder,
    RecurrentEntityPointerPolicy,
    SELF_EQUIP_SIZE,
    SELF_SIZE,
    SLOT_SIZE,
    SPATIAL_CHANNELS,
    SPECIAL_SIZE,
    TEAM_SIZE,
    TYPE_SIZE,
    V2_OBS_SIZE,
    V3_OBS_SIZE,
    V4_OBS_SIZE,
    masks_from_slot,
    obs_to_tokens_v2,
    obs_to_tokens_v3,
    pool_spatial_sectors,
    split_spatial_tail,
)
from mc_rl.mappo import (
    OpponentPool,
    build_multi_env_chunks,
    compute_gae,
    symmetric_agent_rewards,
    team_stats_from_info,
)
from mc_rl.nvn_multi_env import NvnMultiEnv
from mc_rl.train_mappo_independent import (
    ANCHORED_HEAD_INDICES,
    parse_ports,
    reset_tactical_heads,
    unroll_chunk,
)


class EntityValueNet(nn.Module):
    """Variable-N value network: local ego obs (+ optional 2.5D spatial grid) + 5-d team stats -> V_i(s)."""

    def __init__(
        self,
        hidden: int = 128,
        heads: int = 4,
        self_equip_size: int = 0,
        spatial_grid: int = 0,
        spatial_channels: int = SPATIAL_CHANNELS,
    ):
        super().__init__()
        self.self_equip_size = int(self_equip_size)
        self.spatial_grid = int(spatial_grid)
        self.spatial_channels = int(spatial_channels) if self.spatial_grid > 0 else 0
        self.encoder = EntityAttentionEncoder(
            hidden=hidden, heads=heads, obs_v2=True, self_equip_size=self.self_equip_size,
            spatial_grid=self.spatial_grid,
            spatial_channels=self.spatial_channels if self.spatial_grid > 0 else SPATIAL_CHANNELS,
        )
        sector_dim = 13 * self.spatial_channels if self.spatial_grid > 0 else 0
        self.head = nn.Sequential(
            nn.Linear(hidden + 5 + sector_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, team_stats: torch.Tensor) -> torch.Tensor:
        base_obs, spatial = split_spatial_tail(
            obs, spatial_grid=self.spatial_grid, spatial_channels=self.spatial_channels,
        )
        self_equip = None
        if self.self_equip_size > 0:
            self_vec, slot, team, types, equip, special, self_equip = obs_to_tokens_v3(
                base_obs, max_entities=7, self_equip_size=self.self_equip_size,
            )
        else:
            self_vec, slot, team, types, equip, special = obs_to_tokens_v2(base_obs, max_entities=7)
        entity_mask = masks_from_slot(slot)
        emb, _ = self.encoder(
            self_vec, slot, team, types, entity_mask, equip, special,
            self_equip=self_equip, spatial=spatial,
        )
        if team_stats.ndim == 1:
            team_stats = team_stats.unsqueeze(0)
        parts = [emb, team_stats]
        if self.spatial_grid > 0 and spatial is not None:
            parts.append(pool_spatial_sectors(spatial, self.spatial_grid))
        return self.head(torch.cat(parts, dim=-1))


def parse_size_list(spec: str) -> list[tuple[int, int]]:
    out = []
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        a_str, b_str = tok.split("v")
        out.append((int(a_str), int(b_str)))
    return out or [(2, 2), (3, 3), (4, 4)]


def nearest_enemy_dist(obs: np.ndarray, max_entities: int = 7) -> float | None:
    """Return nearest living enemy distance in blocks from a v2 obs vector."""
    slots = np.asarray(obs[SELF_SIZE:SELF_SIZE + max_entities * SLOT_SIZE], dtype=np.float32).reshape(max_entities, SLOT_SIZE)
    enemy_mask = (slots[:, 0] > 0.5) & (slots[:, 2] < 0.5)
    if not np.any(enemy_mask):
        return None
    return float(slots[enemy_mask, 8].min()) * 16.0


def approach_and_shield_shaping(
    obs_prev: np.ndarray,
    obs_next: np.ndarray | None,
    shield_act: int,
    *,
    approach_coef: float = 0.0,
    far_shield_penalty: float = 0.0,
    far_dist: float = 4.2,
) -> float:
    """Encourage closing distance and dropping shield when all enemies are far (> far_dist).

    Leaves close-range PvP shielding (<= far_dist) completely untouched.
    """
    if approach_coef <= 0.0 and far_shield_penalty <= 0.0:
        return 0.0
    d_prev = nearest_enemy_dist(obs_prev)
    if d_prev is None or d_prev <= far_dist:
        return 0.0
    bonus = 0.0
    if far_shield_penalty > 0.0 and int(shield_act) == 1:
        bonus -= far_shield_penalty
    if approach_coef > 0.0 and obs_next is not None:
        d_next = nearest_enemy_dist(obs_next)
        if d_next is not None:
            delta = float(np.clip(d_prev - d_next, -1.5, 1.5))
            bonus += approach_coef * delta
    return float(bonus)


def no_shield_kite_shaping(
    obs_prev: np.ndarray,
    obs_next: np.ndarray | None,
    *,
    kite_coef: float = 0.0,
) -> float:
    """Encourage cooldown-timed hit-and-run kiting ONLY when unshielded (has_shield == 0).

    - On attack cooldown (cd < 0.78) while inside melee reach (< 3.4 blocks):
      reward stepping back / spacing out to dodge counter-hits.
    - When attack is ready (cd >= 0.85) and outside strike range (> 2.7 blocks):
      reward closing in to land the next hit.
    """
    if kite_coef <= 0.0 or obs_next is None or len(obs_prev) < V3_OBS_SIZE:
        return 0.0
    has_shield = float(obs_prev[V2_OBS_SIZE + 0])
    if has_shield >= 0.5:
        return 0.0
    attack_cd = float(obs_prev[V2_OBS_SIZE + 3])
    d_prev = nearest_enemy_dist(obs_prev)
    d_next = nearest_enemy_dist(obs_next)
    if d_prev is None or d_next is None:
        return 0.0
    if attack_cd < 0.78 and d_prev < 3.4:
        return float(kite_coef * np.clip(d_next - d_prev, -0.5, 1.0))
    if attack_cd >= 0.85 and d_prev > 2.7:
        return float(kite_coef * np.clip(d_prev - d_next, -0.5, 1.0))
    return 0.0


def pack_kite_shaping(
    obs_prev: np.ndarray,
    obs_next: np.ndarray | None,
    *,
    pack_kite_coef: float = 0.0,
    creeper_coef: float = 0.0,
    ranged_rush_coef: float = 0.0,
    anti_surround_penalty: float = 0.04,
) -> float:
    """Multi-mob Solo-Kite shaping operating purely on existing v3/v4 observations.

    Components (all zero-cost when disabled):
      1. Creeper fuse retreat (`creeper_coef`): strong reward for opening distance from
         any living enemy with `creeperFuse > 0.5` inside 4.8 blocks.
      2. Anti-surround penalty (`anti_surround_penalty`, active when `pack_kite_coef > 0`):
         penalizes being sandwiched (> 120 deg separation) between >= 2 enemies inside 4.5 blocks,
         driving strafe + backpedal herding onto one side.
      3. Ranged/bow rush (`ranged_rush_coef`): rewards closing distance toward any living
         bow-wielding enemy (`equip[:, 10] > 0.5`, e.g. skeleton/stray/pillager) outside
         2.8 blocks (when no creeper is fusing nearby), preventing passive circling under fire.
      4. Melee pack-centroid kiting (`pack_kite_coef`): when unshielded or outnumbered (>= 2
         living enemies), rewards increasing distance to the inverse-distance-weighted melee
         pack centroid during attack cooldown (`attack_cd < 0.80`) inside 3.5 blocks, and
         rewards re-engaging when attack is ready (`attack_cd >= 0.85`) outside 2.8 blocks.
    """
    if (
        pack_kite_coef <= 0.0
        and creeper_coef <= 0.0
        and ranged_rush_coef <= 0.0
    ) or obs_next is None or len(obs_prev) < V3_OBS_SIZE or len(obs_next) < V3_OBS_SIZE:
        return 0.0

    k = 7
    slot_start = SELF_SIZE
    slot_end = slot_start + k * SLOT_SIZE
    equip_start = slot_end + TEAM_SIZE + k * TYPE_SIZE
    equip_end = equip_start + k * EQUIPMENT_SIZE
    spec_start = equip_end
    spec_end = spec_start + k * SPECIAL_SIZE

    slots_p = np.asarray(obs_prev[slot_start:slot_end], dtype=np.float32).reshape(k, SLOT_SIZE)
    slots_n = np.asarray(obs_next[slot_start:slot_end], dtype=np.float32).reshape(k, SLOT_SIZE)
    equip_p = np.asarray(obs_prev[equip_start:equip_end], dtype=np.float32).reshape(k, EQUIPMENT_SIZE)
    spec_p = np.asarray(obs_prev[spec_start:spec_end], dtype=np.float32).reshape(k, SPECIAL_SIZE)

    enemy_p = (slots_p[:, 0] > 0.5) & (slots_p[:, 2] < 0.5)
    if not np.any(enemy_p):
        return 0.0
    enemy_n = (slots_n[:, 0] > 0.5) & (slots_n[:, 2] < 0.5)
    both_alive = enemy_p & enemy_n

    dists_p = slots_p[:, 8] * 16.0
    dists_n = slots_n[:, 8] * 16.0
    n_enemies = int(np.sum(enemy_p))
    has_shield = float(obs_prev[V2_OBS_SIZE + 0])
    attack_cd = float(obs_prev[V2_OBS_SIZE + 3])

    bonus = 0.0

    # 1. Creeper fuse emergency retreat (takes priority over approaching)
    creeper_fuse_mask = both_alive & (spec_p[:, 0] > 0.5) & (dists_p < 4.8)
    creeper_active = bool(np.any(creeper_fuse_mask))
    if creeper_coef > 0.0 and creeper_active:
        deltas = dists_n[creeper_fuse_mask] - dists_p[creeper_fuse_mask]
        bonus += float(creeper_coef * np.clip(float(deltas.mean()), -0.5, 1.2))

    # 2. Anti-surround penalty (> 120 deg pincer within 4.5 blocks)
    if pack_kite_coef > 0.0 and anti_surround_penalty > 0.0:
        near_idx = np.where(enemy_p & (dists_p < 4.5))[0]
        if len(near_idx) >= 2:
            vecs = slots_p[near_idx][:, [9, 10]]  # (ego_dx/16, ego_dz/16)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-4
            if int(np.sum(valid)) >= 2:
                unit = vecs[valid] / norms[valid]
                dots = unit @ unit.T
                # Check off-diagonal pairs for dot < -0.5 (angle > 120 deg)
                tri_i, tri_j = np.triu_indices(len(unit), k=1)
                if np.any(dots[tri_i, tri_j] < -0.5):
                    bonus -= float(anti_surround_penalty)

    # 3. Ranged / bow enemy close-in pressure (prevents passive orbiting under skeleton fire)
    bow_mask = both_alive & (equip_p[:, 10] > 0.5)
    has_bow = bool(np.any(bow_mask))
    if ranged_rush_coef > 0.0 and has_bow and not creeper_active:
        bow_indices = np.where(bow_mask)[0]
        nearest_bow = int(bow_indices[int(np.argmin(dists_p[bow_indices]))])
        if dists_p[nearest_bow] > 2.8:
            delta_bow = float(dists_p[nearest_bow] - dists_n[nearest_bow])
            bonus += float(ranged_rush_coef * np.clip(delta_bow, -0.5, 1.0))

    # 4. Melee pack-centroid cooldown kiting (never rewards running from skeletons)
    if pack_kite_coef > 0.0 and (has_shield < 0.5 or n_enemies >= 2):
        melee_mask = both_alive & (equip_p[:, 10] < 0.5) & (dists_p < 5.0)
        if np.any(melee_mask):
            md_p = dists_p[melee_mask]
            md_n = dists_n[melee_mask]
            nearest_melee = float(md_p.min())
            weights = 1.0 / np.maximum(md_p, 0.75)
            weights = weights / float(weights.sum())
            c_prev = float(np.sum(weights * md_p))
            c_next = float(np.sum(weights * md_n))
            if attack_cd < 0.80 and nearest_melee < 3.5:
                bonus += float(pack_kite_coef * np.clip(c_next - c_prev, -0.5, 1.0))
            elif attack_cd >= 0.85 and nearest_melee > 2.8 and not creeper_active:
                bonus += float(0.6 * pack_kite_coef * np.clip(c_prev - c_next, -0.5, 1.0))

    return float(bonus)


def food_sustain_shaping(
    obs_prev: np.ndarray,
    obs_next: np.ndarray | None,
    use_act: int,
    *,
    food_coef: float = 0.0,
) -> float:
    """Encourage safe in-combat eating when injured (behind cover or > 3.2 blocks away).

    Works with toggle semantics (0=keep eating, 1=start eating, 2=cancel eating):
    rewards initiating eating in a safe window, gives an immediate credit bonus when
    food level jumps (steak consumed), and rewards subsequent HP regeneration.
    """
    if food_coef <= 0.0 or obs_next is None or len(obs_prev) < V4_OBS_SIZE or len(obs_next) < V4_OBS_SIZE:
        return 0.0
    hp_prev = float(obs_prev[0])
    hp_next = float(obs_next[0])
    has_food = float(obs_prev[V2_OBS_SIZE + 8])
    food_prev = float(obs_prev[V2_OBS_SIZE + 9])
    food_next = float(obs_next[V2_OBS_SIZE + 9])

    slots = np.asarray(obs_prev[SELF_SIZE:SELF_SIZE + 7 * SLOT_SIZE], dtype=np.float32).reshape(7, SLOT_SIZE)
    enemy_mask = (slots[:, 0] > 0.5) & (slots[:, 2] < 0.5)
    if np.any(enemy_mask):
        e_indices = np.where(enemy_mask)[0]
        e_dists = slots[e_indices, 8] * 16.0
        nearest_i = int(e_indices[int(np.argmin(e_dists))])
        d_min = float(slots[nearest_i, 8] * 16.0)
        nearest_visible = float(slots[nearest_i, 20]) > 0.5
    else:
        d_min = 16.0
        nearest_visible = False

    safe_window = (d_min > 3.2) or (not nearest_visible)
    bonus = 0.0
    if int(use_act) == 1:
        if has_food < 0.5 or food_prev >= 0.98 or (d_min < 2.4 and nearest_visible):
            bonus -= 0.25 * food_coef
        elif hp_prev <= 0.75 and safe_window:
            bonus += 0.45 * food_coef
        elif hp_prev >= 0.95:
            bonus -= 0.10 * food_coef
    # Immediate credit the tick a real steak finishes being eaten (food rises!)
    if has_food > 0.5 and food_next > food_prev + 0.05:
        bonus += 3.0 * food_coef
    # Plus credit as vanilla saturation regenerates HP
    if has_food > 0.5 and hp_next > hp_prev + 1e-4:
        healed_hp = min((hp_next - hp_prev) * 20.0, 4.0)
        bonus += 1.5 * food_coef * healed_hp
    return float(bonus)


HAZARD_TERRAIN_MODES = frozenset(("cliff", "riverbank", "outpost_slope"))


def hazard_terrain_shaping(
    *,
    terrain_mode: str,
    in_water_prev: bool,
    in_water_now: bool,
    fall_damage: float,
    self_y: float,
    shield_blocked: bool,
    shield_mode: str = "off",
    cliff_dropped_already: bool = False,
    water_exit_cooldown: int = 0,
    obs: np.ndarray | None = None,
    act: np.ndarray | list[int] | None = None,
    spatial_grid: int = 11,
    spatial_channels: int = SPATIAL_CHANNELS,
    fall_damage_coef: float = 0.35,
    cliff_drop_penalty: float = 1.50,
    water_step_penalty: float = 0.04,
    water_exit_bonus: float = 0.25,
    shield_block_penalty: float = 0.03,
    hazard_step_penalty: float = 0.08,
    hazard_lip_penalty: float = 0.04,
    hazard_away_bonus: float = 0.03,
    cliff_y_threshold: float = 76.5,
) -> tuple[float, bool, int]:
    """Phase 5 hazard-terrain shaping (strictly 0.0 outside cliff/riverbank/outpost_slope).

    Combines true physical outcomes (fall damage, first cliff-bottom drop, water dwell/exit,
    shield block) with zero-delay ego-grid (`ch4: hazard`) directional awareness so the
    `SpatialGridEncoder` learns immediately not to backpedal or strafe into cliffs/water
    and not to hug the 1-block cliff lip (eliminating knockback drops and shield-clipping).

    Returns ``(bonus, new_cliff_dropped_already, new_water_exit_cooldown)``.
    """
    mode = str(terrain_mode or "flat").lower()
    cd = max(0, int(water_exit_cooldown) - 1)
    dropped = bool(cliff_dropped_already)
    if mode not in HAZARD_TERRAIN_MODES:
        return 0.0, dropped, cd

    bonus = 0.0
    if fall_damage > 0.0 and fall_damage_coef > 0.0:
        bonus -= float(fall_damage_coef) * float(fall_damage)
    if (not dropped) and float(self_y) < float(cliff_y_threshold) and cliff_drop_penalty > 0.0:
        bonus -= float(cliff_drop_penalty)
        dropped = True
    if in_water_now:
        if water_step_penalty > 0.0:
            bonus -= float(water_step_penalty)
    elif in_water_prev and cd == 0 and water_exit_bonus > 0.0:
        bonus += float(water_exit_bonus)
        cd = 30
    if str(shield_mode).lower() == "live" and shield_blocked and shield_block_penalty > 0.0:
        bonus -= float(shield_block_penalty)

    # Zero-delay ego-grid hazard awareness (dry-land steps above cliff bottom)
    if (
        (not in_water_now)
        and float(self_y) >= float(cliff_y_threshold)
        and obs is not None
        and act is not None
        and int(spatial_grid) >= 5
        and int(spatial_channels) >= 5
    ):
        g = int(spatial_grid)
        sc = int(spatial_channels)
        tail_len = sc * g * g
        obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        if obs_arr.shape[0] >= tail_len:
            haz = obs_arr[-tail_len:].reshape(sc, g, g)[4]
            c = g // 2
            haz_ahead = bool(haz[max(0, c - 2):c, max(0, c - 1):min(g, c + 2)].max() > 0.5)
            haz_behind = bool(haz[c + 1:min(g, c + 3), max(0, c - 1):min(g, c + 2)].max() > 0.5)
            haz_left = bool(haz[max(0, c - 1):min(g, c + 2), max(0, c - 2):c].max() > 0.5)
            haz_right = bool(haz[max(0, c - 1):min(g, c + 2), c + 1:min(g, c + 3)].max() > 0.5)
            on_lip = bool(haz[max(0, c - 1):min(g, c + 2), max(0, c - 1):min(g, c + 2)].max() > 0.5)

            fwd_act = int(act[1]) if len(act) > 1 else 0
            strf_act = int(act[2]) if len(act) > 2 else 0

            stepped_into_haz = False
            if fwd_act == 1 and haz_ahead:
                bonus -= float(hazard_step_penalty)
                stepped_into_haz = True
            elif fwd_act == 2 and haz_behind:
                bonus -= float(hazard_step_penalty)
                stepped_into_haz = True
            if strf_act == 1 and haz_left:
                bonus -= float(hazard_step_penalty)
                stepped_into_haz = True
            elif strf_act == 2 and haz_right:
                bonus -= float(hazard_step_penalty)
                stepped_into_haz = True

            if on_lip and hazard_lip_penalty > 0.0:
                bonus -= float(hazard_lip_penalty)

            # Non-farmable inland escape bonus (< hazard_lip_penalty + hazard_step_penalty)
            if (not stepped_into_haz) and hazard_away_bonus > 0.0:
                escaped = (
                    (haz_behind and fwd_act == 1 and not haz_ahead)
                    or (haz_ahead and fwd_act == 2 and not haz_behind)
                    or (haz_left and strf_act == 2 and not haz_right)
                    or (haz_right and strf_act == 1 and not haz_left)
                )
                if escaped:
                    bonus += float(hazard_away_bonus)

    return float(bonus), dropped, cd


def parse_terrain_mix(spec: str) -> list[tuple[str, float]]:
    """Parse ``'flat:0.3,micro:0.5,cave:0.2'`` into normalized ``[(mode, prob), ...]``."""
    s = str(spec or "").strip()
    if not s:
        return []
    pairs: list[tuple[str, float]] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            m, w = tok.split(":", 1)
            pairs.append((m.strip().lower(), max(0.0, float(w.strip()))))
        else:
            pairs.append((tok.lower(), 1.0))
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return []
    return [(m, w / total) for m, w in pairs if w > 0.0]


def parse_float_range(spec: str) -> tuple[float, float] | None:
    s = str(spec or "").strip()
    if not s:
        return None
    parts = [float(p.strip()) for p in s.split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"expected 'lo,hi' range, got {spec!r}")
    lo, hi = min(parts[0], parts[1]), max(parts[0], parts[1])
    return (lo, hi)


def parse_scenario_list(spec: str) -> list[tuple[int, int, list[str], str, str]]:
    """Parse scenario specs into ``(a_size, b_players, b_mobs, a_gear, b_gear)`` tuples.

    Examples:
      - ``"2v2"`` -> ``(2, 2, [], "default", "default")``
      - ``"2v2@sword"`` -> ``(2, 2, [], "sword", "sword")``
      - ``"2v2@sword/default"`` -> ``(2, 2, [], "sword", "default")``
      - ``"1v2@bare:zombie+skeleton"`` -> ``(1, 0, ["zombie", "skeleton"], "bare", "default")``
      - ``"2v3:1+zombie+skeleton"`` -> ``(2, 1, ["zombie", "skeleton"], "default", "default")``
    """
    out: list[tuple[int, int, list[str], str, str]] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if ":" in tok:
            left_part, b_part = tok.split(":", 1)
            parts = [p.strip() for p in b_part.split("+") if p.strip()]
            if parts and parts[0].isdigit():
                b_players_override = int(parts[0])
                b_mobs = parts[1:]
            else:
                b_players_override = 0
                b_mobs = parts
        else:
            left_part = tok
            b_players_override = None
            b_mobs = []

        a_gear = "default"
        b_gear = "default"
        if "@" in left_part:
            size_part, gear_part = left_part.split("@", 1)
            if "/" in gear_part:
                a_gear, b_gear = [g.strip() or "default" for g in gear_part.split("/", 1)]
            else:
                a_gear = gear_part.strip() or "default"
                b_gear = "default" if b_mobs else a_gear
        else:
            size_part = left_part

        a_str, b_str = size_part.split("v")
        a_sz = int(a_str)
        b_players = int(b_str) if b_players_override is None else b_players_override
        out.append((a_sz, b_players, b_mobs, a_gear, b_gear))
    return out or [(2, 2, [], "default", "default"), (3, 3, [], "default", "default"), (4, 4, [], "default", "default")]


def load_shared_policy(
    init: str,
    *,
    num_roles: int = 2,
    self_equip_size: int = 0,
    role_film: bool = False,
    spatial_grid: int = 0,
    spatial_channels: int = SPATIAL_CHANNELS,
    spatial_nav_skip: bool = False,
) -> tuple[RecurrentEntityPointerPolicy, dict]:
    ck = torch.load(init, map_location="cpu")
    ck_se_sz = int(ck.get("self_equip_size", 0))
    se_sz = int(self_equip_size or ck_se_sz)
    use_film = bool(role_film or ck.get("role_film", False))
    sg = int(spatial_grid or ck.get("spatial_grid", 0))
    sc = int(spatial_channels if sg > 0 else ck.get("spatial_channels", 0))
    use_nav_skip = bool(spatial_nav_skip or ck.get("spatial_nav_skip", False)) and sg > 0
    model = RecurrentEntityPointerPolicy(
        hidden=int(ck.get("hidden", 128)),
        heads=4,
        obs_v2=True,
        identity_size=0,
        a2_adapter=False,
        num_roles=int(num_roles or ck.get("num_roles", 2)),
        self_equip_size=se_sz,
        role_film=use_film,
        spatial_grid=sg,
        spatial_channels=sc if sg > 0 else SPATIAL_CHANNELS,
        spatial_nav_skip=use_nav_skip,
    )
    sd = ck.get("state_dict", ck)
    model_sd = model.state_dict()
    # Filter out legacy identity_proj / a2_adapter keys when migrating from fixed-ID checkpoints,
    # and support zero-initialized column expansion when upgrading self_equip_size (e.g. 4 -> 12).
    filtered = {}
    expanded_weights: list[tuple[str, torch.Tensor]] = []
    for k, v in sd.items():
        if k.startswith("identity_proj") or k.startswith("a2_adapter"):
            continue
        if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape):
            if (
                k in ("encoder.self_equip_proj.weight", "role_equip_skip.weight")
                and v.ndim == 2
                and model_sd[k].ndim == 2
                and v.shape[0] == model_sd[k].shape[0]
            ):
                expanded_weights.append((k, v))
            continue
        filtered[k] = v
    model.load_state_dict(filtered, strict=False)
    if expanded_weights:
        with torch.no_grad():
            cur_params = dict(model.named_parameters())
            for k, old_w in expanded_weights:
                param = cur_params.get(k)
                if param is None:
                    continue
                param.zero_()
                cols = min(int(old_w.shape[1]), int(param.shape[1]))
                param[:, :cols].copy_(old_w[:, :cols])
    return model, ck


def save_shared_policy(model: RecurrentEntityPointerPolicy, out_path: Path, *, ego_centric: bool) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "hidden": model.hidden,
        "obs_v2": True,
        "ego_centric": ego_centric,
        "identity_size": 0,
        "a2_adapter": False,
        "num_roles": model.num_roles,
        "self_equip_size": model.self_equip_size,
        "role_film": model.role_film,
        "spatial_grid": model.spatial_grid,
        "spatial_channels": model.spatial_channels,
        "spatial_nav_skip": model.use_spatial_nav_skip,
    }, out_path)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init", "--resume", dest="init", required=True)
    p.add_argument("--kl-ref", default="", help="Optional frozen KL reference checkpoint (defaults to --init)")
    p.add_argument("--ports", default="8930,8931,8932,8933")
    p.add_argument("--sizes", default="2v2,3v3,4v4", help="Comma-separated team sizes sampled across shards")
    p.add_argument(
        "--scenarios",
        default="",
        help="Optional rich scenario list overriding --sizes, e.g. 2v2,1v2,2v3,1v2:zombie+skeleton,2v3:1+zombie+skeleton",
    )
    p.add_argument("--num-roles", type=int, default=2)
    p.add_argument("--role-film", action="store_true", help="Enable role-conditioned FiLM modulation on LSTM output")
    p.add_argument("--self-equip", action="store_true", help="Enable self-equipment/self-state obs and shield action masking")
    p.add_argument("--self-equip-size", type=int, default=0, help="Explicit self_equip vector width (e.g. 4 for legacy v3, 12 for full terrain/food/defensive state)")
    p.add_argument("--spatial-grid", type=int, default=0, help="Optional 2.5D ego-centric spatial grid size (e.g. 11 for 9x11x11 Voxel-as-Channels + entity overlay)")
    p.add_argument("--spatial-nav-skip", action="store_true", help="Attach zero-init directional ego-sector SpatialNavSkip residual head directly onto fwd/strafe/jump/sprint logits")
    p.add_argument("--freeze-backbone-nav", action="store_true", help="Freeze all base policy weights and train ONLY the hazard-gated SpatialNavSkip expert (zero forgetting on non-hazard states)")
    p.add_argument("--lock-nav-jmp-spr", action="store_true", help="Zero and freeze jump/sprint output rows [6:10] of SpatialNavSkip so only fwd/back and strafe are modulated")
    p.add_argument("--terrain-mix", default="", help="Optional terrainMode mix for 1vN mob episodes, e.g. 'flat:0.25,micro:0.10,cave:0.10,cliff:0.20,riverbank:0.20,outpost_slope:0.15'")
    p.add_argument("--hazard-shaping", action="store_true", help="Enable Phase 5 cliff/water/shield-block reward shaping on cliff/riverbank/outpost_slope episodes")
    p.add_argument("--shield-mode", choices=("off", "live"), default="off", help="Safe Action Shield mode passed to nvn-bridge.mjs (off=Stage 1, live=Stage 2)")
    p.add_argument("--fall-damage-coef", type=float, default=0.35, help="Penalty per HP of fall damage on hazard terrains")
    p.add_argument("--cliff-drop-penalty", type=float, default=1.50, help="One-shot penalty on first cliff-bottom drop (selfY < 76.5) per episode")
    p.add_argument("--water-step-penalty", type=float, default=0.04, help="Per-step penalty while in water on hazard terrains")
    p.add_argument("--water-exit-bonus", type=float, default=0.25, help="One-shot bonus on climbing out of water (30-step cooldown)")
    p.add_argument("--shield-block-penalty", type=float, default=0.03, help="Per-step penalty when Safe Action Shield blocks movement (shield-mode=live)")
    p.add_argument("--hazard-step-penalty", type=float, default=0.08, help="Zero-delay penalty for stepping toward adjacent ch4=1 cliff/water cells")
    p.add_argument("--hazard-lip-penalty", type=float, default=0.04, help="Per-step penalty for hugging within 1 block of a cliff/water lip")
    p.add_argument("--hazard-away-bonus", type=float, default=0.03, help="Small non-farmable bonus for stepping inland away from adjacent hazard")
    p.add_argument("--food-coef", type=float, default=0.0, help="Safe in-combat food eating & healing shaping coef (Stage 2)")
    p.add_argument("--unlock-use", action="store_true", help="Re-initialize collapsed 'use' head (index 6) and release it from KL anchor for food eating exploration")
    p.add_argument("--resume-use", action="store_true", help="Keep existing 'use' head weights (no re-init) while keeping 10x LR and KL anchor on (0,1,2,4,5)")
    p.add_argument("--unlock-back", action="store_true", help="Unlock collapsed BC backpedal logit (class 2 of forward head) for kiting exploration")
    p.add_argument("--kite-coef", type=float, default=0.0, help="Unshielded hit-and-run kiting shaping coef (only fires when has_shield == 0)")
    p.add_argument("--taken-coef", type=float, default=0.6, help="Damage-taken penalty multiplier in symmetric_agent_rewards (default 0.6; e.g. 1.25 for Solo-Kite)")
    p.add_argument("--pack-kite-coef", type=float, default=0.0, help="Multi-mob melee centroid cooldown kiting shaping coef")
    p.add_argument("--creeper-coef", type=float, default=0.0, help="Creeper fuse emergency retreat shaping coef")
    p.add_argument("--ranged-rush-coef", type=float, default=0.0, help="Close-in pressure shaping coef against bow-wielding enemies (skeleton/stray/pillager)")
    p.add_argument("--anti-surround-penalty", type=float, default=0.04, help="Per-step penalty when sandwiched (>120 deg) by >=2 enemies within 4.5 blocks")
    p.add_argument("--spawn-dist-range", default="", help="Optional Domain Randomization spawn distance range 'lo,hi' (e.g. '2.8,6.0')")
    p.add_argument("--init-hp-range", default="", help="Optional Domain Randomization initial Team-A HP range 'lo,hi' (e.g. '12,20')")
    p.add_argument("--init-hp-prob", type=float, default=0.0, help="Probability per episode of sampling randomized initial Team-A HP from --init-hp-range")
    p.add_argument("--flank-spawn-prob", type=float, default=0.0, help="Probability per 1vN mob episode of spawning mobs in a semi-flanked arc around A1")
    p.add_argument("--steps", "--total-steps", dest="steps", type=int, default=20480, help="Total environment steps across all parallel shards")
    p.add_argument("--rollout", type=int, default=512, help="Total environment steps per update")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--critic-lr", type=float, default=3e-4)
    p.add_argument("--critic-warmup-updates", type=int, default=4)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--kl-coef", type=float, default=0.08)
    p.add_argument("--role-div-coef", type=float, default=0.02, help="Mutual-information role specialization weight")
    p.add_argument("--role-cond-ent-coef", type=float, default=0.0, help="Conditional entropy minimization weight inside MI (e.g. 1.2 prevents [0.5,0.5] collapse)")
    p.add_argument("--role-repel-coef", type=float, default=0.0, help="Unsupervised within-team role orthogonality weight E[p_i . p_j]")
    p.add_argument("--unlock-tactical-heads", action="store_true")
    p.add_argument("--unlock-movement-kl", action="store_true", help="Only anchor target/attack/use heads in KL so movement & shield heads can diverge freely for role specialization")
    p.add_argument("--tactical-init-bias", type=float, default=1.0)
    p.add_argument("--draw-penalty", type=float, default=2.0)
    p.add_argument("--death-penalty", type=float, default=0.0, help="Shared team penalty whenever any Team-A member dies (universal survival incentive, zero role labels)")
    p.add_argument("--reward-alpha", type=float, default=0.5)
    p.add_argument("--approach-coef", type=float, default=0.0, help="Distance-closing shaping coef when nearest enemy > --far-dist")
    p.add_argument("--far-shield-penalty", type=float, default=0.0, help="Per-step penalty for raising shield when nearest enemy > --far-dist")
    p.add_argument("--far-dist", type=float, default=4.2, help="Distance threshold (blocks) for approach/far-shield shaping")
    p.add_argument("--scripted-min-prob", type=float, default=0.45)
    p.add_argument("--spawn-distance", type=float, default=0.0, help="Optional half-arena spawn distance override (0 uses 4.0 for mobs / 3.5 for PvP)")
    p.add_argument("--pool-update-every", type=int, default=6)
    p.add_argument("--pool-size", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)

    se_size = int(a.self_equip_size) if int(a.self_equip_size) > 0 else (SELF_EQUIP_SIZE if a.self_equip else 0)
    actor, init_meta = load_shared_policy(
        a.init, num_roles=a.num_roles, self_equip_size=se_size, role_film=a.role_film,
        spatial_grid=int(a.spatial_grid), spatial_nav_skip=bool(a.spatial_nav_skip),
    )
    se_size = actor.self_equip_size
    sg_size = actor.spatial_grid
    use_film = actor.role_film
    use_nav_skip = actor.use_spatial_nav_skip
    ego_centric = bool(init_meta.get("ego_centric", True))
    ref_path = a.kl_ref.strip() or a.init
    ref, _ = load_shared_policy(
        ref_path, num_roles=a.num_roles, self_equip_size=se_size, role_film=use_film,
        spatial_grid=sg_size, spatial_nav_skip=use_nav_skip,
    )
    ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)

    kl_head_indices = ANCHORED_HEAD_INDICES if a.unlock_tactical_heads else None
    if a.unlock_tactical_heads:
        reset_tactical_heads(actor, bias_off=a.tactical_init_bias)
    if a.unlock_movement_kl:
        # Anchor attack(2) and use(6) in action_logits (target is always anchored),
        # freeing forward/back, strafe, shield, jump, sprint from old rush-forward KL pull.
        kl_head_indices = (2, 6)
    if a.unlock_back:
        # Soften forward/back head temperature and unlock the BC-collapsed 'back' class (index 2)
        # so initial exploration is ~[stay=23%, fwd=64%, back=12%] instead of back=0.0003%.
        with torch.no_grad():
            actor.action_heads[0].weight.mul_(0.35)
            actor.action_heads[0].bias.mul_(0.35)
            nn.init.normal_(actor.action_heads[0].weight[2], mean=0.0, std=0.05)
            actor.action_heads[0].bias[2] = -0.2
        # Anchor attack(2) and use(6) in action_logits (target is always anchored),
        # leaving forward/back(0) free to learn cooldown-timed kiting.
        kl_head_indices = (2, 6)
    if a.unlock_use:
        # Re-initialize the collapsed BC/Stage1 use head (action_heads[6]: 0=keep, 1=start_eat, 2=cancel_eat).
        # Scaling old weights leaves W[0]@h - W[1]@h ≈ +4.2 (~98.5% keep), choking exploration.
        # Physical mask silences use=1/2 whenever has_food==0 or food>=0.98, so fresh weights + biases
        # only apply on hungry-with-food steps (~43% keep, ~53% start_eat, ~4% cancel_eat).
        with torch.no_grad():
            nn.init.normal_(actor.action_heads[6].weight, mean=0.0, std=0.02)
            actor.action_heads[6].bias.zero_()
            actor.action_heads[6].bias[0] = 0.2
            actor.action_heads[6].bias[1] = 0.4
            actor.action_heads[6].bias[2] = -2.2
        # Preserve proven Solo-Kite movement/attack/sprint backbone via KL while freeing shield(3) & use(6).
        kl_head_indices = (0, 1, 2, 4, 5)
    elif a.resume_use:
        kl_head_indices = (0, 1, 2, 4, 5)

    critic = EntityValueNet(
        hidden=actor.hidden, heads=4, self_equip_size=se_size, spatial_grid=sg_size,
    )
    if a.freeze_backbone_nav:
        if actor.spatial_nav_skip is None:
            raise SystemExit("--freeze-backbone-nav requires --spatial-nav-skip and --spatial-grid > 0")
        for name_p, param in actor.named_parameters():
            param.requires_grad_(name_p.startswith("spatial_nav_skip."))
    if a.lock_nav_jmp_spr and actor.spatial_nav_skip is not None:
        out_lin = actor.spatial_nav_skip.net[-1]
        if out_lin.out_features > 6:
            with torch.no_grad():
                out_lin.weight[6:].zero_()
                out_lin.bias[6:].zero_()
            w_mask = torch.ones_like(out_lin.weight)
            w_mask[6:] = 0.0
            b_mask = torch.ones_like(out_lin.bias)
            b_mask[6:] = 0.0
            out_lin.weight.register_hook(lambda g: g * w_mask.to(g.device))
            out_lin.bias.register_hook(lambda g: g * b_mask.to(g.device))
    # Give newly attached spatial_encoder 5x LR, spatial_nav_skip 15x LR (or 1x when frozen-backbone),
    # and unlocked use head 10x LR.
    spatial_params = []
    nav_skip_params = []
    use_params = []
    base_params = []
    for name_p, param in actor.named_parameters():
        if not param.requires_grad:
            continue
        if (a.unlock_use or a.resume_use) and name_p.startswith("action_heads.6."):
            use_params.append(param)
        elif name_p.startswith("spatial_nav_skip."):
            nav_skip_params.append(param)
        elif sg_size > 0 and "spatial_encoder" in name_p:
            spatial_params.append(param)
        else:
            base_params.append(param)
    param_groups = []
    if base_params:
        param_groups.append({"params": base_params, "lr": a.lr})
    if spatial_params:
        param_groups.append({"params": spatial_params, "lr": a.lr * 5.0})
    if nav_skip_params:
        param_groups.append({"params": nav_skip_params, "lr": a.lr if a.freeze_backbone_nav else a.lr * 15.0})
    if use_params:
        param_groups.append({"params": use_params, "lr": a.lr * 10.0})
    opt_actor = torch.optim.Adam(param_groups)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=a.critic_lr)

    pool = OpponentPool(max_size=a.pool_size)
    pool.add(ref.state_dict(), label="anchor", pinned=True, min_prob=0.15)
    pool.add_scripted("standard", label="scripted:standard", pinned=True, min_prob=a.scripted_min_prob)

    ports = parse_ports(8930, a.ports)
    num_envs = len(ports)
    if a.scenarios.strip():
        scenario_list = parse_scenario_list(a.scenarios)
    else:
        scenario_list = [(asz, bsz, [], "default", "default") for asz, bsz in parse_size_list(a.sizes)]
    steps_per_env = max(1, int(a.rollout) // num_envs)

    envs = [
        NvnMultiEnv(
            port=pt, ego_centric=ego_centric,
            self_equip=(se_size > 0), self_equip_size=se_size,
            spatial_grid=sg_size,
        )
        for pt in ports
    ]
    opps_per_env = [
        load_shared_policy(
            a.init, num_roles=a.num_roles, self_equip_size=se_size, role_film=use_film,
            spatial_grid=sg_size, spatial_nav_skip=use_nav_skip,
        )[0].eval()
        for _ in range(num_envs)
    ]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "metrics.jsonl"
    executor = ThreadPoolExecutor(max_workers=num_envs) if num_envs > 1 else None
    t_start = time.time()

    spawn_dist_range = parse_float_range(a.spawn_dist_range)
    init_hp_range = parse_float_range(a.init_hp_range)
    terrain_mix = parse_terrain_mix(a.terrain_mix)

    def prepare_reset(env_idx: int, seed: int):
        a_sz, b_players, b_mobs, a_gear, b_gear = scenario_list[int(rng.integers(0, len(scenario_list)))]
        a_keys = [f"A{i}" for i in range(1, a_sz + 1)]
        b_keys = [f"B{i}" for i in range(1, b_players + 1)]
        controllers = {k: "learner" for k in a_keys}
        bot_gear: dict[str, str] = {}
        eff_a_gear = a_gear
        eff_b_gear = b_gear
        if "+" in a_gear:
            # Asymmetric per-bot team gear: randomly permute across A1..An every episode
            # so roles MUST emerge from equipment/situation, never from hardcoded slot IDs.
            gear_parts = [g.strip() for g in a_gear.split("+") if g.strip()]
            assigned = [gear_parts[i % len(gear_parts)] for i in range(a_sz)]
            perm = rng.permutation(a_sz)
            for idx_k, ak in enumerate(a_keys):
                bot_gear[ak] = assigned[int(perm[idx_k])]
            eff_a_gear = "default"
        if "+" in b_gear and len(b_keys) > 0:
            b_parts = [g.strip() for g in b_gear.split("+") if g.strip()]
            b_assigned = [b_parts[i % len(b_parts)] for i in range(len(b_keys))]
            b_perm = rng.permutation(len(b_keys))
            for idx_k, bk in enumerate(b_keys):
                bot_gear[bk] = b_assigned[int(b_perm[idx_k])]
            eff_b_gear = "default"
        # Allow league self-play on all equal-size PvP matchups (including asymmetric/mirror role PvP)
        # so PvP role tactics (Tank peel + DPS kite) evolve in a balanced arms race and transfer to PvE.
        use_league = (len(b_mobs) == 0) and (a_sz == b_players)
        if use_league:
            opp_idx, entry = pool.sample_entry(rng)
            if entry["kind"] == "scripted":
                for k in b_keys:
                    controllers[k] = "scripted"
                b_learners = False
                b_behavior = entry["behavior"]
            else:
                opps_per_env[env_idx].load_state_dict(entry["a1"], strict=False)
                for k in b_keys:
                    controllers[k] = "learner"
                b_learners = True
                b_behavior = "standard"
        else:
            opp_idx = -1
            for k in b_keys:
                controllers[k] = "scripted"
            b_learners = False
            b_behavior = "standard"
        if spawn_dist_range is not None:
            spawn_dist = float(np.round(rng.uniform(spawn_dist_range[0], spawn_dist_range[1]), 2))
        else:
            spawn_dist = float(a.spawn_distance) if a.spawn_distance > 0.0 else (4.0 if b_mobs else 3.5)
        healths: dict[str, int] = {}
        if init_hp_range is not None and len(b_mobs) > 0 and a.init_hp_prob > 0.0 and float(rng.random()) < a.init_hp_prob:
            lo_hp = max(1, int(round(init_hp_range[0])))
            hi_hp = min(20, int(round(init_hp_range[1])))
            for ak in a_keys:
                healths[ak] = int(rng.integers(lo_hp, hi_hp + 1))
        flank_spawn = (
            a_sz == 1
            and len(b_mobs) >= 2
            and a.flank_spawn_prob > 0.0
            and float(rng.random()) < a.flank_spawn_prob
        )
        terrain_mode = "flat"
        if terrain_mix and len(b_mobs) > 0:
            modes = [m for m, _ in terrain_mix]
            probs = [p for _, p in terrain_mix]
            terrain_mode = str(modes[int(rng.choice(len(modes), p=probs))])
        opts = {
            "sizes": {"A": a_sz, "B": b_players},
            "bMobs": list(b_mobs),
            "controllers": controllers,
            "bBehavior": b_behavior,
            "aGear": eff_a_gear,
            "bGear": eff_b_gear,
            **({"botGear": bot_gear} if bot_gear else {}),
            **({"healths": healths} if healths else {}),
            **({"flankSpawn": True} if flank_spawn else {}),
            **({"terrainMode": terrain_mode, "terrainSeed": int(seed)} if terrain_mode != "flat" else {}),
            "shieldMode": a.shield_mode,
            "distance": spawn_dist,
            "teamTermination": True,
            "cooperationReward": True,
            "randomSides": True,
        }
        return opts, a_keys, b_keys, b_learners, opp_idx, seed, terrain_mode

    try:
        specs = [prepare_reset(e, a.seed + e * 10000) for e in range(num_envs)]
        if executor is not None:
            init_res = list(executor.map(
                lambda item: envs[item[0]].reset(seed=item[1][5], options=item[1][0]),
                enumerate(specs),
            ))
        else:
            init_res = [envs[0].reset(seed=specs[0][5], options=specs[0][0])]

        obs_list = [r[0] for r in init_res]
        info_list = [r[1] for r in init_res]
        a_keys_list = [s[1] for s in specs]
        b_keys_list = [s[2] for s in specs]
        b_learners_list = [s[3] for s in specs]
        opp_idx_list = [s[4] for s in specs]
        terrain_mode_list = [s[6] for s in specs]
        hazard_state = [
            {k: {"in_water": bool((info_list[e].get("inWaterByBot") or {}).get(k, False)), "cliff_dropped": False, "water_exit_cd": 0} for k in a_keys_list[e]}
            for e in range(num_envs)
        ]
        hA = [{k: actor.zero_hidden(1) for k in a_keys_list[e]} for e in range(num_envs)]
        hB = [{k: opps_per_env[e].zero_hidden(1) for k in b_keys_list[e]} for e in range(num_envs)]

        total_env_steps = 0
        update = 0
        while total_env_steps < a.steps:
            # Store per-(env, agent_slot) streams so trajectories never mix across agents or episodes.
            # Keyed by stream_id = (env_idx, episode_counter, agent_key)
            streams: dict[tuple[int, int, str], dict] = {}
            ep_counter = [0] * num_envs
            ep_wins = ep_losses = ep_draws = 0
            haz_ep_total = haz_ep_drops = 0
            haz_steps_total = haz_water_steps = 0
            tot_a_steps = tot_sblk_steps = 0
            all_acts_log = []
            role_probs_log = []
            team_pair_obs: list[tuple[np.ndarray, np.ndarray]] = []
            role_sep_log: list[float] = []

            def get_stream(e: int, k: str) -> dict:
                sid = (e, ep_counter[e], k)
                if sid not in streams:
                    streams[sid] = {
                        "obs": [], "act": [], "lp": [], "h": [], "c": [],
                        "r": [], "v": [], "d": [], "ts": [], "env": e, "key": k, "boot": 0.0,
                    }
                return streams[sid]

            for _ in range(steps_per_env):
                step_actions = []
                active_sids_this_step: list[list[tuple[str, dict]]] = []
                for e in range(num_envs):
                    act_map: dict[str, np.ndarray] = {}
                    sids_e = []
                    ts = team_stats_from_info(info_list[e])
                    dead_map = info_list[e].get("dead", {}) or {}
                    if b_learners_list[e]:
                        with torch.no_grad():
                            for bk in b_keys_list[e]:
                                if dead_map.get(bk):
                                    act_map[bk] = np.zeros(8, dtype=np.int64)
                                    continue
                                ba, _, _, hb = opps_per_env[e].act(
                                    obs_list[e][bk], max_entities=7, hidden=hB[e][bk],
                                )
                                act_map[bk] = ba.numpy()
                                hB[e][bk] = (hb[0], hb[1])
                    living_step_obs: list[np.ndarray] = []
                    living_step_r0: list[float] = []
                    for ak in a_keys_list[e]:
                        if dead_map.get(ak):
                            act_map[ak] = np.zeros(8, dtype=np.int64)
                            continue
                        st = get_stream(e, ak)
                        hi, ci = hA[e][ak]
                        st["h"].append(hi.reshape(actor.hidden).clone())
                        st["c"].append(ci.reshape(actor.hidden).clone())
                        act, lp, _, hid = actor.act(
                            obs_list[e][ak], max_entities=7, hidden=hA[e][ak],
                        )
                        if actor.last_role_probs is not None:
                            rp_np = actor.last_role_probs.detach().cpu().numpy().reshape(-1)
                            role_probs_log.append(rp_np)
                            living_step_obs.append(obs_list[e][ak])
                            living_step_r0.append(float(rp_np[0]))
                        hA[e][ak] = (hid[0], hid[1])
                        act_np = act.numpy()
                        act_map[ak] = act_np
                        all_acts_log.append(act_np)
                        st["obs"].append(obs_list[e][ak])
                        st["act"].append(act_np)
                        st["lp"].append(float(lp))
                        st["ts"].append(ts)
                        with torch.no_grad():
                            o_t = torch.as_tensor(obs_list[e][ak], dtype=torch.float32).unsqueeze(0)
                            ts_t = torch.as_tensor(ts, dtype=torch.float32).unsqueeze(0)
                            st["v"].append(float(critic(o_t, ts_t).squeeze()))
                        sids_e.append((ak, st))
                    if len(living_step_obs) >= 2:
                        for i_p in range(len(living_step_obs)):
                            for j_p in range(i_p + 1, len(living_step_obs)):
                                team_pair_obs.append((living_step_obs[i_p], living_step_obs[j_p]))
                                role_sep_log.append(abs(living_step_r0[i_p] - living_step_r0[j_p]))
                    step_actions.append(act_map)
                    active_sids_this_step.append(sids_e)

                if executor is not None:
                    step_res = list(executor.map(lambda e: envs[e].step(step_actions[e]), range(num_envs)))
                else:
                    step_res = [envs[0].step(step_actions[0])]

                to_reset = []
                for e, (nobs, team_r, term, trunc, ninfo) in enumerate(step_res):
                    done = bool(term or trunc)
                    a_keys = a_keys_list[e]
                    dead_before = info_list[e].get("dead", {}) or {}
                    dead_after = ninfo.get("dead", {}) or {}
                    adj_team_r = float(team_r)
                    if a.death_penalty > 0.0:
                        new_deaths = sum(
                            1 for ak in a_keys if bool(dead_after.get(ak)) and not bool(dead_before.get(ak))
                        )
                        if new_deaths > 0:
                            adj_team_r -= a.death_penalty * new_deaths
                    rewards = symmetric_agent_rewards(
                        adj_team_r,
                        ninfo.get("dealtByBot"),
                        ninfo.get("damageByBot"),
                        agents=a_keys,
                        won=bool(ninfo.get("won")),
                        lost=bool(ninfo.get("lost")),
                        timeout=bool(ninfo.get("timeout")),
                        draw_penalty=a.draw_penalty,
                        alpha=a.reward_alpha,
                        taken_coef=a.taken_coef,
                    )
                    r_by_key = dict(zip(a_keys, rewards))
                    in_water_map = ninfo.get("inWaterByBot") or {}
                    fall_dmg_map = ninfo.get("fallDamageByBot") or {}
                    shield_blk_map = ninfo.get("shieldBlockedByBot") or {}
                    self_y_map = ninfo.get("selfYByBot") or {}
                    tmode_e = str(ninfo.get("terrainMode") or terrain_mode_list[e] or "flat").lower()
                    for ak, st in active_sids_this_step[e]:
                        r_val = r_by_key[ak]
                        hs = hazard_state[e].setdefault(ak, {"in_water": False, "cliff_dropped": False, "water_exit_cd": 0})
                        in_w_now = bool(in_water_map.get(ak, ninfo.get("inWater") if ak == "A1" else False))
                        sh_blk = bool(shield_blk_map.get(ak, ninfo.get("shieldBlocked") if ak == "A1" else False))
                        f_dmg = float(fall_dmg_map.get(ak, ninfo.get("fallDamage", 0.0) if ak == "A1" else 0.0))
                        sy = float(self_y_map.get(ak, ninfo.get("selfY", 80.0) if ak == "A1" else 80.0))
                        tot_a_steps += 1
                        if sh_blk:
                            tot_sblk_steps += 1
                        if tmode_e in HAZARD_TERRAIN_MODES:
                            haz_steps_total += 1
                            if in_w_now:
                                haz_water_steps += 1
                        if a.hazard_shaping:
                            h_bonus, new_dropped, new_cd = hazard_terrain_shaping(
                                terrain_mode=tmode_e,
                                in_water_prev=bool(hs["in_water"]),
                                in_water_now=in_w_now,
                                fall_damage=f_dmg,
                                self_y=sy,
                                shield_blocked=sh_blk,
                                shield_mode=a.shield_mode,
                                cliff_dropped_already=bool(hs["cliff_dropped"]),
                                water_exit_cooldown=int(hs["water_exit_cd"]),
                                obs=st["obs"][-1],
                                act=st["act"][-1],
                                spatial_grid=sg_size,
                                fall_damage_coef=a.fall_damage_coef,
                                cliff_drop_penalty=a.cliff_drop_penalty,
                                water_step_penalty=a.water_step_penalty,
                                water_exit_bonus=a.water_exit_bonus,
                                shield_block_penalty=a.shield_block_penalty,
                                hazard_step_penalty=a.hazard_step_penalty,
                                hazard_lip_penalty=a.hazard_lip_penalty,
                                hazard_away_bonus=a.hazard_away_bonus,
                            )
                            r_val += h_bonus
                            hs["cliff_dropped"] = new_dropped
                            hs["water_exit_cd"] = new_cd
                        elif sy < 76.5:
                            hs["cliff_dropped"] = True
                        hs["in_water"] = in_w_now
                        if not done and not dead_after.get(ak):
                            if a.approach_coef > 0.0 or a.far_shield_penalty > 0.0:
                                r_val += approach_and_shield_shaping(
                                    st["obs"][-1],
                                    nobs.get(ak),
                                    int(st["act"][-1][4]),
                                    approach_coef=a.approach_coef,
                                    far_shield_penalty=a.far_shield_penalty,
                                    far_dist=a.far_dist,
                                )
                            if a.kite_coef > 0.0:
                                r_val += no_shield_kite_shaping(
                                    st["obs"][-1],
                                    nobs.get(ak),
                                    kite_coef=a.kite_coef,
                                )
                            if a.pack_kite_coef > 0.0 or a.creeper_coef > 0.0 or a.ranged_rush_coef > 0.0:
                                r_val += pack_kite_shaping(
                                    st["obs"][-1],
                                    nobs.get(ak),
                                    pack_kite_coef=a.pack_kite_coef,
                                    creeper_coef=a.creeper_coef,
                                    ranged_rush_coef=a.ranged_rush_coef,
                                    anti_surround_penalty=a.anti_surround_penalty,
                                )
                            if a.food_coef > 0.0:
                                r_val += food_sustain_shaping(
                                    st["obs"][-1],
                                    nobs.get(ak),
                                    int(st["act"][-1][7]),
                                    food_coef=a.food_coef,
                                )
                        st["r"].append(r_val)
                        st["d"].append(done or bool(dead_after.get(ak)))
                    obs_list[e] = nobs; info_list[e] = ninfo
                    total_env_steps += 1
                    if done:
                        if tmode_e in HAZARD_TERRAIN_MODES:
                            haz_ep_total += 1
                            if any(bool(hazard_state[e].get(ak, {}).get("cliff_dropped")) for ak in a_keys):
                                haz_ep_drops += 1
                        won = bool(ninfo.get("won"))
                        lost = bool(ninfo.get("lost"))
                        if won:
                            ep_wins += 1
                        elif lost:
                            ep_losses += 1
                        else:
                            ep_draws += 1
                        if opp_idx_list[e] >= 0:
                            pool.record_result(opp_idx_list[e], won=won, draw=(not won and not lost))
                        ep_counter[e] += 1
                        to_reset.append((e, prepare_reset(e, a.seed + total_env_steps + e * 10000)))

                if to_reset:
                    if executor is not None and len(to_reset) > 1:
                        resets = list(executor.map(
                            lambda item: (item[0], envs[item[0]].reset(seed=item[1][5], options=item[1][0]), item[1]),
                            to_reset,
                        ))
                    else:
                        resets = [
                            (e, envs[e].reset(seed=sp[5], options=sp[0]), sp)
                            for e, sp in to_reset
                        ]
                    for e, (rob, rinf), sp in resets:
                        obs_list[e] = rob; info_list[e] = rinf
                        a_keys_list[e] = sp[1]; b_keys_list[e] = sp[2]
                        b_learners_list[e] = sp[3]; opp_idx_list[e] = sp[4]
                        terrain_mode_list[e] = sp[6]
                        hazard_state[e] = {
                            k: {"in_water": bool((rinf.get("inWaterByBot") or {}).get(k, False)), "cliff_dropped": False, "water_exit_cd": 0}
                            for k in sp[1]
                        }
                        hA[e] = {k: actor.zero_hidden(1) for k in sp[1]}
                        hB[e] = {k: opps_per_env[e].zero_hidden(1) for k in sp[2]}

            # Bootstrap value for unfinished agent streams at rollout end.
            stream_list = [st for st in streams.values() if len(st["r"]) > 0]
            for st in stream_list:
                if st["d"][-1]:
                    st["boot"] = 0.0
                else:
                    e = st["env"]; ak = st["key"]
                    if ak in obs_list[e]:
                        with torch.no_grad():
                            o_t = torch.as_tensor(obs_list[e][ak], dtype=torch.float32).unsqueeze(0)
                            ts_t = torch.as_tensor(team_stats_from_info(info_list[e]), dtype=torch.float32).unsqueeze(0)
                            st["boot"] = float(critic(o_t, ts_t).squeeze())

            adv_parts = []; ret_parts = []
            for st in stream_list:
                adv_s, ret_s = compute_gae(
                    np.asarray(st["r"], dtype=np.float32),
                    np.asarray(st["v"] + [st["boot"]], dtype=np.float32),
                    np.asarray(st["d"], dtype=bool),
                )
                adv_parts.append(adv_s); ret_parts.append(ret_s)

            adv_cat = np.concatenate(adv_parts)
            ret_cat = np.concatenate(ret_parts)
            adv_norm = (adv_cat - adv_cat.mean()) / (adv_cat.std() + 1e-8)

            o_t = torch.as_tensor(np.asarray([x for st in stream_list for x in st["obs"]]), dtype=torch.float32)
            ac_t = torch.as_tensor(np.asarray([x for st in stream_list for x in st["act"]]), dtype=torch.long)
            lp_old = torch.as_tensor(np.asarray([x for st in stream_list for x in st["lp"]]), dtype=torch.float32)
            h_t = torch.as_tensor(np.stack([x for st in stream_list for x in st["h"]]), dtype=torch.float32)
            c_t = torch.as_tensor(np.stack([x for st in stream_list for x in st["c"]]), dtype=torch.float32)
            ts_all = torch.as_tensor(np.asarray([x for st in stream_list for x in st["ts"]]), dtype=torch.float32)
            adv_t = torch.as_tensor(adv_norm, dtype=torch.float32)
            ret_t = torch.as_tensor(ret_cat, dtype=torch.float32)

            chunks = build_multi_env_chunks([st["d"] for st in stream_list], seq_len=a.seq_len)
            warmup = update < a.critic_warmup_updates
            for _ in range(a.epochs):
                order = rng.permutation(len(chunks))
                for ci_idx in order:
                    idx = chunks[int(ci_idx)]
                    idx_t = torch.as_tensor(idx, dtype=torch.long)
                    first = idx[0]

                    vp = critic(o_t[idx_t], ts_all[idx_t]).squeeze(-1)
                    v_loss = 0.5 * (vp - ret_t[idx_t]).pow(2).mean()
                    opt_critic.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt_critic.step()

                    if warmup:
                        continue
                    logp_seq, ent_seq, kl_mean, _ = unroll_chunk(
                        actor,
                        o_t[idx_t],
                        ac_t[idx_t],
                        (h_t[first], c_t[first]),
                        None,
                        ref=ref if a.kl_coef > 0 else None,
                        kl_coef=a.kl_coef,
                        kl_head_indices=kl_head_indices,
                    )
                    ratio = torch.exp(logp_seq - lp_old[idx_t])
                    surr = torch.min(ratio * adv_t[idx_t], torch.clamp(ratio, 0.8, 1.2) * adv_t[idx_t])
                    role_div_loss = torch.zeros((), dtype=torch.float32)
                    if a.role_div_coef > 0 and actor.role_selector is not None:
                        # Mutual Information I(S; R) = H(mean_p) - cond_coef * E[H(p | s)].
                        # Minimizing conditional entropy prevents [0.5, 0.5] uniform collapse
                        # while maximizing marginal entropy keeps all latent roles active.
                        rp = actor.role_probs_from_obs(o_t[idx_t], max_entities=7)
                        assert rp is not None
                        rp_c = rp.clamp_min(1e-6)
                        mean_p = rp_c.mean(dim=0).clamp_min(1e-6)
                        marg_ent = -(mean_p * mean_p.log()).sum()
                        cond_ent = -(rp_c * rp_c.log()).sum(dim=-1).mean()
                        role_div_loss = a.role_div_coef * (a.role_cond_ent_coef * cond_ent - marg_ent)
                    a_loss = -surr.mean() - a.ent_coef * ent_seq.mean() + a.kl_coef * kl_mean + role_div_loss
                    if a_loss.requires_grad:
                        opt_actor.zero_grad()
                        a_loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        opt_actor.step()

                # Unsupervised within-team role orthogonality: encourage concurrent teammates
                # to specialize into complementary latent roles without any hand-assigned labels.
                if (not warmup) and a.role_repel_coef > 0 and actor.role_selector is not None and len(team_pair_obs) > 0:
                    n_pairs = len(team_pair_obs)
                    take = min(n_pairs, 128)
                    sel = rng.choice(n_pairs, size=take, replace=False) if n_pairs > take else np.arange(n_pairs)
                    oa = torch.as_tensor(np.asarray([team_pair_obs[int(i)][0] for i in sel]), dtype=torch.float32)
                    ob = torch.as_tensor(np.asarray([team_pair_obs[int(i)][1] for i in sel]), dtype=torch.float32)
                    pa = actor.role_probs_from_obs(oa, max_entities=7)
                    pb = actor.role_probs_from_obs(ob, max_entities=7)
                    assert pa is not None and pb is not None
                    # Minimize expected dot product p_a . p_b (0 when orthogonal, 0.5 at uniform, 1.0 when identical)
                    # plus conditional entropy sharpness and marginal balance.
                    dot_loss = (pa * pb).sum(dim=-1).mean()
                    p_both = torch.cat([pa, pb], dim=0).clamp_min(1e-6)
                    m_p = p_both.mean(dim=0).clamp_min(1e-6)
                    m_ent = -(m_p * m_p.log()).sum()
                    c_ent = -(p_both * p_both.log()).sum(dim=-1).mean()
                    repel_loss = a.role_repel_coef * (dot_loss + 0.5 * c_ent - 0.5 * m_ent)
                    if repel_loss.requires_grad:
                        opt_actor.zero_grad()
                        repel_loss.backward()
                        torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                        opt_actor.step()

            update += 1
            if (not warmup) and a.pool_update_every > 0 and update % a.pool_update_every == 0:
                pool.add(actor.state_dict(), label=f"upd-{update}")
            if a.save_every > 0 and update % a.save_every == 0:
                save_shared_policy(actor, out / f"ckpt-upd-{update}" / "policy.pt", ego_centric=ego_centric)

            elapsed = time.time() - t_start
            acts_arr = np.asarray(all_acts_log) if all_acts_log else np.zeros((1, 8))
            tac = {
                "bck": round(float((acts_arr[:, 1] == 2).mean()), 3),
                "strf": round(float((acts_arr[:, 2] != 0).mean()), 3),
                "atk": round(float((acts_arr[:, 3] == 1).mean()), 3),
                "shld": round(float((acts_arr[:, 4] == 1).mean()), 3),
                "jmp": round(float((acts_arr[:, 5] == 1).mean()), 3),
                "spr": round(float((acts_arr[:, 6] == 1).mean()), 3),
                "use": round(float((acts_arr[:, 7] == 1).mean()), 3),
            }
            if role_probs_log:
                rp_arr = np.clip(np.asarray(role_probs_log, dtype=np.float32), 1e-6, 1.0)
                role_mean = [round(float(x), 3) for x in rp_arr.mean(axis=0)]
                role_cond_ent = round(float(-(rp_arr * np.log(rp_arr)).sum(axis=-1).mean()), 3)
            else:
                role_mean = []
                role_cond_ent = 0.0
            role_sep = round(float(np.mean(role_sep_log)), 3) if role_sep_log else 0.0
            mean_ret = round(float(ret_cat.mean()), 2)
            mode = "warmup" if warmup else "train"
            haz_drop_rate = round(haz_ep_drops / max(haz_ep_total, 1), 3) if haz_ep_total > 0 else 0.0
            haz_water_rate = round(haz_water_steps / max(haz_steps_total, 1), 3) if haz_steps_total > 0 else 0.0
            sblk_rate = round(tot_sblk_steps / max(tot_a_steps, 1), 3) if tot_a_steps > 0 else 0.0
            rec = {
                "update": update, "mode": mode, "total_env_steps": total_env_steps,
                "agent_samples": int(len(ret_cat)), "mean_ret": mean_ret,
                "ep_w": ep_wins, "ep_l": ep_losses, "ep_d": ep_draws,
                "tactics": tac, "role_mean": role_mean,
                "role_cond_ent": role_cond_ent, "role_sep": role_sep,
                "hazard": {
                    "ep": haz_ep_total, "drop_rate": haz_drop_rate,
                    "water_rate": haz_water_rate, "shield_blk": sblk_rate,
                },
                "pool": len(pool), "sps": round(total_env_steps / max(elapsed, 1e-6), 2),
            }
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            print(
                f"update {update} ({mode}) env_steps {total_env_steps} samples {len(ret_cat)} "
                f"ret {mean_ret:.1f} ep {ep_wins}W/{ep_losses}L/{ep_draws}D "
                f"bck={tac['bck']:.2f} shld={tac['shld']:.2f} spr={tac['spr']:.2f} jmp={tac['jmp']:.2f} strf={tac['strf']:.2f} use={tac['use']:.2f} "
                f"haz_drop={haz_drop_rate:.2f} water={haz_water_rate:.2f} sblk={sblk_rate:.2f} "
                f"roles={role_mean} r_ent={role_cond_ent:.2f} r_sep={role_sep:.2f} pool {len(pool)} sps {rec['sps']}",
                flush=True,
            )

        save_shared_policy(actor, out / "policy.pt", ego_centric=ego_centric)
    finally:
        if executor is not None:
            executor.shutdown(wait=False)
        for env in envs:
            env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
