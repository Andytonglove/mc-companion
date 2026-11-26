"""Multi-entity observation contract for mc-rl-v3 (single action head + target slots).

The combat bridge exposes an explicit target head over ``K_ENTITIES`` slots.
Each slot carries a relative bearing (sin/cos), range/visibility/current-target
flags and combat features, so the target head does not have to infer "which
way is that entity" from world-frame dx/dz alone.

The self block keeps absolute ``self_yaw`` because slot bearings are only
meaningful together with the agent's own heading.  The 40-dim bridge obs uses
the centred 9-head look layout (see ``mc_rl.action_bins``).
"""
from __future__ import annotations

import math
import numpy as np

K_ENTITIES = 4
SLOT_FEATURES = [
    "present", "isPlayer", "isAlly", "isTarget",
    "typeZombie", "typeSkeleton", "typeCreeper", "typeOther",
    "distance", "dx", "dz", "dy", "bearingSin", "bearingCos",
    "vx", "vz", "vy", "height", "health",
    "inAttackRange", "visible", "isCurrentTarget", "threat",
]
SLOT_SIZE = len(SLOT_FEATURES)
SELF_FEATURES = ["health", "x", "z", "self_yaw", "yaw_error", "attack_cooldown", "on_ground"]
SELF_SIZE = len(SELF_FEATURES)
TEAM_FEATURES = ["enemies", "allies", "target_present"]
TEAM_SIZE = len(TEAM_FEATURES)
MULTI_OBS_SIZE = SELF_SIZE + K_ENTITIES * SLOT_SIZE + TEAM_SIZE

# Keep in sync with tools/combat-rules.mjs and executor/src/rl/controller.ts.
ATTACK_RANGE = 3.2
ATTACK_VERTICAL_TOLERANCE = 2.0


def _clip(x):
    return float(np.clip(x, -1.0, 1.0))


def _type_flags(name: str):
    n = str(name).lower()
    return [
        1.0 if "zombie" in n else 0.0,
        1.0 if "skeleton" in n else 0.0,
        1.0 if "creeper" in n else 0.0,
        1.0 if not any(k in n for k in ("zombie", "skeleton", "creeper")) else 0.0,
    ]


def wrap_pi(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


def rotate_to_ego(dx: float, dz: float, self_yaw: float) -> tuple[float, float]:
    """Rotate world-frame (dx, dz) into the agent's ego frame (forward, right).

    Matches the Mineflayer yaw convention used in ``tools/nvn-bridge.mjs``:
    ``forward = (-sin(yaw), -cos(yaw))``, ``right = (cos(yaw), -sin(yaw))``.
    Invariant under arbitrary arena rotations and 180-degree side swaps.
    """
    s = math.sin(float(self_yaw))
    c = math.cos(float(self_yaw))
    fwd = -dx * s - dz * c
    right = dx * c - dz * s
    return fwd, right


def slot_features(
    entity: dict,
    is_ally: bool = False,
    *,
    self_yaw: float = 0.0,
    current_target_id=None,
    ego_centric: bool = False,
) -> np.ndarray:
    # An explicit absent slot (dead/empty) is encoded exactly like a slot the
    # caller simply did not pass: an all-zero row.  The N-bot bridge keeps four
    # fixed slots and marks missing bots with ``present: false``.
    if not bool(entity.get("present", True)):
        return np.zeros(SLOT_SIZE, dtype=np.float32)
    d = float(entity.get("distance", 16.0))
    dx = float(entity.get("dx", 0.0))
    dz = float(entity.get("dz", 0.0))
    dy = float(entity.get("dy", 0.0))
    vx = float(entity.get("vx", 0.0))
    vz = float(entity.get("vz", 0.0))
    h = entity.get("health")
    bearing = entity.get("bearing")
    if bearing is None:
        bearing = wrap_pi(math.atan2(-dx, -dz) - float(self_yaw))
    bearing = float(bearing)
    if ego_centric:
        feat_x, feat_z = rotate_to_ego(dx, dz, self_yaw)
        feat_vx, feat_vz = rotate_to_ego(vx, vz, self_yaw)
    else:
        feat_x, feat_z = dx, dz
        feat_vx, feat_vz = vx, vz
    in_range = 1.0 if (d <= ATTACK_RANGE and abs(dy) <= ATTACK_VERTICAL_TOLERANCE) else 0.0
    visible = entity.get("visible", 1.0)
    visible = 1.0 if bool(visible) else 0.0
    is_current = 1.0 if (current_target_id is not None and entity.get("id") == current_target_id) else 0.0
    threat = float(entity.get("threat", 0.0))
    return np.asarray([
        1.0,
        1.0 if entity.get("isPlayer") else 0.0,
        1.0 if is_ally else 0.0,
        1.0 if entity.get("isTarget", True) else 0.0,
        *_type_flags(entity.get("kind") or entity.get("name", "")),
        _clip(d / 16.0), _clip(feat_x / 16.0), _clip(feat_z / 16.0), _clip(dy / 4.0),
        _clip(math.sin(bearing)), _clip(math.cos(bearing)),
        _clip(feat_vx / 0.6),
        _clip(feat_vz / 0.6),
        _clip(float(entity.get("vy", 0.0)) / 0.6),
        _clip(float(entity.get("height", 1.8)) / 3.0),
        _clip((float(h) / 20.0) if h is not None else 0.0),
        in_range, visible, is_current, _clip(threat),
    ], dtype=np.float32)


def build_multi_obs(
    obs40,
    entities,
    *,
    max_entities=K_ENTITIES,
    allies=(),
    self_yaw=None,
    current_target_id=None,
    ego_centric: bool = False,
):
    o = np.asarray(obs40, dtype=np.float32)
    yaw = float(self_yaw) if self_yaw is not None else 0.0
    if ego_centric:
        # Replace world-frame (x, z, self_yaw) with rotation- and side-invariant
        # arena features: wall clearance (o[7]), radial distance from centre,
        # and remaining time ratio (o[23]).
        local_x = float(o[5]) if len(o) > 5 else 0.0
        local_z = float(o[6]) if len(o) > 6 else 0.0
        wall_dist = float(o[7]) if len(o) > 7 else 0.0
        radial = math.hypot(local_x, local_z)
        time_left = float(o[23]) if len(o) > 23 else 0.0
        self_block = np.asarray([
            _clip(float(o[0]) if len(o) > 0 else 0.0),
            _clip(wall_dist),
            _clip(radial),
            _clip(time_left),
            _clip(float(o[3]) if len(o) > 3 else 0.0),
            _clip(float(o[12]) if len(o) > 12 else 0.0),
            _clip(float(o[8]) if len(o) > 8 else 0.0),
        ], dtype=np.float32)
    else:
        self_block = np.asarray([
            _clip(float(o[0]) if len(o) > 0 else 0.0),
            _clip(float(o[5]) if len(o) > 5 else 0.0),
            _clip(float(o[6]) if len(o) > 6 else 0.0),
            _clip(yaw / math.pi),
            _clip(float(o[3]) if len(o) > 3 else 0.0),
            _clip(float(o[12]) if len(o) > 12 else 0.0),
            _clip(float(o[8]) if len(o) > 8 else 0.0),
        ], dtype=np.float32)
    ents = list(entities or [])[:max_entities]
    present = [e for e in ents if bool(e.get("present", True))]
    slots = np.zeros((max_entities, SLOT_SIZE), dtype=np.float32)
    ally_names = set(allies)
    for i, e in enumerate(ents):
        slots[i] = slot_features(
            e,
            is_ally=bool(e.get("isAlly")) or e.get("name") in ally_names,
            self_yaw=yaw,
            current_target_id=current_target_id,
            ego_centric=ego_centric,
        )
    team = np.asarray([
        len(present),
        len(allies),
        1.0 if current_target_id is not None else 0.0,
    ], dtype=np.float32)
    return np.concatenate([self_block, slots.reshape(-1), team]).astype(np.float32)


def target_mask(entities, *, max_entities=K_ENTITIES):
    """Target head mask: no-target + slots that are present, alive and not allies."""
    m = np.zeros(max_entities + 1, dtype=np.int8)
    m[0] = 1
    for i, e in enumerate(list(entities or [])[:max_entities]):
        if not bool(e.get("present", True)):
            continue
        if e.get("isAlly"):
            continue
        health = e.get("health")
        if health is not None and float(health) <= 0:
            continue
        m[i + 1] = 1
    return m


# Single shared action policy + explicit target selection head.
TARGET_NVEC = K_ENTITIES + 1
MULTI_ACTION_NVEC = (TARGET_NVEC, *__import__('mc_rl.env', fromlist=['ACTION_NVEC_COMBAT']).ACTION_NVEC_COMBAT)


def split_multi_action(action):
    a = list(np.asarray(action).reshape(-1).astype(int))
    return int(a[0]), np.asarray(a[1:], dtype=np.int64)


class EntityTracker:
    """Per-entity health/damage/kill tracking for multi-target rewards."""

    def __init__(self):
        self.last = {}
        self.seen = set()

    def update(self, entities):
        current = {}
        damages = {}
        kills = []
        for e in list(entities or []):
            eid = e.get("id")
            if eid is None:
                continue
            current[eid] = e
            h = e.get("health")
            prev_e = self.last.get(eid)
            prev = prev_e.get("health") if isinstance(prev_e, dict) else prev_e
            if isinstance(h, (int, float)) and isinstance(prev, (int, float)):
                d = max(0.0, float(prev) - float(h))
                if d > 0:
                    damages[eid] = d
            if eid in self.seen and h is not None and float(h) <= 0:
                kills.append(eid)
            self.seen.add(eid)
        gone = [eid for eid in self.seen if eid not in current and eid in self.last]
        self.last = current
        return damages, kills, gone


# ---- obs v2 per-entity equipment/special blocks (not part of the 40-d slot) ----
WEAPON_TIERS = 5   # none / wood-gold / stone / iron / diamond-netherite
ARMOR_TIERS = 4    # none / leather / iron / diamond-netherite
EQUIPMENT_SIZE = WEAPON_TIERS + ARMOR_TIERS + 3  # + shield/bow/potion
SPECIAL_SIZE = 8


def equipment_features(entity: dict) -> np.ndarray:
    """12-d equipment vector: weapon tier, armor tier, shield, bow, potion."""
    if not bool(entity.get("present", True)):
        return np.zeros(EQUIPMENT_SIZE, dtype=np.float32)
    out = np.zeros(EQUIPMENT_SIZE, dtype=np.float32)
    weapon = int(entity.get("weaponTier", 0) or 0)
    armor = int(entity.get("armorTier", 0) or 0)
    out[min(max(weapon, 0), WEAPON_TIERS - 1)] = 1.0
    out[WEAPON_TIERS + min(max(armor, 0), ARMOR_TIERS - 1)] = 1.0
    out[WEAPON_TIERS + ARMOR_TIERS] = float(bool(entity.get("shield", 0)))
    out[WEAPON_TIERS + ARMOR_TIERS + 1] = float(bool(entity.get("bow", 0)))
    out[WEAPON_TIERS + ARMOR_TIERS + 2] = float(bool(entity.get("potion", 0)))
    return out


def special_features(entity: dict) -> np.ndarray:
    """8-d special-state vector (creeper fuse, bow drawn, projectile, ...)."""
    if not bool(entity.get("present", True)):
        return np.zeros(SPECIAL_SIZE, dtype=np.float32)
    return np.asarray([
        float(bool(entity.get("creeperFuse", 0))),
        float(bool(entity.get("bowDrawn", 0))),
        float(bool(entity.get("projectileNearby", 0))),
        float(bool(entity.get("potionEffectActive", 0))),
        float(bool(entity.get("aggroOnLearner", entity.get("threat", 0)))),
        float(bool(entity.get("focusGroup", 0))),
        float(bool(entity.get("visible", 1))),
        float(entity.get("attackCooldown", 1.0) or 0.0),
    ], dtype=np.float32)
