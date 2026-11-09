"""Rule-based oracle target selection for multi-mob experiments."""
from __future__ import annotations

import math
import numpy as np

from mc_rl.action_bins import NEUTRAL_PITCH_HEAD, NEUTRAL_YAW_HEAD, pitch_head, yaw_head

# Weighted "best enemy" score: low HP, in range, threatening, close.
W_HP = 1.5
W_RANGE = 1.0
W_THREAT = 0.5
W_DIST = 0.3


def entity_score(entity: dict) -> float:
    if entity.get('isAlly'):
        return float('-inf')
    health = entity.get('health')
    if health is not None and float(health) <= 0:
        return float('-inf')
    hp = 20.0 if health is None else float(health)
    distance = float(entity.get('distance', 16.0))
    in_range = 1.0 if distance <= 3.2 and abs(float(entity.get('dy', 0.0))) <= 2.0 else 0.0
    threat = float(entity.get('threat', 0.0))
    return W_HP * (1.0 - hp / 20.0) + W_RANGE * in_range + W_THREAT * threat + W_DIST * (1.0 - min(distance, 16.0) / 16.0)


def oracle_slot(entities) -> int:
    """1-based slot of the best enemy, or 0 when no valid enemy exists."""
    best_slot = 0
    best_score = float('-inf')
    for index, entity in enumerate(list(entities or [])[:5]):
        score = entity_score(entity)
        if score > best_score:
            best_score = score
            best_slot = index + 1
    return best_slot


def oracle_action(entities, *, lock: bool) -> np.ndarray:
    """Teacher action for TargetLockEnv (8 heads) or MicroLockEnv (10 heads)."""
    slot = oracle_slot(entities)
    if slot <= 0:
        if lock:
            return np.asarray([0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64)
        return np.asarray([0, 0, 0, NEUTRAL_YAW_HEAD, NEUTRAL_PITCH_HEAD, 0, 0, 0, 0, 0], dtype=np.int64)
    entity = list(entities)[slot - 1]
    distance = float(entity.get('distance', 6.0))
    bearing = float(entity.get('bearing', 0.0))
    in_range = distance <= 3.2 and abs(float(entity.get('dy', 0.0))) <= 2.0
    # Full lock (A) faces the target automatically, so in-range is enough;
    # micro-lock (B) still needs the current bearing inside the hit cone.
    attack = 1 if (in_range and (lock or abs(bearing) < 0.22)) else 0
    shield = 1 if (distance < 2.0 and not attack) else 0
    forward = 1 if distance > 2.4 else (2 if distance < 1.4 else 0)
    if lock:
        return np.asarray([slot, forward, 0, attack, shield, 0, 0, 0], dtype=np.int64)
    return np.asarray([
        slot, forward, 0,
        yaw_head(bearing), pitch_head(0.0),
        attack, shield, 0, 0, 0,
    ], dtype=np.int64)
