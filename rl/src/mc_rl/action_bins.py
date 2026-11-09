"""Canonical discrete look-action bins for the 9-head combat action.

The combat action (``ACTION_NVEC_COMBAT``) uses a *centred* yaw/pitch layout::

    yaw   head 0..6 -> [-15, -5, -1, 0, +1, +5, +15] degrees  (neutral = 3)
    pitch head 0..2 -> [-10, 0, +10] degrees                 (neutral = 1)

The legacy 6/8-head duel/navigation action keeps the layout from
``AGENT_REPRODUCTION_SPEC.md`` §10.4 (zero at index 0)::

    yaw   head 0..4 -> [0, -15, -5, +5, +15] degrees
    pitch head 0..2 -> [0, -10, +10] degrees

The executor (``executor/src/rl/actionSpace.ts``) and the JS bridges
(``tools/action-bins.mjs``) hold the same tables.  Keep all three in sync.
"""

from __future__ import annotations

import math

YAW_OPTIONS_DEG = (-15.0, -5.0, -1.0, 0.0, 1.0, 5.0, 15.0)
PITCH_OPTIONS_DEG = (-10.0, 0.0, 10.0)
YAW_OPTIONS_RAD = tuple(math.radians(value) for value in YAW_OPTIONS_DEG)
PITCH_OPTIONS_RAD = tuple(math.radians(value) for value in PITCH_OPTIONS_DEG)
NEUTRAL_YAW_HEAD = 3
NEUTRAL_PITCH_HEAD = 1

# Prevent single-degree chatter when the target is already almost centred.
YAW_DEADBAND_RAD = 0.005
PITCH_DEADBAND_RAD = 0.005


def quantize_head(error_rad: float, options_rad: tuple[float, ...]) -> int:
    """Return the head whose delta is closest to ``error_rad``."""
    return min(range(len(options_rad)), key=lambda index: abs(error_rad - options_rad[index]))


def yaw_head(error_rad: float, *, deadband: float = YAW_DEADBAND_RAD) -> int:
    if abs(error_rad) <= deadband:
        return NEUTRAL_YAW_HEAD
    return quantize_head(error_rad, YAW_OPTIONS_RAD)


def pitch_head(error_rad: float, *, deadband: float = PITCH_DEADBAND_RAD) -> int:
    if abs(error_rad) <= deadband:
        return NEUTRAL_PITCH_HEAD
    return quantize_head(error_rad, PITCH_OPTIONS_RAD)
