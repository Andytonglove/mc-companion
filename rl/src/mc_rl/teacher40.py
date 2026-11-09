"""Rule teacher for the 40-dim self-play bridge observation."""
from __future__ import annotations
import numpy as np
from mc_rl.action_bins import pitch_head, yaw_head


def teacher_action40(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.float32)
    a = np.zeros(9, dtype=np.int64)
    distance = float(obs[2]) * 12.0
    yaw = float(obs[3]) * np.pi
    pitch = float(obs[4]) * (np.pi / 2)
    cooldown = float(obs[12])
    in_range = float(obs[13]) > 0.5
    hurt = float(obs[24]) > 0.005

    a[2] = yaw_head(yaw)
    a[3] = pitch_head(pitch)

    aligned = abs(yaw) < 0.16 and abs(pitch) < 0.25
    ready = cooldown > 0.90
    if hurt:
        a[5] = 1
        a[0] = 2
    elif ready and in_range and aligned:
        a[4] = 1
    else:
        a[5] = 1
        if distance > 3.4:
            a[0] = 1
        elif distance < 1.4:
            a[0] = 2
    return a
