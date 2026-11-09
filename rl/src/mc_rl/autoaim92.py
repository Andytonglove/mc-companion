from __future__ import annotations
import numpy as np
from mc_rl.env import COMBAT_FEATURE_NAMES
from mc_rl.action_bins import pitch_head, yaw_head
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

def auto_aim_92(obs, action):
    """Snap the 9-head look controls to the nearest canonical bin.

    Uses the same centred layout as the executor and the JS bridges; see
    ``mc_rl.action_bins`` for the shared table.
    """
    a=np.asarray(action).reshape(-1).copy()
    yaw=float(obs[I['yawError']])*np.pi
    pitch=float(obs[I['pitchError']])*(np.pi/2)
    a[2]=yaw_head(yaw)
    a[3]=pitch_head(pitch)
    return a
