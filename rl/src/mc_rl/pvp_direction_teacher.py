"""Discrete direction teacher for 40-d PvP obs (no autoaim)."""
from __future__ import annotations
import numpy as np
from mc_rl.action_bins import pitch_head, yaw_head


def pvp_direction_teacher(obs40):
    o=np.asarray(obs40,dtype=np.float32)
    yaw=float(o[3])*np.pi
    pitch=float(o[4])*(np.pi/2)
    dist=float(o[2])*12.0
    a=[0,0,yaw_head(yaw),pitch_head(pitch),0,0,0,0,0]
    a[0]=1 if dist>3.2 else 0
    a[4]=1 if (dist<=3.2 and abs(yaw)<0.20) else 0
    return np.asarray(a,dtype=np.int64)
