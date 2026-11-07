from __future__ import annotations
import numpy as np
from mc_rl.env import COMBAT_FEATURE_NAMES
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

def auto_aim_92(obs, action):
    a=np.asarray(action).reshape(-1).copy();yaw=float(obs[I['yawError']])*np.pi;pitch=float(obs[I['pitchError']])*(np.pi/2)
    y=3
    if yaw>0.25:y=6
    elif yaw>0.08:y=5
    elif yaw>0.02:y=4
    elif yaw<-0.25:y=0
    elif yaw<-0.08:y=1
    elif yaw<-0.02:y=2
    a[2]=y;a[3]=0 if pitch<-0.08 else (2 if pitch>0.08 else 1);return a
