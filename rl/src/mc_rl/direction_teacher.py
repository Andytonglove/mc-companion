"""Discrete direction teacher for native 92-d combat obs (no target head)."""
from __future__ import annotations
import numpy as np
from mc_rl.env import COMBAT_FEATURE_NAMES
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

def _yaw_head(e):
    if e>0.25:return 6
    if e>0.08:return 5
    if e>0.02:return 4
    if e<-0.25:return 0
    if e<-0.08:return 1
    if e<-0.02:return 2
    return 3

def _pitch_head(e):
    return 0 if e<-0.08 else (2 if e>0.08 else 1)

def direction_teacher(obs92):
    o=np.asarray(obs92,dtype=np.float32)
    yaw=float(o[I['yawError']]) if 'yawError' in I else 0.0
    pitch=float(o[I['pitchError']]) if 'pitchError' in I else 0.0
    dist=float(o[I['distance']])*16.0 if 'distance' in I else 6.0
    inrange=bool(o[I['inAttackRange']]>0.5) if 'inAttackRange' in I else dist<=3.2
    a=[0,0,_yaw_head(yaw),_pitch_head(pitch),0,0,0,0,0]
    a[0]=1 if dist>3.2 else 0
    a[4]=1 if (inrange and abs(yaw)<0.20) else 0
    return np.asarray(a,dtype=np.int64)
