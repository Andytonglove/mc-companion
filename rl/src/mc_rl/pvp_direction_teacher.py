"""Discrete direction teacher for 40-d PvP obs (no autoaim)."""
from __future__ import annotations
import numpy as np

def _yaw(e):
    if e>0.25:return 6
    if e>0.08:return 5
    if e>0.02:return 4
    if e<-0.25:return 0
    if e<-0.08:return 1
    if e<-0.02:return 2
    return 3
def _pitch(e):return 0 if e<-0.08 else (2 if e>0.08 else 1)

def pvp_direction_teacher(obs40):
    o=np.asarray(obs40,dtype=np.float32);yaw=float(o[3])*np.pi;pitch=float(o[4])*(np.pi/2);dist=float(o[2])*12.0
    a=[0,0,_yaw(yaw),_pitch(pitch),0,0,0,0,0]
    a[0]=1 if dist>3.2 else 0
    a[4]=1 if (dist<=3.2 and abs(yaw)<0.20) else 0
    return np.asarray(a,dtype=np.int64)
