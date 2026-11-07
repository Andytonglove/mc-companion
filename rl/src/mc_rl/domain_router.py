"""170-d domain router: player -> PvP policy, mob -> typed mob policy."""
from __future__ import annotations
import numpy as np
from sb3_contrib import RecurrentPPO

class DomainRouter:
    def __init__(self,pvp_path,mob_path,device='cpu'):
        self.pvp=RecurrentPPO.load(pvp_path,device=device);self.mob=RecurrentPPO.load(mob_path,device=device)
        self.pvp_state=None;self.mob_state=None
        self.pvp_start=np.ones((1,),dtype=bool);self.mob_start=np.ones((1,),dtype=bool)
    def reset(self):
        self.pvp_state=None;self.mob_state=None;self.pvp_start=np.ones((1,),dtype=bool);self.mob_start=np.ones((1,),dtype=bool)
    def act(self,obs):
        o=np.asarray(obs)
        # 170 = 92 + 64 class + 14 traits; targetOther is the player target.
        is_player=len(o)>19 and float(o[19])>0.5
        if is_player:
            a,self.pvp_state=self.pvp.predict(o,state=self.pvp_state,episode_start=self.pvp_start,deterministic=True);self.pvp_start=np.zeros((1,),dtype=bool)
        else:
            a,self.mob_state=self.mob.predict(o,state=self.mob_state,episode_start=self.mob_start,deterministic=True);self.mob_start=np.zeros((1,),dtype=bool)
        return np.asarray(a).reshape(-1)
