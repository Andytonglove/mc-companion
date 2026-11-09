"""A/B dual RPPO self-play over multiple arena bridges."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from mc_rl.selfplay_pair import PairClient
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.action_bins import pitch_head, yaw_head

def auto_aim(obs, action):
    a=np.asarray(action).reshape(-1).copy()
    a[2]=yaw_head(float(obs[3])*np.pi)
    a[3]=pitch_head(float(obs[4])*(np.pi/2))
    return a

class RPPORoleEnv(gym.Env):
    def __init__(self, role: str, port: int, opponent_path: str, auto_aim_enabled: bool=True):
        self.role=role.upper(); self.client=PairClient(port=port); self.auto_aim_enabled=auto_aim_enabled
        self.opponent=RecurrentPPO.load(opponent_path,device='cpu')
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
        self._obsA=np.zeros(40,dtype=np.float32);self._obsB=np.zeros(40,dtype=np.float32)
        self.opp_state=None;self.opp_start=np.ones((1,),dtype=bool);self._done=False
    def _obs(self): return self._obsB if self.role=='B' else self._obsA
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obsA,self._obsB,info=self.client.reset(seed=seed,options=options)
        self.opp_state=None;self.opp_start=np.ones((1,),dtype=bool);self._done=False
        return self._obs(),info
    def step(self,action):
        if self._done: raise RuntimeError('step after done')
        opp_obs=self._obsA if self.role=='B' else self._obsB
        opp_action,self.opp_state=self.opponent.predict(opp_obs,state=self.opp_state,episode_start=self.opp_start,deterministic=True)
        self.opp_start=np.zeros((1,),dtype=bool)
        opp_action=np.asarray(opp_action).reshape(-1)
        if self.auto_aim_enabled:
            action=auto_aim(self._obsA if self.role=='A' else self._obsB,action)
            opp_action=auto_aim(self._obsB if self.role=='A' else self._obsA,opp_action)
        if self.role=='A': aA,aB=action,opp_action
        else: aA,aB=opp_action,action
        self._obsA,self._obsB,rA,rB,done,info=self.client.step(aA,aB)
        self._done=bool(done)
        return self._obs(),float(rA if self.role=='A' else rB),self._done,False,info
    def close(self): self.client.close()
