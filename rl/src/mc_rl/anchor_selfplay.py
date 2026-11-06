"""Candidate RPPO (A) vs frozen DAgger anchor (B) over multiple arenas."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from mc_rl.selfplay_pair import PairClient
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.multiarena_selfplay import auto_aim

class AnchorRoleEnv(gym.Env):
    def __init__(self, port: int, anchor_path: str):
        self.client=PairClient(port=port); self.anchor=PPO.load(anchor_path,device='cpu')
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
        self._obsA=np.zeros(40,dtype=np.float32);self._obsB=np.zeros(40,dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obsA,self._obsB,info=self.client.reset(seed=seed,options=options)
        return self._obsA,info
    def step(self,action):
        aA=auto_aim(self._obsA,action)
        aB=np.asarray(self.anchor.predict(self._obsB,deterministic=True)[0]).reshape(-1)
        self._obsA,self._obsB,rA,rB,done,info=self.client.step(aA,aB)
        return self._obsA,float(rA),bool(done),False,info
    def close(self): self.client.close()
