"""Gym env over the two-bot bridge with K entity slots + target head."""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.multi_entity import MULTI_OBS_SIZE, MULTI_ACTION_NVEC, EntityTracker, build_multi_obs, target_mask, split_multi_action
from mc_rl.selfplay_pair import PairClient

class MultiEntitySelfPlayEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,port=8899,host='127.0.0.1'):
        self.client=PairClient(host=host,port=port)
        self.observation_space=spaces.Box(-1,1,(MULTI_OBS_SIZE,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(MULTI_ACTION_NVEC)
        self._obs40=np.zeros(40,dtype=np.float32);self._obs_b=np.zeros(40,dtype=np.float32);self._done=False
        self.tracker=EntityTracker();self.last_damage={};self.last_kills=[]
    def _build(self):
        return build_multi_obs(self._obs40,self.client.entities)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obs40,self._obs_b,info=self.client.reset(seed=seed,options=options)
        self._done=False;self.tracker=EntityTracker();self.last_damage={};self.last_kills=[]
        return self._build(),info
    def step(self,action):
        if self._done: raise RuntimeError('step after done; call reset')
        target, a9=split_multi_action(action)
        selected=None
        if target>0 and target<=len(self.client.entities):
            selected=self.client.entities[target-1].get('id')
        # targetA carries the explicit entity id; the bridge falls back to the default opponent if absent.
        self._obs40,self._obs_b,rA,rB,self._done,info=self.client.step(a9,a9,targetA=selected)
        damages,kills,gone=self.tracker.update(self.client.entities)
        self.last_damage=damages;self.last_kills=kills
        info=dict(info or {});info['selectedTarget']=target;info['selectedEntityId']=selected
        info['entityDamage']=damages;info['entityKills']=kills;info['entityGone']=gone
        return self._build(),float(rA),self._done,False,info
    def action_masks(self):
        return target_mask(self.client.entities)

    def close(self): self.client.close()
