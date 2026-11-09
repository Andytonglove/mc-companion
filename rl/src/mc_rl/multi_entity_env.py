"""Gym env over the two-bot bridge with K entity slots + target head.

The target action is a 1-based slot; the env maps it to the entity id before
calling the bridge so the slot list and the bridge's entity table cannot drift.
The observation now carries the bot's absolute yaw and a per-slot
current-target flag, matching ``multi_entity.build_multi_obs``.

``opponent_path`` (optional) makes B an independent frozen policy.  Without
it the opponent mirrors A's action, which is only a collection/scaffold mode;
do not treat that as self-play for NvN results.
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.multi_entity import MULTI_OBS_SIZE, MULTI_ACTION_NVEC, EntityTracker, build_multi_obs, target_mask, split_multi_action
from mc_rl.selfplay_pair import PairClient

class MultiEntitySelfPlayEnv(gym.Env):
    metadata={"render_modes":[]}
    def __init__(self,port=8899,host='127.0.0.1',opponent_path:str|None=None):
        self.client=PairClient(host=host,port=port)
        self.observation_space=spaces.Box(-1,1,(MULTI_OBS_SIZE,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(MULTI_ACTION_NVEC)
        self._obs40=np.zeros(40,dtype=np.float32);self._obs_b=np.zeros(40,dtype=np.float32);self._done=False
        self.tracker=EntityTracker();self.last_damage={};self.last_kills=[]
        self._current_target_id=None
        self.opponent=None
        if opponent_path:
            from sb3_contrib import RecurrentPPO
            self.opponent=RecurrentPPO.load(opponent_path,device='cpu')
        self._opp_state=None;self._opp_start=np.ones((1,),dtype=bool)
    def _build(self):
        return build_multi_obs(
            self._obs40,
            self.client.entities,
            self_yaw=self.client.self_yaw,
            current_target_id=self._current_target_id,
        )
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obs40,self._obs_b,info=self.client.reset(seed=seed,options=options)
        self._done=False;self.tracker=EntityTracker();self.last_damage={};self.last_kills=[]
        self._current_target_id=None
        self._opp_state=None;self._opp_start=np.ones((1,),dtype=bool)
        return self._build(),info
    def step(self,action):
        if self._done: raise RuntimeError('step called after done; call reset')
        target, a9=split_multi_action(action)
        selected=None
        if target>0 and target<=len(self.client.entities):
            selected=self.client.entities[target-1].get('id')
        if self.opponent is not None:
            opp_action,self._opp_state=self.opponent.predict(
                self._obs_b,state=self._opp_state,episode_start=self._opp_start,deterministic=True)
            self._opp_start=np.zeros((1,),dtype=bool)
            a_b=np.asarray(opp_action).reshape(-1)
        else:
            a_b=a9
        self._obs40,self._obs_b,rA,rB,self._done,info=self.client.step(a9,a_b,targetA=selected)
        self._current_target_id=selected
        damages,kills,gone=self.tracker.update(self.client.entities)
        self.last_damage=damages;self.last_kills=kills
        info=dict(info or {});info['selectedTarget']=target;info['selectedEntityId']=selected
        info['entityDamage']=damages;info['entityKills']=kills;info['entityGone']=gone
        return self._build(),float(rA),self._done,False,info
    def action_masks(self):
        return target_mask(self.client.entities)

    def close(self):
        self.client.close()
