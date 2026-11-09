"""Factorized A/B self-play over the two-bot bridge."""
from __future__ import annotations
import json, socket
from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from mc_rl.action_bins import pitch_head, yaw_head

MOVE_NONE, MOVE_FORWARD, MOVE_BACK, MOVE_LEFT, MOVE_RIGHT, MOVE_SPRINT = range(6)
COMBAT_NONE, COMBAT_ATTACK, COMBAT_SHIELD = range(3)

def factorized_to_raw(obs40: np.ndarray, act) -> np.ndarray:
    move, combat, jump = (int(x) for x in np.asarray(act).reshape(-1))
    a = np.zeros(9, dtype=np.int64)
    a[2] = yaw_head(float(obs40[3]) * np.pi)
    a[3] = pitch_head(float(obs40[4]) * (np.pi / 2))
    if move == MOVE_FORWARD: a[0] = 1
    elif move == MOVE_BACK: a[0] = 2
    elif move == MOVE_LEFT: a[1] = 1
    elif move == MOVE_RIGHT: a[1] = 2
    elif move == MOVE_SPRINT: a[0] = 1; a[7] = 1
    if combat == COMBAT_ATTACK: a[4] = 1
    elif combat == COMBAT_SHIELD: a[5] = 1
    if jump == 1: a[6] = 1
    return a

class PairClient:
    def __init__(self, host='127.0.0.1', port=8899, timeout=30.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._file = self._sock.makefile('rwb', buffering=0)
        self.entities=[]; self.entities_b=[]; self.self_yaw=0.0; self.self_yaw_b=0.0
    def request(self, req: dict[str, Any]):
        self._file.write((json.dumps(req)+'\n').encode())
        line=self._file.readline()
        if not line: raise RuntimeError('self-play bridge closed')
        r=json.loads(line)
        if 'error' in r: raise RuntimeError(r['error'])
        return r
    def reset(self, *, seed=None, options=None):
        req={'cmd':'reset'}
        options=options or {}
        if options.get('opponent') is not None: req['opponent']=int(options['opponent'])
        if options.get('max_steps') is not None: req['max_steps']=int(options['max_steps'])
        r=self.request(req)
        self.entities=list(r.get('entities',[]) or []); self.entities_b=list(r.get('entitiesB',[]) or [])
        self.self_yaw=float(r.get('selfYaw',0.0) or 0.0); self.self_yaw_b=float(r.get('selfYawB',0.0) or 0.0)
        return np.asarray(r['obs'],dtype=np.float32), np.asarray(r.get('obsB',r['obs']),dtype=np.float32), r.get('info',{})
    def step(self,aA,aB,targetA=None,targetB=None):
        req={'cmd':'step','action':[int(x) for x in aA],'actionB':[int(x) for x in aB]}
        if targetA is not None: req['targetA']=int(targetA)
        if targetB is not None: req['targetB']=int(targetB)
        r=self.request(req)
        self.entities=list(r.get('entities',[]) or []); self.entities_b=list(r.get('entitiesB',[]) or [])
        self.self_yaw=float(r.get('selfYaw',0.0) or 0.0); self.self_yaw_b=float(r.get('selfYawB',0.0) or 0.0)
        return (np.asarray(r['obs'],dtype=np.float32),np.asarray(r.get('obsB',r['obs']),dtype=np.float32),
                float(r['reward']),float(r.get('rewardB',0.0)),bool(r['done']),r.get('info',{}))
    def close(self):
        try: self.request({'cmd':'close'})
        except Exception: pass
        self._sock.close()

class FactorizedRoleEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self, role: str, port=8899, opponent_path: str|None=None):
        self.role=role.upper(); self.client=PairClient(port=port)
        self.opponent=PPO.load(opponent_path,device='cpu') if opponent_path else None
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete([6,3,2])
        self._obsA=np.zeros(40,dtype=np.float32); self._obsB=np.zeros(40,dtype=np.float32)
        self._done=False
    def _obs(self): return self._obsB if self.role=='B' else self._obsA
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obsA,self._obsB,info=self.client.reset(seed=seed,options=options)
        self._done=False
        return self._obs(),info
    def step(self,action):
        if self._done: raise RuntimeError('step after done; reset')
        a_cur=factorized_to_raw(self._obs(), action)
        opp_obs=self._obsA if self.role=='B' else self._obsB
        opp_action,_=self.opponent.predict(opp_obs,deterministic=True)
        a_opp=factorized_to_raw(opp_obs, opp_action)
        if self.role=='A': aA,aB=a_cur,a_opp
        else: aA,aB=a_opp,a_cur
        self._obsA,self._obsB,rA,rB,done,info=self.client.step(aA,aB)
        self._done=bool(done)
        r=rA if self.role=='A' else rB
        return self._obs(),float(r),self._done,False,info
    def close(self): self.client.close()

class RawRoleEnv(gym.Env):
    """Role env with the original 9-head action space (for DAgger-initialized PPO)."""
    def __init__(self, role: str, port=8899, opponent_path: str|None=None):
        from mc_rl.env import ACTION_NVEC_COMBAT
        self.role=role.upper(); self.client=PairClient(port=port)
        self.opponent=PPO.load(opponent_path,device='cpu') if opponent_path else None
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
        self._obsA=np.zeros(40,dtype=np.float32);self._obsB=np.zeros(40,dtype=np.float32);self._done=False
    def _obs(self): return self._obsB if self.role=='B' else self._obsA
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._obsA,self._obsB,info=self.client.reset(seed=seed,options=options)
        self._done=False;return self._obs(),info
    def step(self,action):
        if self._done: raise RuntimeError('step after done; reset')
        opp,_=self.opponent.predict(self._obsA if self.role=='B' else self._obsB,deterministic=True)
        if self.role=='A': aA,aB=action,opp
        else: aA,aB=opp,action
        self._obsA,self._obsB,rA,rB,done,info=self.client.step(aA,aB)
        self._done=bool(done);return self._obs(),float(rA if self.role=='A' else rB),self._done,False,info
    def close(self): self.client.close()
