"""Gym env for the multi-mob bridge (1vK): 73-d obs + target head."""
from __future__ import annotations
import json, socket
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mc_rl.multi_entity import MULTI_OBS_SIZE, MULTI_ACTION_NVEC, EntityTracker, build_multi_obs, target_mask, split_multi_action

class MultiMobClient:
    def __init__(self,host='127.0.0.1',port=8910,timeout=60.0):
        self._sock=socket.create_connection((host,port),timeout=timeout)
        self._file=self._sock.makefile('rwb',buffering=0)
        self.entities=[]
    def request(self,req):
        self._file.write((json.dumps(req)+'\n').encode())
        line=self._file.readline()
        if not line: raise RuntimeError('multi-mob bridge closed')
        r=json.loads(line)
        if 'error' in r: raise RuntimeError(r['error'])
        self.entities=list(r.get('entities',[]) or [])
        return r
    def reset(self,options=None):
        return self.request({'cmd':'reset','options':options or {}})
    def step(self,target,action):
        return self.request({'cmd':'step','target':int(target),'action':[int(x) for x in action]})
    def close(self):
        try:self.request({'cmd':'close'})
        except Exception:pass
        self._sock.close()

class MultiMobEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,host='127.0.0.1',port=8910):
        self.client=MultiMobClient(host,port)
        self.observation_space=spaces.Box(-1,1,(MULTI_OBS_SIZE,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(MULTI_ACTION_NVEC)
        self.tracker=EntityTracker();self._obs=np.zeros(73,dtype=np.float32);self._done=False
    def _build(self,raw):
        return build_multi_obs(np.asarray(raw,dtype=np.float32),self.client.entities)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        r=self.client.reset(options=options or {});self._obs=self._build(r['obs']);self._done=False;self.tracker=EntityTracker();return self._obs,r.get('info',{})
    def step(self,action):
        if self._done: raise RuntimeError('step called after done')
        target,a9=split_multi_action(action)
        r=self.client.step(target,a9);self._obs=self._build(r['obs']);self._done=bool(r['done']);info=dict(r.get('info',{}))
        damages,kills,gone=self.tracker.update(self.client.entities);info.update({'entityDamage':damages,'entityKills':kills,'entityGone':gone})
        return self._obs,float(r.get('reward',0.0)),self._done,False,info
    def action_masks(self):return target_mask(self.client.entities)
    def close(self):self.client.close()
