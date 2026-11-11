"""Gym env for the multi-mob bridge (1vK): 40-d bridge obs + K entity slots + target head.

The bridge now speaks entity ids (``targetId``) and returns the bot's absolute
yaw, so a target slot always maps to a concrete entity regardless of RCON
refresh order.  The observation follows the shared 102-d contract
(``multi_entity.py``): self yaw + per-slot bearing/range/visibility/current
target/health.
"""
from __future__ import annotations
import json, socket, time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mc_rl.multi_entity import MULTI_OBS_SIZE, MULTI_ACTION_NVEC, EntityTracker, build_multi_obs, target_mask, split_multi_action

class MultiMobClient:
    def __init__(self,host='127.0.0.1',port=8910,timeout=60.0):
        self._sock=socket.create_connection((host,port),timeout=timeout)
        self._sock.settimeout(60)
        self._file=self._sock.makefile('rwb',buffering=0)
        self.entities=[];self.self_yaw=0.0
    def request(self,req):
        try:
            self._file.write((json.dumps(req)+'\n').encode())
            line=self._file.readline()
        except (TimeoutError, socket.timeout) as exc:
            raise RuntimeError('multi-mob bridge timeout') from exc
        if not line: raise RuntimeError('multi-mob bridge closed')
        r=json.loads(line)
        if 'error' in r: raise RuntimeError(r['error'])
        self.entities=list(r.get('entities',[]) or [])
        self.self_yaw=float(r.get('selfYaw',0.0) or 0.0)
        return r
    def reset(self,options=None):
        return self.request({'cmd':'reset','options':options or {}})
    def step(self,target_id,action):
        return self.request({'cmd':'step','targetId':target_id,'action':[int(x) for x in action]})
    def close(self):
        try:self.request({'cmd':'close'})
        except Exception:pass
        self._sock.close()

class MultiMobEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,host='127.0.0.1',port=8910,assist='full'):
        self.client=MultiMobClient(host=host,port=port)
        self.assist = 'full' if assist is True else ('none' if assist is False else str(assist))
        self.observation_space=spaces.Box(-1,1,(MULTI_OBS_SIZE,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(MULTI_ACTION_NVEC)
        self.tracker=EntityTracker();self._obs=np.zeros(MULTI_OBS_SIZE,dtype=np.float32)
        self._done=False;self._current_target_id=None;self.last_targets=[]
    def _build(self,raw):
        return build_multi_obs(
            np.asarray(raw,dtype=np.float32),
            self.client.entities,
            self_yaw=self.client.self_yaw,
            current_target_id=self._current_target_id,
        )
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self._current_target_id=None
        opts=dict(options or {})
        opts.setdefault('assist',self.assist)
        last=None
        for attempt in range(3):
            try:
                r=self.client.reset(options=opts);break
            except RuntimeError as exc:
                last=exc
                msg=str(exc)
                if 'spawn/health failed' not in msg and 'entity id missing' not in msg:
                    raise
                time.sleep(0.5 + attempt * 0.5)
        else:
            raise last
        self._done=False
        self.tracker=EntityTracker()
        self.last_targets=list((r.get('info') or {}).get('targets',[]) or [])
        self._obs=self._build(r['obs'])
        return self._obs,r.get('info',{})
    def step(self,action):
        if self._done: raise RuntimeError('step called after done')
        target,a9=split_multi_action(action)
        selected=None;target_masked=False
        if 0 < target <= len(self.client.entities):
            entity=self.client.entities[target-1]
            health=entity.get('health')
            if entity.get('isAlly') or (health is not None and float(health) <= 0):
                target_masked=True
            else:
                selected=entity.get('id')
        r=self.client.step(selected,a9);self._done=bool(r['done'])
        self._current_target_id=selected
        self._obs=self._build(r['obs'])
        info=dict(r.get('info',{}) or {})
        self.last_targets=list(info.get('targets',[]) or [])
        damages,kills,gone=self.tracker.update(self.client.entities)
        info.update({'entityDamage':damages,'entityKills':kills,'entityGone':gone,
                     'selectedTarget':target,'selectedEntityId':selected,'targetMasked':target_masked})
        return self._obs,float(r.get('reward',0.0)),self._done,False,info
    def action_masks(self):return target_mask(self.client.entities)
    def close(self):self.client.close()
