"""From-scratch PPO curriculum for mob combat.

Stage 0: cow, forward+attack only, autoaim
Stage 1: cow, forward+strafe+attack, autoaim
Stage 2: zombie, full 9 heads, autoaim
Stage 3: skeleton, full 9 heads, autoaim
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mc_rl.env import _validate_combat_loadout, COMBAT_FEATURE_NAMES
from mc_rl.mask import MaskedCombatEnv
from mc_rl.autoaim92 import auto_aim_92
_IDX={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

LOADOUT=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'})
STAGES={
 0:{'opponent':'cow','nvec':[3,2],'mode':'forward_attack','gate':None},
 1:{'opponent':'cow','nvec':[3,3,2],'mode':'forward_strafe_attack','gate':None},
 15:{'opponent':'cow','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':None},
 16:{'opponent':'cow','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/4},
 17:{'opponent':'cow','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/6},
 18:{'opponent':'cow','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/12},
 2:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/3},
 20:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':None},
 21:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':0.0},
 26:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/2},
 23:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/4},
 24:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/3.6},
 25:{'opponent':'zombie','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/6},
 3:{'opponent':'skeleton','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':3.141592653589793/12},
 35:{'opponent':'skeleton','nvec':[3,3,7,3,2,2,2,2,3],'mode':'full','gate':0.0},
}

class CurriculumCombatEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,stage:int,url='http://127.0.0.1:8890'):
        if stage not in STAGES: raise ValueError(stage)
        self.stage=stage;self.cfg=STAGES[stage];self.env=MaskedCombatEnv(url,task='combat',loadout=LOADOUT)
        self.observation_space=self.env.observation_space
        self.action_space=spaces.MultiDiscrete(self.cfg['nvec'])
        self._last=np.zeros(92,dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        opts={'task':'combat','opponent':self.cfg['opponent']}
        o,info=self.env.reset(seed=seed,options=opts);self._last=o;return o,info
    def _to_full(self,a):
        a=[int(x) for x in np.asarray(a).reshape(-1)]
        if self.stage==0:
            full=[a[0],0,3,1,a[1],0,0,0,0]
        elif self.stage==1:
            full=[a[0],a[1],3,1,a[2],0,0,0,0]
        else:
            full=a
        return np.asarray(full,dtype=np.int64)
    def step(self,action):
        full=self._to_full(action)
        gate=self.cfg.get('gate')
        yaw_err=abs(float(self._last[_IDX['yawError']])*3.141592653589793) if 'yawError' in _IDX else 0.0
        if gate is None or yaw_err <= gate:
            full=auto_aim_92(self._last,full)
        o,r,term,trunc,info=self.env.step(full);self._last=o
        return o,r,term,trunc,info
    def close(self):return self.env.close()
