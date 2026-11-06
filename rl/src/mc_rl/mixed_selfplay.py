"""Candidate RPPO vs a mixed opponent pool, sampled per episode."""
from __future__ import annotations
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from mc_rl.selfplay_pair import PairClient
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.multiarena_selfplay import auto_aim
from mc_rl.teacher40 import teacher_action40

class PPOpp:
    def __init__(self,path): self.m=PPO.load(path,device='cpu');self.name=path
    def reset(self,seed=None): pass
    def act(self,o): return np.asarray(self.m.predict(o,deterministic=True)[0]).reshape(-1)
class RPPOpp:
    def __init__(self,path): self.m=RecurrentPPO.load(path,device='cpu');self.name=path;self.reset()
    def reset(self,seed=None): self.st=None;self.start=np.ones((1,),dtype=bool)
    def act(self,o):
        a,self.st=self.m.predict(o,state=self.st,episode_start=self.start,deterministic=True);self.start=np.zeros((1,),dtype=bool);return auto_aim(o,a)
class TeacherOpp:
    def __init__(self): self.name='teacher'
    def reset(self,seed=None): pass
    def act(self,o): return teacher_action40(o)

class KiteTeacherOpp:
    """Rule-based retreat/shield teacher: forces candidates to chase and respect spacing."""
    def __init__(self): self.name='kite_teacher'
    def reset(self,seed=None): pass
    def act(self,o):
        a=teacher_action40(o)
        dist=float(o[2])*12.0; cooldown=float(o[12]); hurt=float(o[24])>0.005; opp_swing=float(o[28])
        if hurt or (opp_swing < 0.25 and dist < 3.2):
            a[4]=0; a[5]=1; a[0]=2
        elif not (cooldown > 0.90 and dist <= 3.0):
            a[5]=1
            if dist < 2.2: a[0]=2
            elif dist > 3.4: a[0]=1
        return a

class MixedOpponentEnv(gym.Env):
    def __init__(self,port:int,opponents,seed=0,shape:bool=False):
        self.shape=shape
        self.client=PairClient(port=port);self.opponents=opponents;self.rng=np.random.RandomState(seed)
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
        self._obsA=np.zeros(40,dtype=np.float32);self._obsB=np.zeros(40,dtype=np.float32);self.opp=None
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.opp=self.opponents[self.rng.randint(len(self.opponents))];self.opp.reset(seed)
        self._obsA,self._obsB,info=self.client.reset(seed=seed,options=options)
        return self._obsA,info
    def step(self,action):
        aA=auto_aim(self._obsA,action);aB=self.opp.act(self._obsB)
        self._obsA,self._obsB,rA,rB,done,info=self.client.step(aA,aB)
        r=float(rA)
        if self.shape:
            db=float(info.get('distBefore',0) or 0); da=float(info.get('distance',0) or 0)
            r += 0.5*float(info.get('dmgOpp',0) or 0) + 0.1*max(-1.0,min(1.0,db-da)) - 0.005
        return self._obsA,r,bool(done),False,info
    def close(self): self.client.close()
