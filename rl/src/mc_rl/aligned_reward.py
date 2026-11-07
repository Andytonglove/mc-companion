"""Unified mob/PvP reward: normalized HP + win/loss terminal."""
from __future__ import annotations
import numpy as np
import gymnasium as gym
from mc_rl.env import COMBAT_FEATURE_NAMES
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

def aligned_reward(*, dealt=0.0, taken=0.0, win=False, loss=False, flawless=False, timeout=False, self_max=20.0, enemy_max=20.0):
    r = 0.5*float(dealt)/max(1.0,enemy_max) - 0.8*float(taken)/max(1.0,self_max) - 0.01
    if win: r += 3.0
    if loss: r -= 3.0
    if flawless: r += 2.0
    if timeout: r -= 0.5
    return float(r)

class AlignedMobEnv(gym.Env):
    """Wrap MaskedCombatEnv and replace its reward with the unified reward."""
    def __init__(self, env): self.env=env; self.observation_space=env.observation_space; self.action_space=env.action_space
    def reset(self,*a,**k): return self.env.reset(*a,**k)
    def step(self,action):
        o,r,term,trunc,info=self.env.step(action)
        c=info.get('rewardComponents',{}) or {}
        dealt=float(c.get('targetDamage',0) or 0)/0.5
        taken=float(c.get('selfDamage',0) or 0)/(-0.8) if c.get('selfDamage') else 0.0
        win=bool(info.get('killConfirmed') or info.get('reason')=='kill')
        loss=bool(info.get('death') or info.get('reason')=='death')
        timeout=bool(info.get('reason') in ('timeout','target-lost'))
        flawless=win and float(info.get('selfHealth',0) or 0)>=19.99
        return o,aligned_reward(dealt=dealt,taken=taken,win=win,loss=loss,flawless=flawless,timeout=timeout),term,trunc,info
    def close(self): return self.env.close()

class AlignedPvPEnv(gym.Env):
    def __init__(self, env): self.env=env; self.observation_space=env.observation_space; self.action_space=env.action_space
    def reset(self,*a,**k): return self.env.reset(*a,**k)
    def step(self,action):
        o,r,term,trunc,info=self.env.step(action)
        dealt=float(info.get('dmgOpp',0) or 0); taken=float(info.get('dmgSelf',0) or 0)
        win=bool(info.get('bDied')); loss=bool(info.get('aDied'))
        return o,aligned_reward(dealt=dealt,taken=taken,win=win,loss=loss,timeout=bool(info.get('timeout'))),term,trunc,info
    def close(self): return self.env.close()
