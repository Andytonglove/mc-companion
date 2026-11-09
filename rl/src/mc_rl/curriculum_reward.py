"""Curriculum reward: discourage no-attack timeout, reward hit/kill, no distance shaping."""
from __future__ import annotations
import gymnasium as gym
from mc_rl.aligned_reward import aligned_reward

class CurriculumRewardEnv(gym.Env):
    def __init__(self, env, enemy_max=20.0):
        self.env=env; self.observation_space=env.observation_space; self.action_space=env.action_space; self.enemy_max=enemy_max
    def reset(self,*a,**k): return self.env.reset(*a,**k)
    def step(self,action):
        o,r,term,trunc,info=self.env.step(action)
        c=info.get('rewardComponents') or {}
        dealt=float(c.get('targetDamage',0) or 0)/0.5
        taken=(float(c.get('selfDamage',0) or 0)/-0.8) if c.get('selfDamage') else 0.0
        win=bool(info.get('killConfirmed') or info.get('reason')=='kill')
        death=bool(info.get('death') or info.get('reason')=='death')
        timeout=bool(info.get('reason') in ('timeout','target-lost'))
        # base HP/terminal; no distance shaping; stronger timeout makes no-attack worse.
        r=aligned_reward(dealt=dealt,taken=taken,win=win,loss=death,timeout=timeout,self_max=20.0,enemy_max=self.enemy_max)
        if timeout: r -= 1.0
        if death: r -= 1.0
        if info.get('invalidAttack'): r -= 0.01
        return o,r,term,trunc,info
    def close(self): return self.env.close()
