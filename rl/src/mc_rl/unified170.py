"""170-d single shared network: typed PvP + typed mob, one head."""
from __future__ import annotations
import numpy as np
from mc_rl.typed_envs import TypedSelfPlayEnv,TypedCombatEnv
from mc_rl.env import _validate_combat_loadout

class PvP170WinHp(TypedSelfPlayEnv):
    def step(self, action):
        o,_,done,trunc,info=super().step(action)
        won=1.0 if info.get('bDied') else 0.0
        lost=1.0 if info.get('aDied') else 0.0
        r=3.0*won-3.0*lost+0.2*float(info.get('dmgOpp',0) or 0)-0.2*float(info.get('dmgSelf',0) or 0)-0.005
        return o,r,done,trunc,info

def make_mob170(opponent='skeleton'):
    load=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'})
    return TypedCombatEnv('http://127.0.0.1:8890',task='combat',loadout=load,opponent=opponent)

def make_factories(ports,mob_count=1):
    fs=[(lambda p=p:PvP170WinHp(port=p)) for p in ports]
    fs += [(lambda:make_mob170('skeleton')) for _ in range(mob_count)]
    return fs
