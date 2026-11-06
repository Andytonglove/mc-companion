"""Unified 92-dim combat env: PvP 40->92 + native mob 92, same 9-head action."""
from __future__ import annotations
import numpy as np
from gymnasium import spaces
from mc_rl.env import _validate_combat_loadout
from mc_rl.mask import MaskedCombatEnv
from mc_rl.selfplay_unified_env import SelfPlayUnifiedEnv
from mc_rl.multiarena_selfplay import auto_aim

class PvP92Env(SelfPlayUnifiedEnv):
    def step(self, action):
        # P1-style autoaim on the 40-d raw observation, then map to 92.
        action = auto_aim(self.last_raw, action)
        return super().step(action)

class PvP92WinHp(PvP92Env):
    def step(self, action):
        o,_,done,trunc,info=super().step(action)
        won=1.0 if info.get('bDied') else 0.0
        lost=1.0 if info.get('aDied') else 0.0
        r=3.0*won-3.0*lost+0.2*float(info.get('dmgOpp',0) or 0)-0.2*float(info.get('dmgSelf',0) or 0)-0.005
        return o,r,done,trunc,info

def make_mob92(opponent='skeleton', shield=False):
    load=_validate_combat_loadout({'weapon':'iron_sword','shield':shield,'armor':'none'})
    return MaskedCombatEnv('http://127.0.0.1:8890',task='combat',loadout=load,opponent=opponent)

def make_factories(pvp_ports, mob_count=1, objective='knight'):
    cls=PvP92WinHp if objective=='win_hp' else PvP92Env
    fs=[(lambda p=p: cls(port=p)) for p in pvp_ports]
    fs += [(lambda: make_mob92('skeleton')) for _ in range(mob_count)]
    return fs
