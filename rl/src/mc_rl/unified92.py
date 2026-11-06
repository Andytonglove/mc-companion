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

def make_mob92(opponent='skeleton', shield=False):
    load=_validate_combat_loadout({'weapon':'iron_sword','shield':shield,'armor':'none'})
    return MaskedCombatEnv('http://127.0.0.1:8890',task='combat',loadout=load,opponent=opponent)

def make_factories(pvp_ports, mob_count=1):
    fs=[(lambda p=p: PvP92Env(port=p)) for p in pvp_ports]
    fs += [(lambda: make_mob92('skeleton')) for _ in range(mob_count)]
    return fs
