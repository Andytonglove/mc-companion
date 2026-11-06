"""92-dim combat obs -> 40-dim PvP obs adapter (diagnostic only)."""
from __future__ import annotations
import numpy as np
from gymnasium import spaces
from mc_rl.env import COMBAT_FEATURE_NAMES, _validate_combat_loadout
from mc_rl.mask import MaskedCombatEnv

_IDX={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}

def combat40(obs92):
    o=np.asarray(obs92,dtype=np.float32); out=np.zeros(40,dtype=np.float32)
    def g(n,d=0.0):
        i=_IDX.get(n);return float(o[i]) if i is not None else d
    out[0]=g('selfHealth')
    out[1]=g('targetHealth')
    out[2]=min(1.0,g('distance')*16.0/12.0)
    out[3]=g('yawError'); out[4]=g('pitchError')
    out[5]=g('selfX'); out[6]=g('selfZ'); out[7]=g('boundaryDistance')
    out[8]=g('onGround'); out[9]=g('velocityForward'); out[10]=g('velocityRight'); out[11]=g('velocityY')
    out[12]=g('attackCooldown'); out[13]=g('inAttackRange'); out[14]=g('visible')
    out[15]=g('targetVelocityForward'); out[16]=g('targetVelocityRight'); out[17]=0.0
    out[18]=max(0.0,min(1.0,g('selfYaw')/100.0))
    out[19]=max(0.0,min(1.0,g('targetHeight')*0.5+0.0))
    out[20]=1.0 if abs(out[3])<0.2 else 0.0
    out[21]=1.0; out[22]=1.0; out[23]=g('timeRemaining')
    out[24]=g('recentSelfDamage'); out[25]=g('recentTargetDamage')
    out[26]=0.0; out[27]=g('ageSinceTargetSwing'); out[28]=g('ageSinceTargetSwing')
    out[29]=g('frontBlocked'); out[30]=g('edgeLeft'); out[31]=g('edgeRight'); out[32]=g('edgeBack')
    out[33]=g('jumpReady'); out[34]=g('sprintActive')
    out[35]=1.0 if g('selectedItemClass')>=0.99 else 0.0
    out[36]=g('offhandShield'); out[37]=g('armorPoints')
    out[38]=g('targetHeight')*0.5; out[39]=1.0 if abs(out[3])<0.35 else 0.0
    return np.clip(out,-1,1).astype(np.float32)

class Combat40Env(MaskedCombatEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.observation_space=spaces.Box(-1.0,1.0,(40,),dtype=np.float32)
    def reset(self,*args,**kwargs):
        o,info=super().reset(*args,**kwargs);return combat40(o),info
    def step(self,action):
        o,r,term,trunc,info=super().step(action);return combat40(o),r,term,trunc,info

def make_combat40(url='http://127.0.0.1:8890',opponent='skeleton',shield=False):
    load=_validate_combat_loadout({'weapon':'iron_sword','shield':shield,'armor':'none'})
    return Combat40Env(url,task='combat',loadout=load)
