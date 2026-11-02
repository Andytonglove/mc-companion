from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from mc_rl.env import COMBAT_FEATURE_NAMES
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}
def teacher(o):
    a=np.zeros(9,dtype=np.int64);dist=float(o[I['distance']])*16;yaw=float(o[I['yawError']])*np.pi;cd=float(o[I['attackCooldown']]);inr=float(o[I['inAttackRange']]);vis=float(o[I['visible']])
    fwd=dist>2.4; attack=cd>0.95 and inr>0.5 and vis>0.5
    if attack:
        if fwd:return 6
        return 5
    if fwd:return 1
    return 0
p=argparse.ArgumentParser();p.add_argument('--stage',default='passive-discrete');p.add_argument('--episodes',type=int,default=20);a=p.parse_args()
obs=[];acts=[];ids=[];wins=0
for ep in range(a.episodes):
    e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=164000+ep);done=False;n=0
    while not done and n<100:
        k=teacher(o);obs.append(o.copy());acts.append(k);ids.append(f'{a.stage}-{ep}')
        o,r,term,trunc,info=e.step(k);done=term or trunc or bool(info.get('bDied')) or info.get('oppHealth',20)<=0;n+=1
    wins+=int(bool(info.get('bDied')) or info.get('oppHealth',20)<=0);e.close()
d=Path(f'runs/typed-pvp-{a.stage}-demos');d.mkdir(parents=True,exist_ok=True)
np.savez_compressed(d/'demonstrations.npz',observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(acts,dtype=np.int64),episodeIds=np.asarray(ids))
print('wins',wins,'/',a.episodes,'samples',len(obs))
