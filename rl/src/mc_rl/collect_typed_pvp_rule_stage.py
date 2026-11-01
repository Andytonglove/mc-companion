from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from mc_rl.env import COMBAT_FEATURE_NAMES
from mc_rl.typed_envs import TypedSelfPlayEnv
I={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}
def act(o):
 a=np.zeros(9,dtype=np.int64);dist=float(o[I['distance']])*16;yaw=float(o[I['yawError']]);cd=float(o[I['attackCooldown']]);inr=float(o[I['inAttackRange']]);vis=float(o[I['visible']])
 if dist>2.4:a[0]=1
 if abs(yaw)>0.02:
  if yaw>0:a[2]=6 if abs(yaw)>0.12 else (5 if abs(yaw)>0.04 else 4)
  else:a[2]=1 if abs(yaw)>0.12 else (2 if abs(yaw)>0.04 else 3)
 if cd>0.95 and inr>0.5 and vis>0.5:a[4]=1
 a[5]=1
 return a
p=argparse.ArgumentParser();p.add_argument('--stage',default='passive');p.add_argument('--episodes',type=int,default=100);a=p.parse_args()
obs=[];acts=[];ids=[];wins=0
for ep in range(a.episodes):
 e=TypedSelfPlayEnv(port=8899);o,info=e.reset(seed=150000+ep);done=False;n=0
 while not done and n<100:
  x=act(o);obs.append(o.copy());acts.append(x);ids.append(f'{a.stage}-{ep}')
  o,r,term,trunc,info=e.step(x);done=term or trunc or bool(info.get('bDied')) or info.get('oppHealth',20)<=0;n+=1
 wins+=int(bool(info.get('bDied')) or info.get('oppHealth',20)<=0);e.close()
 if (ep+1)%10==0:print(ep+1,'wins',wins,flush=True)
d=Path(f'runs/typed-pvp-{a.stage}-rule-demos');d.mkdir(parents=True,exist_ok=True)
np.savez_compressed(d/'demonstrations.npz',observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(acts,dtype=np.int64),episodeIds=np.asarray(ids))
print('wins',wins,'/',a.episodes,'samples',len(obs))
