from __future__ import annotations
import numpy as np, torch
from pathlib import Path
from mc_rl.selfplay_bc import Policy
from mc_rl.typed_envs import TypedSelfPlayEnv
teacher=Policy(obs_dim=92);teacher.load_state_dict(torch.load('runs/combat-selfplay-92-dagger/policy.pt',map_location='cpu'));teacher.eval()
obs=[];act=[];ids=[];wins=0
for ep in range(100):
 e=TypedSelfPlayEnv(port=8899);o,info=e.reset(seed=100000+ep);done=False;n=0
 while not done and n<300:
  a=teacher.act(o[:92]);obs.append(o.copy());act.append(a);ids.append(f'pvp-{ep}')
  o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1
 wins+=int(bool(info.get('bDied')) or info.get('oppHealth',20)<=0);e.close()
 print(ep+1,'win',bool(info.get('bDied')),'opp',info.get('oppHealth'),flush=True)
Path('runs/typed-pvp-demos').mkdir(parents=True,exist_ok=True)
np.savez_compressed('runs/typed-pvp-demos/demonstrations.npz',observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(act,dtype=np.int64),episodeIds=np.asarray(ids))
print('wins',wins,'/100 samples',len(obs))
