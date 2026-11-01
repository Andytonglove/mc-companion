from __future__ import annotations
import argparse, numpy as np, torch
from pathlib import Path
from mc_rl.selfplay_bc import Policy
from mc_rl.typed_envs import TypedSelfPlayEnv
p=argparse.ArgumentParser();p.add_argument('--stage',default='passive');p.add_argument('--episodes',type=int,default=30);a=p.parse_args()
teacher=Policy(obs_dim=92);teacher.load_state_dict(torch.load('runs/combat-selfplay-92-dagger/policy.pt',map_location='cpu'));teacher.eval()
obs=[];act=[];ids=[];wins=0
for ep in range(a.episodes):
 e=TypedSelfPlayEnv(port=8899);o,info=e.reset(seed=130000+ep);done=False;n=0
 while not done and n<100:
  act_t=teacher.act(o[:92]);obs.append(o.copy());act.append(act_t);ids.append(f'{a.stage}-{ep}')
  o,r,term,trunc,info=e.step(act_t);done=term or trunc;n+=1
 wins+=int(bool(info.get('bDied')) or info.get('oppHealth',20)<=0);e.close()
 print(ep+1,'win',bool(info.get('bDied')),'opp',info.get('oppHealth'),flush=True)
d=Path(f'runs/typed-pvp-{a.stage}-demos');d.mkdir(parents=True,exist_ok=True)
np.savez_compressed(d/'demonstrations.npz',observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(act,dtype=np.int64),episodeIds=np.asarray(ids))
print('wins',wins,'/',a.episodes,'samples',len(obs))
