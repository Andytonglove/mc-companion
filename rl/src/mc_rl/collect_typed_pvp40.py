from __future__ import annotations
import numpy as np
from pathlib import Path
from mc_rl.entity_types import type_vector
from mc_rl.selfplay_bc import teacher_action
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.selfplay_unified_env import map_observation
obs=[];act=[];ids=[];wins=0
for ep in range(30):
 e=SelfPlayEnv(port=8899);raw,info=e.reset(seed=110000+ep);done=False;n=0
 while not done and n<100:
  a=teacher_action(raw);o=np.concatenate([map_observation(raw),type_vector('player')])
  obs.append(o);act.append(a);ids.append(f'pvp40-{ep}')
  raw,r,term,trunc,info=e.step(a);done=term or trunc;n+=1
 wins+=int(bool(info.get('bDied')) or info.get('oppHealth',20)<=0);e.close()
 print(ep+1,'win',bool(info.get('bDied')),'opp',info.get('oppHealth'),flush=True)
Path('runs/typed-pvp40-demos').mkdir(parents=True,exist_ok=True)
np.savez_compressed('runs/typed-pvp40-demos/demonstrations.npz',observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(act,dtype=np.int64),episodeIds=np.asarray(ids))
print('wins',wins,'/30 samples',len(obs))
