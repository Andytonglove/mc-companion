from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from mc_rl.typed_envs import TypedSelfPlayEnv
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=5000);p.add_argument('--init',default='runs/typed-pvp-scratch-passive-5000/policy.zip');p.add_argument('--total',type=int,default=10000);a=p.parse_args()
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO.load(a.init,env=env,device='cpu')
model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
import torch
z=(torch.zeros(1,1,128),torch.zeros(1,1,128));model._last_lstm_states=RNNStates(pi=z,vf=z)
model.learn(total_timesteps=a.steps,reset_num_timesteps=False)
out=Path(f'runs/typed-pvp-scratch-passive-{a.total}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(160101,160121):
 o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=env.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True)
print('wins',w,'/20');(out/'eval.txt').write_text(f'wins {w}/20\n');env.close()
