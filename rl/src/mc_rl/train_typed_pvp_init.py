from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from mc_rl.typed_envs import TypedSelfPlayEnv
p=argparse.ArgumentParser();p.add_argument('--timesteps',type=int,default=8000);p.add_argument('--bc',default='runs/typed-rnn-bc-pvp100-20/rnn_bc.zip');a=p.parse_args()
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO.load(a.bc,device='cpu',learning_rate=1e-4,ent_coef=0.001)
model.set_env(env)
model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
import torch
z=(torch.zeros(1,1,64),torch.zeros(1,1,64));model._last_lstm_states=RNNStates(pi=z,vf=z)
model.learn(total_timesteps=a.timesteps)
out=Path(f'runs/typed-pvp-ppo-{a.timesteps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in (70001,70002,70003,70004,70005):
 o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<300:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=env.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True)
print('wins',w,'/5');(out/'eval.txt').write_text(f'wins {w}/5\n');env.close()
