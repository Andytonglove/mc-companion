from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from mc_rl.typed_envs import TypedSelfPlayEnv
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2000);a=p.parse_args()
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO.load('runs/typed-pvp-bc-stage0-100/rnn_bc.zip',env=env,device='cpu',learning_rate=3e-5,n_epochs=1,target_kl=0.01,clip_range=0.1,ent_coef=0.0)
model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
import torch
z=(torch.zeros(1,1,64),torch.zeros(1,1,64));model._last_lstm_states=RNNStates(pi=z,vf=z)
model.learn(total_timesteps=a.steps)
out=Path(f'runs/typed-pvp-bc-stage0-ppo-{a.steps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(162201,162211):
 o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=env.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True);e.close()
print('wins',w,'/10');(out/'eval.txt').write_text(f'wins {w}/10\n');env.close()
