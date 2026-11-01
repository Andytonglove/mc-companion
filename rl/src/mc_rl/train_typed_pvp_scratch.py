from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
p=argparse.ArgumentParser();p.add_argument('--stage',default='passive');p.add_argument('--timesteps',type=int,default=2000);a=p.parse_args()
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO('MlpLstmPolicy',env,n_steps=256,batch_size=64,n_epochs=4,learning_rate=3e-4,
 gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.01,
 policy_kwargs=dict(lstm_hidden_size=128,n_lstm_layers=1),verbose=1)
model.learn(total_timesteps=a.timesteps)
out=Path(f'runs/typed-pvp-scratch-{a.stage}-{a.timesteps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(160001,160011):
 o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=env.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True)
print('wins',w,'/10');(out/'eval.txt').write_text(f'wins {w}/10\n');env.close()
