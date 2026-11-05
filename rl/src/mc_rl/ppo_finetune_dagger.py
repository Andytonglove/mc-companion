from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from mc_rl.selfplay_env import SelfPlayEnv

OUT=Path('runs/bc-selfplay');H=240
def env(): return DummyVecEnv([lambda: SelfPlayEnv(port=8899)])
base=PPO.load(OUT/'bc_policy.zip',device='cpu')
model=PPO('MlpPolicy',env(),learning_rate=5e-5,n_steps=256,batch_size=64,n_epochs=4,gamma=0.99,gae_lambda=0.95,ent_coef=0.01,device='cpu',seed=31)
model.policy.load_state_dict(base.policy.state_dict())
model.learn(total_timesteps=2048,reset_num_timesteps=False)
model.save(OUT/'ppo_finetuned_policy.zip')
# evaluate
res={};e=SelfPlayEnv(port=8899)
for op,nseed,seed0 in [(0,10,180500),(1,5,180600),(2,5,180700)]:
 w=0;ds=[];ts=[];ss=[]
 for seed in range(seed0,seed0+nseed):
  o,info=e.reset(seed=seed,options={'opponent':op,'max_steps':H});done=False;n=0;cd=0;ct=0
  while not done and n<260:
   a,_=model.predict(o,deterministic=True);o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
  w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
 res[str(op)]={'wins':w,'n':nseed,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1)}
 print(op,res[str(op)],flush=True)
e.close();(OUT/'ppo_finetune_eval.json').write_text(json.dumps({'eval':res},indent=2))
