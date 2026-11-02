from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=10000);a=p.parse_args()
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO('MlpLstmPolicy',env,n_steps=512,batch_size=128,n_epochs=4,learning_rate=3e-4,
 gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.01,
 policy_kwargs=dict(net_arch=[64,64],lstm_hidden_size=64,n_lstm_layers=1),verbose=1)
model.learn(total_timesteps=a.steps)
out=Path(f'runs/typed-pvp-discrete-scratch-{a.steps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(165001,165021):
 e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),k,flush=True);e.close()
print('wins',w,'/20');(out/'eval.txt').write_text(f'wins {w}/20\n');env.close()
