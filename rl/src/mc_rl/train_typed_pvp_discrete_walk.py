from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=10000);a=p.parse_args()
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-discrete-scratch-10000/policy.zip', env=env, device='cpu')
model.learning_rate=1e-4
model.learn(total_timesteps=a.steps)
out=Path(f'runs/typed-pvp-discrete-walk-{a.steps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(166201,166221):
 e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),k,flush=True);e.close()
print('wins',w,'/20');(out/'eval.txt').write_text(f'wins {w}/20\n');env.close()
