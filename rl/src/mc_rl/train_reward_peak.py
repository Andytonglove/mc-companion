from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
out=Path('runs/typed-pvp-reward-peak-b10');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-discrete-full-20000/policy.zip',env=env,device='cpu');model.learning_rate=1e-4
curve=[]
class CB(BaseCallback):
 def _on_step(self): return True
 def _on_rollout_end(self):
  b=self.model.ep_info_buffer
  if b:
   curve.append([int(self.model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
   (out/'curve.json').write_text(json.dumps(curve))
ck=CheckpointCallback(save_freq=512,save_path=str(out/'ckpt'),name_prefix='ppo')
model.learn(total_timesteps=2048,callback=[CB(),ck])
res=[]
for z in sorted((out/'ckpt').glob('ppo_*.zip')):
 m=RecurrentPPO.load(str(z),device='cpu');w=0;t=0
 for seed in range(167601,167606):
  e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0;last=info['oppHealth']
  while not done and n<120:
   a,st=m.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
   o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1;last=info.get('oppHealth',last)
  w+=int(bool(info.get('bDied')) or last<=0);t+=n;e.close()
 res.append((z.name,w,round(t/5,1)))
print('curve',curve);print('eval',res);(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res}))
env.close()
