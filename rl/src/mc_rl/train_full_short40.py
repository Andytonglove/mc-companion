from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
out=Path('runs/typed-pvp-discrete-full-short40-10000');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-discrete-full-20000/policy.zip',env=env,device='cpu')
model.learning_rate=1e-4
curve=[]
class CurveCB(BaseCallback):
 def _on_step(self): return True
 def _on_rollout_end(self):
  b=self.model.ep_info_buffer
  if b:
   curve.append([int(self.model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
   (out/'curve.json').write_text(json.dumps(curve))
ck=CheckpointCallback(save_freq=2000,save_path=str(out/'ckpt'),name_prefix='ppo')
model.learn(total_timesteps=10000,callback=[CurveCB(),ck]);model.save(out/'policy.zip')
w=0;t=0
for seed in range(167101,167121):
 e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);t+=n;e.close()
print('wins',w,'/20 avg',round(t/20,1));(out/'eval.txt').write_text(f'wins {w}/20 avg {t/20:.1f}\n')
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
if curve:
 x=[c[0] for c in curve];y=[c[1] for c in curve];l=[c[2] for c in curve]
 fig,ax=plt.subplots(figsize=(8,4));ax.plot(x,y,marker='o');ax.set_xlabel('steps');ax.set_ylabel('ep_rew_mean');ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'curve.png',dpi=140)
env.close()
