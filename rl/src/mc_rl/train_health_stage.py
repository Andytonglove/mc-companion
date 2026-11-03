from __future__ import annotations
import argparse, json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
p=argparse.ArgumentParser()
p.add_argument('--init',required=True);p.add_argument('--health',type=int,required=True);p.add_argument('--steps',type=int,default=5000);p.add_argument('--eval-start',type=int,required=True)
a=p.parse_args()
out=Path(f'runs/typed-pvp-health-{a.health}-{a.steps}');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load(a.init,env=env,device='cpu');model.learning_rate=1e-4
curve=[]
class CB(BaseCallback):
 def _on_step(self): return True
 def _on_rollout_end(self):
  b=self.model.ep_info_buffer
  if b:
   curve.append([int(self.model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
   (out/'curve.json').write_text(json.dumps(curve))
model.learn(total_timesteps=a.steps,callback=CB());model.save(out/'policy.zip')
w=0;t=0
for seed in range(a.eval_start,a.eval_start+10):
 e=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899));o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  ac,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=e.step(ac);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);t+=n;e.close()
print(f'h{a.health} wins {w}/10 avg {t/10:.1f}');(out/'eval.txt').write_text(f'wins {w}/10 avg {t/10:.1f}\n')
env.close()
