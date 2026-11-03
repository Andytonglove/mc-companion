from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
out=Path('runs/typed-pvp-discrete-full-curve-2000');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-discrete-full-10000/policy.zip',env=env,device='cpu');model.learning_rate=1e-4
curve=[]
class CB(BaseCallback):
 def _on_step(self): return True
 def _on_rollout_end(self):
  b=self.model.ep_info_buffer
  if b:
   curve.append((int(self.model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))))
   (out/'curve.json').write_text(json.dumps(curve))
model.learn(total_timesteps=2000,callback=CB());model.save(out/'policy.zip');env.close()
print('curve points',len(curve));print(curve[-10:])
