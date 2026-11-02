from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from mc_rl.typed_envs import TypedSelfPlayEnv
out=Path('runs/typed-pvp-scratch-50k');out.mkdir(parents=True,exist_ok=True)
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO.load('runs/typed-pvp-scratch-passive-10000/policy.zip',env=env,device='cpu')
model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
import torch
z=(torch.zeros(1,1,128),torch.zeros(1,1,128));model._last_lstm_states=RNNStates(pi=z,vf=z)
curve=[]
class LogReward(BaseCallback):
 def _on_step(self): return True
 def _on_rollout_end(self):
  v=self.model.logger.name_to_value.get('rollout/ep_rew_mean')
  if v is not None: curve.append((int(self.model.num_timesteps),float(v)))
  (out/'reward_curve.json').write_text(json.dumps(curve))
cb=LogReward()
ck=CheckpointCallback(save_freq=5000,save_path=str(out/'ckpt'),name_prefix='ppo')
model.learn(total_timesteps=40000,reset_num_timesteps=False,callback=[cb,ck])
model.save(out/'policy.zip');env.close()
(out/'train_meta.json').write_text(json.dumps({'total_timesteps':int(model.num_timesteps),'reward_curve':curve}))
print('done',model.num_timesteps,len(curve))
