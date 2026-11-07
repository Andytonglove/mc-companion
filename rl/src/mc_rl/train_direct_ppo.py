from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO
from mc_rl.env import _validate_combat_loadout
from mc_rl.mask import MaskedCombatEnv
from mc_rl.autoaim92 import auto_aim_92

class AutoAimEnv(MaskedCombatEnv):
    def step(self,action):
        o,r,term,trunc,info=super().step(auto_aim_92(self._last_observation,action))
        self._last_observation=o
        return o,r,term,trunc,info
    def reset(self,*a,**k):
        o,info=super().reset(*a,**k);self._last_observation=o;return o,info

class Curve(BaseCallback):
    def __init__(self,path,every=128):super().__init__();self.path=Path(path);self.every=every;self.rows=[];self.last=0
    def _on_step(self):
        if self.num_timesteps-self.last<self.every:return True
        self.last=self.num_timesteps;b=self.model.ep_info_buffer;r={'timesteps':int(self.num_timesteps)}
        if b:r['ep_rew_mean']=round(float(np.mean([x['r'] for x in b])),4);r['ep_len_mean']=round(float(np.mean([x['l'] for x in b])),2)
        self.rows.append(r);self.path.write_text(json.dumps(self.rows,indent=2));return True

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8890');p.add_argument('--opponent',default='skeleton');p.add_argument('--steps',type=int,default=2048);p.add_argument('--out',default='runs/direct-ppo');p.add_argument('--lr',type=float,default=3e-4)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);load=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'})
 def make():return AutoAimEnv(a.url,task='combat',loadout=load)
 venv=VecMonitor(DummyVecEnv([make]))
 model=RecurrentPPO('MlpLstmPolicy',venv,n_steps=64,batch_size=64,n_epochs=2,learning_rate=a.lr,gamma=0.99,gae_lambda=0.95,ent_coef=0.01,device='cpu')
 t=time.perf_counter();model.learn(total_timesteps=a.steps,callback=Curve(out/'curve.json'));sec=time.perf_counter()-t
 model.save(out/'policy.zip');stats={'steps':int(model.num_timesteps),'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2),'opponent':a.opponent,'init':'scratch','autoaim':True};(out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__':main()
