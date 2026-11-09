from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO
from mc_rl.multi_mob_env import MultiMobEnv

class Curve(BaseCallback):
    def __init__(self,path,every=64):super().__init__();self.path=Path(path);self.every=every;self.rows=[];self.last=0
    def _on_step(self):
        if self.num_timesteps-self.last<self.every:return True
        self.last=self.num_timesteps;b=self.model.ep_info_buffer;r={'timesteps':int(self.num_timesteps)}
        if b:r['ep_rew_mean']=round(float(np.mean([x['r'] for x in b])),4);r['ep_len_mean']=round(float(np.mean([x['l'] for x in b])),2)
        self.rows.append(r);self.path.write_text(json.dumps(self.rows,indent=2));return True

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8910);p.add_argument('--steps',type=int,default=2048);p.add_argument('--out',default='runs/multi-mob-ppo');p.add_argument('--n-steps',type=int,default=64);p.add_argument('--assist',type=int,default=1)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 venv=VecMonitor(DummyVecEnv([lambda:MultiMobEnv(port=a.port,assist=bool(a.assist))]))
 model=RecurrentPPO('MlpLstmPolicy',venv,n_steps=a.n_steps,batch_size=64,n_epochs=2,learning_rate=3e-4,gamma=0.99,verbose=0,device='cpu',ent_coef=0.01)
 t=time.perf_counter();model.learn(total_timesteps=a.steps,callback=Curve(out/'curve.json'));sec=time.perf_counter()-t
 model.save(out/'policy.zip');stats={'steps':int(model.num_timesteps),'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2)};(out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__':main()
