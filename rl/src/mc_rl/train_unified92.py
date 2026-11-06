from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv,VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO
from mc_rl.unified92 import make_factories

class Curve(BaseCallback):
    def __init__(self,path,every=128): super().__init__(); self.path=Path(path);self.every=every;self.rows=[];self.last=0
    def _on_step(self):
        if self.num_timesteps-self.last<self.every:return True
        self.last=self.num_timesteps;b=self.model.ep_info_buffer;r={'timesteps':int(self.num_timesteps)}
        if b:r['ep_rew_mean']=round(float(np.mean([x['r'] for x in b])),4);r['ep_len_mean']=round(float(np.mean([x['l'] for x in b])),2)
        self.rows.append(r);self.path.write_text(json.dumps(self.rows,indent=2));return True

def main():
 p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902,8903,8904,8905,8906');p.add_argument('--mob-count',type=int,default=1);p.add_argument('--init',default='runs/combat-snn-skeleton-arrow-final/policy.zip');p.add_argument('--steps',type=int,default=2048);p.add_argument('--objective',default='knight');p.add_argument('--out',default='runs/unified92');p.add_argument('--lr',type=float,default=5e-5)
 a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 venv=VecMonitor(SubprocVecEnv(make_factories(ports,a.mob_count,a.objective),start_method='fork'))
 model=RecurrentPPO.load(a.init,env=venv,device='cpu',learning_rate=a.lr,n_steps=64,batch_size=64,n_epochs=2,ent_coef=0.01)
 t=time.perf_counter();cb=Curve(out/'curve.json');model.learn(total_timesteps=a.steps,reset_num_timesteps=False,callback=cb);sec=time.perf_counter()-t
 model.save(out/'policy.zip');stats={'ports':ports,'mob_count':a.mob_count,'steps':int(model.num_timesteps),'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2)};(out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__':main()
