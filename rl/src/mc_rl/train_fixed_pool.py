"""Stage A: one RPPO vs a frozen opponent pool; win/loss + HP-difference objective."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO
from mc_rl.mixed_selfplay import MixedOpponentEnv, PPOpp, RPPOpp, TeacherOpp, KiteTeacherOpp

class CurveCallback(BaseCallback):
    def __init__(self, path, every=1024):
        super().__init__(); self.path=Path(path); self.every=every; self.rows=[]; self.last=0
    def _on_step(self):
        if self.num_timesteps - self.last < self.every: return True
        self.last=self.num_timesteps; buf=self.model.ep_info_buffer
        row={'timesteps':int(self.num_timesteps)}
        if buf:
            row['ep_rew_mean']=round(float(__import__('numpy').mean([x['r'] for x in buf])),4)
            row['ep_len_mean']=round(float(__import__('numpy').mean([x['l'] for x in buf])),2)
        self.rows.append(row); self.path.write_text(json.dumps(self.rows,indent=2)); return True
    def _on_training_end(self):
        buf=self.model.ep_info_buffer
        row={'timesteps':int(self.num_timesteps)}
        if buf:
            row['ep_rew_mean']=round(float(__import__('numpy').mean([x['r'] for x in buf])),4)
            row['ep_len_mean']=round(float(__import__('numpy').mean([x['l'] for x in buf])),2)
        self.rows.append(row); self.path.write_text(json.dumps(self.rows,indent=2))

class WinHpEnv(MixedOpponentEnv):
    def step(self, action):
        o,_,done,trunc,info=super().step(action)
        won=1.0 if info.get('bDied') else 0.0
        lost=1.0 if info.get('aDied') else 0.0
        dealt=float(info.get('dmgOpp',0) or 0)
        taken=float(info.get('dmgSelf',0) or 0)
        r=3.0*won-3.0*lost+0.2*dealt-0.2*taken-0.005
        return o,r,done,trunc,info

def main():
 p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--init',default='artifacts/dual-rppo/p1-knight-attack-20k.zip');p.add_argument('--steps',type=int,default=10240);p.add_argument('--out',default='runs/fixed-pool');p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--log-every',type=int,default=1024)
 a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 def make(p):
  def f():
   pool=[PPOpp('runs/bc-selfplay/bc_policy.zip'),RPPOpp('artifacts/dual-rppo/p0-knight-attack-20k.zip'),RPPOpp('artifacts/dual-rppo/p1-knight-attack-20k.zip'),TeacherOpp(),KiteTeacherOpp()]
   return WinHpEnv(p,pool,seed=p)
  return f
 venv=VecMonitor(SubprocVecEnv([make(p) for p in ports],start_method='fork'))
 model=RecurrentPPO.load(a.init,env=venv,device='cpu');model.learning_rate=a.lr;model.n_steps=64;model.batch_size=128;model.n_epochs=2;model.ent_coef=0.02
 t=time.perf_counter();cb=CurveCallback(out/'curve.json',a.log_every)
 model.learn(total_timesteps=a.steps,reset_num_timesteps=False,callback=cb);sec=time.perf_counter()-t
 model.save(out/'candidate.zip');stats={'ports':ports,'steps':int(model.num_timesteps),'envs':venv.num_envs,'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2),'lr':a.lr,'objective':'3*win-3*loss+0.2*dealt-0.2*taken-0.005'}; (out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__': main()
