from __future__ import annotations
import argparse,json,time
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.mixed_selfplay import MixedOpponentEnv,PPOpp,RPPOpp,TeacherOpp,KiteTeacherOpp

def main():
 p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--init',default='artifacts/dual-rppo/pB-16arena-10k.zip');p.add_argument('--steps',type=int,default=10240);p.add_argument('--out',default='runs/mixed-rppo');p.add_argument('--shape',action='store_true');p.add_argument('--freeze',action='store_true')
 a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 def make(p):
  def f():
   return MixedOpponentEnv(p,[PPOpp('runs/bc-selfplay/bc_policy.zip'),RPPOpp('artifacts/dual-rppo/pB-16arena-10k.zip'),RPPOpp('artifacts/dual-rppo/pA-16arena-10k.zip'),KiteTeacherOpp()],seed=p,shape=a.shape)
  return f
 venv=VecMonitor(SubprocVecEnv([make(p) for p in ports],start_method='fork'))
 model=RecurrentPPO.load(a.init,env=venv,device='cpu');model.learning_rate=1e-4
 if a.freeze:
  for name,param in model.policy.named_parameters():
   if not (name.startswith('action_net') or name.startswith('value_net')): param.requires_grad=False;model.n_steps=64;model.batch_size=128;model.n_epochs=2;model.ent_coef=0.01
 t=time.perf_counter();model.learn(total_timesteps=a.steps,reset_num_timesteps=False);sec=time.perf_counter()-t
 model.save(out/'candidate.zip');stats={'ports':ports,'steps':int(model.num_timesteps),'envs':venv.num_envs,'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2)};(out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__': main()
