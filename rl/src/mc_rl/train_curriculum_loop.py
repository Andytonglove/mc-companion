from __future__ import annotations
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.curriculum_env import CurriculumCombatEnv,STAGES
from mc_rl.curriculum_reward import CurriculumRewardEnv
from mc_rl.train_curriculum_stage import eval_stage

def make_env(stage): return CurriculumRewardEnv(CurriculumCombatEnv(stage))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',type=int,required=True);p.add_argument('--chunks',type=int,default=4);p.add_argument('--steps',type=int,default=2048,help='steps per chunk');p.add_argument('--out',required=True);p.add_argument('--init',default=None);p.add_argument('--early-stop-drop',type=int,default=3)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);records=[];best=-1;best_path=None;current=a.init
 for chunk in range(a.chunks):
  venv=VecMonitor(DummyVecEnv([lambda:make_env(a.stage)]))
  if current:
   model=RecurrentPPO.load(current,env=venv,device='cpu',learning_rate=1e-4,n_steps=128,batch_size=64,n_epochs=4,ent_coef=0.01,target_kl=0.02)
  else:
   model=RecurrentPPO('MlpLstmPolicy',venv,n_steps=128,batch_size=64,n_epochs=4,learning_rate=1e-4,gamma=0.99,gae_lambda=0.95,ent_coef=0.01,target_kl=0.02,device='cpu')
  t=time.perf_counter();model.learn(total_timesteps=a.steps);dt=time.perf_counter()-t
  ck=out/f'chunk-{chunk:02d}.zip';model.save(ck);venv.close()
  res=eval_stage(model,a.stage)
  rec={'chunk':chunk,'steps':a.steps,'wins':res['wins'],'n':res['n'],'seconds':round(dt,1),'model':str(ck)};records.append(rec);(out/'evals.json').write_text(json.dumps({'records':records,'eval':res},indent=2))
  print('CHUNK',json.dumps(rec),flush=True)
  if res['wins']>best:
   best=res['wins'];best_path=out/'best.zip';shutil.copy2(ck,best_path)
  if len(records)>=2 and res['wins'] < best-a.early_stop_drop:
   print('EARLY_STOP',json.dumps({'best':best,'current':res['wins']}),flush=True);break
  current=str(ck)
 (out/'best.json').write_text(json.dumps({'stage':a.stage,'best_wins':best,'best_model':str(best_path),'records':records},indent=2))
if __name__=='__main__':main()
