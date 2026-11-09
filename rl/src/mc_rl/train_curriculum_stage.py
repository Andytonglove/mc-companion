from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import RecurrentPPO
from mc_rl.curriculum_env import CurriculumCombatEnv,STAGES,LOADOUT
from mc_rl.env import COMBAT_FEATURE_NAMES
_IDX={n:i for i,n in enumerate(COMBAT_FEATURE_NAMES)}
from mc_rl.mask import MaskedCombatEnv
from mc_rl.autoaim92 import auto_aim_92

class Curve(BaseCallback):
    def __init__(self,path,every=256):super().__init__();self.path=Path(path);self.every=every;self.rows=[];self.last=0;self.t0=time.perf_counter()
    def _on_step(self):
        if self.num_timesteps-self.last<self.every:return True
        self.last=self.num_timesteps;b=self.model.ep_info_buffer;r={'timesteps':int(self.num_timesteps),'wall_s':round(time.perf_counter()-self.t0,1)}
        if b:r['ep_rew_mean']=round(float(np.mean([x['r'] for x in b])),4);r['ep_len_mean']=round(float(np.mean([x['l'] for x in b])),2)
        log=self.model.logger.name_to_value
        for k in ('train/approx_kl','train/entropy_loss','train/value_loss'):
            if k in log:r[k.split('/')[-1]]=round(float(log[k]),5)
        self.rows.append(r);self.path.write_text(json.dumps(self.rows,indent=2));return True

def eval_stage(model,stage,seeds=20):
    cfg=STAGES[stage];env=MaskedCombatEnv('http://127.0.0.1:8890',task='combat',loadout=LOADOUT);w=0;rows=[]
    for i in range(seeds):
        o,info=env.reset(seed=400000+stage*1000+i,options={'task':'combat','opponent':cfg['opponent']});st=None;start=np.ones((1,),dtype=bool);done=False;n=0;invalid_count=0
        while not done and n<100:
            a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            a=np.asarray(a).reshape(-1)
            if cfg['mode']=='forward_attack':full=[a[0],0,3,1,a[1],0,0,0,0]
            elif cfg['mode']=='forward_strafe_attack':full=[a[0],a[1],3,1,a[2],0,0,0,0]
            else:full=a
            gate=cfg.get('gate')
            yaw_err=abs(float(o[_IDX['yawError']])*3.141592653589793)
            if gate is None or yaw_err <= gate:
                full=auto_aim_92(o,np.asarray(full,dtype=np.int64))
            o,r,term,trunc,info=env.step(full);done=term or trunc;n+=1
            if info.get('invalidAttack'): invalid_count+=1
        killed=bool(info.get('killConfirmed') or info.get('reason')=='kill')
        target_dead=float(info.get('targetHealth',99))<=0
        w+=int(killed)
        c=info.get('rewardComponents') or {}
        rows.append({'win':killed,'targetDead':target_dead,'steps':n,'selfHP':info.get('selfHealth'),'targetHP':info.get('targetHealth'),'reason':info.get('reason'),'targetDamage':round(float(c.get('targetDamage',0) or 0),3),'selfDamage':round(float(c.get('selfDamage',0) or 0),3),'invalid':invalid_count>0,'invalidCount':invalid_count})
    env.close();return {'stage':stage,'opponent':cfg['opponent'],'wins':w,'n':seeds,'rows':rows}

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',type=int,required=True);p.add_argument('--steps',type=int,default=4096);p.add_argument('--out',required=True);p.add_argument('--init',default=None);p.add_argument('--seed',type=int,default=42);p.add_argument('--eval-seeds',type=int,default=20)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 venv=VecMonitor(DummyVecEnv([lambda:CurriculumCombatEnv(a.stage)]))
 if a.init:
  model=RecurrentPPO.load(a.init,env=venv,device='cpu',learning_rate=3e-4,n_steps=128,batch_size=64,n_epochs=4,ent_coef=0.02)
 else:
  model=RecurrentPPO('MlpLstmPolicy',venv,n_steps=128,batch_size=64,n_epochs=4,learning_rate=3e-4,gamma=0.99,gae_lambda=0.95,ent_coef=0.02,device='cpu',seed=a.seed)
 model.learn(total_timesteps=a.steps,callback=Curve(out/'curve.json'));model.save(out/'policy.zip');venv.close()
 if a.eval_seeds>0:
  res=eval_stage(model,a.stage,seeds=a.eval_seeds);(out/'eval.json').write_text(json.dumps(res,indent=2));print('EVAL',json.dumps({'stage':a.stage,'wins':res['wins'],'n':res['n']}))
 else:
  print('EVAL skipped')
if __name__=='__main__':main()
