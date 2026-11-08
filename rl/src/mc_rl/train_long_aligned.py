from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv,VecMonitor
from stable_baselines3.common.callbacks import BaseCallback,CheckpointCallback
from sb3_contrib import RecurrentPPO
from mc_rl.env import _validate_combat_loadout
from mc_rl.mask import MaskedCombatEnv
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.autoaim92 import auto_aim_92
from mc_rl.aligned_reward import AlignedMobEnv,AlignedPvPEnv

class AutoAimMob(MaskedCombatEnv):
    def reset(self,*a,**k):
        o,info=super().reset(*a,**k);self._last_observation=o;return o,info
    def step(self,action):
        o,r,term,trunc,info=super().step(auto_aim_92(self._last_observation,action));self._last_observation=o;return o,r,term,trunc,info

class LogCallback(BaseCallback):
    def __init__(self,out,every=256,eval_every=2048,seeds=5):
        super().__init__();self.out=Path(out);self.every=every;self.eval_every=eval_every;self.seeds=seeds;self.rows=[];self.evals=[];self.last=0;self.last_eval=0;self.t0=time.perf_counter();self.comp={}
    def _on_step(self):
        for info in (self.locals.get('infos') or []):
            for k,v in (info.get('rewardComponents') or {}).items():
                if isinstance(v,(int,float)):self.comp[k]=self.comp.get(k,0.0)+float(v)
        if self.num_timesteps-self.last>=self.every:
            self.last=self.num_timesteps;b=self.model.ep_info_buffer;r={'timesteps':int(self.num_timesteps),'wall_s':round(time.perf_counter()-self.t0,1)}
            if b:r['ep_rew_mean']=round(float(np.mean([x['r'] for x in b])),4);r['ep_len_mean']=round(float(np.mean([x['l'] for x in b])),2)
            log=self.model.logger.name_to_value
            for k in ('train/approx_kl','train/entropy_loss','train/value_loss','time/fps'):
                if k in log:r[k.split('/')[-1]]=round(float(log[k]),5)
            if self.comp:r['reward_components']={k:round(v,4) for k,v in sorted(self.comp.items())};self.comp={}
            self.rows.append(r);(self.out/'curve.json').write_text(json.dumps(self.rows,indent=2))
        if self.eval_every and self.num_timesteps-self.last_eval>=self.eval_every:
            self.last_eval=self.num_timesteps;e=self._eval();self.evals.append(e);(self.out/'eval.json').write_text(json.dumps(self.evals,indent=2));print('EVAL',e,flush=True)
        return True
    def _rollout(self,env,autoaim):
        wins=0;dealt=[];taken=[];steps=[]
        for i in range(self.seeds):
            opts={'task':'combat','opponent':'skeleton'} if self.mode=='mob' else {'max_steps':240}
            o,info=env.reset(seed=900000+self.num_timesteps+i,options=opts);st=None;start=np.ones((1,),dtype=bool);done=False;n=0;cd=ct=0
            while not done and n<260:
                a,st=self.model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
                if autoaim:a=auto_aim_92(o,a)
                o,rew,term,trunc,info=env.step(a);done=term or trunc;n+=1
            wins+=int(bool(info.get('killConfirmed') or info.get('reason')=='kill' or info.get('bDied')))
            cd=float(info.get('dmgOpp',info.get('targetDamage',0)) or 0);ct=float(info.get('dmgSelf',info.get('selfDamage',0)) or 0);dealt.append(cd);taken.append(ct);steps.append(n)
        return {'timesteps':int(self.num_timesteps),'wins':wins,'n':self.seeds,'dealt':round(float(np.mean(dealt)),2),'taken':round(float(np.mean(taken)),2),'steps':round(float(np.mean(steps)),1)}
    def _eval(self):
        if self.mode=='mob':
            env=MaskedCombatEnv(self.args.url,task='combat',loadout=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'}))
            return self._rollout(env,True)
        env=SelfPlayEnv(port=self.args.port)
        return self._rollout(env,False)

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['mob','pvp'],required=True);p.add_argument('--steps',type=int,default=20000);p.add_argument('--out',required=True);p.add_argument('--url',default='http://127.0.0.1:8890');p.add_argument('--port',type=int,default=8899);p.add_argument('--eval-every',type=int,default=2048)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if a.mode=='mob':
  def f():return AlignedMobEnv(AutoAimMob(a.url,task='combat',loadout=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'})))
 else:
  def f():return AlignedPvPEnv(SelfPlayEnv(port=a.port))
 venv=VecMonitor(DummyVecEnv([f]));model=RecurrentPPO('MlpLstmPolicy',venv,n_steps=64,batch_size=64,n_epochs=2,learning_rate=3e-4,gamma=0.99,gae_lambda=0.95,ent_coef=0.01,device='cpu')
 cb=LogCallback(out,every=256,eval_every=a.eval_every);cb.mode=a.mode;cb.args=a
 model.learn(total_timesteps=a.steps,callback=cb)
 model.save(out/'policy.zip');print('DONE',json.dumps({'steps':int(model.num_timesteps),'seconds':round(time.perf_counter()-cb.t0,1),'curve':str(out/'curve.json')},indent=2));venv.close()
if __name__=='__main__':main()
