from __future__ import annotations
import json, numpy as np, gymnasium as gym
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
H=240
# ids: full20,full15,full10,walk20,passive20,aggressive20,full20slow
W=np.array([0.2,0.05,0.05,0.05,0.05,0.0,0.6])
class P(gym.Wrapper):
 def reset(self,**kwargs):
  opts=dict(kwargs.pop('options',None) or {})
  if 'opponent' not in opts: opts['opponent']=int(self.np_random.choice(len(W),p=W))
  opts.setdefault('max_steps',H)
  return self.env.reset(options=opts,**kwargs)
def make(port):
 def f(): return P(DiscreteCombatEnv(TypedSelfPlayEnv(port=port)))
 return f
out=Path('runs/typed-pvp-slow-curriculum-2x');out.mkdir(parents=True,exist_ok=True)
venv=VecMonitor(SubprocVecEnv([make(8899+i) for i in range(2)],start_method='fork'))
model=RecurrentPPO.load('runs/typed-pvp-pool-weighted-2x-5000/policy.zip',env=venv,device='cpu');model.learning_rate=1e-4;model.batch_size=512;model.n_epochs=4
curve=[]
for chunk in range(4):
 model.learn(total_timesteps=512,reset_num_timesteps=False)
 b=model.ep_info_buffer
 if b: curve.append([int(model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
 (out/'curve.json').write_text(json.dumps(curve));print('chunk',chunk+1,'rew',round(curve[-1][1],3) if curve else None,flush=True)
model.save(out/'policy.zip');venv.close()
res={}
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
for op,nseed in [(0,10),(6,5)]:
 w=0;ds=[];ts=[];ss=[]
 for seed in range(177500,177500+nseed):
  o,info=env.reset(seed=seed,options={'opponent':op,'max_steps':H});st=None;start=np.ones((1,),dtype=bool);done=False;n=0;cd=0;ct=0
  while not done and n<260:
   a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
   o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
  w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
 res[str(op)]={'wins':w,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1)}
 print(op,res[str(op)],flush=True)
env.close();(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2))
