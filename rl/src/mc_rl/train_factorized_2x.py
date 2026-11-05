from __future__ import annotations
import json, numpy as np, gymnasium as gym
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.factorized_actions import FactorizedCombatEnv

H=240
W=np.array([0.5,0.2,0.1,0.1,0.1])
class P(gym.Wrapper):
    def reset(self, **kwargs):
        opts=dict(kwargs.pop('options',None) or {})
        if 'opponent' not in opts: opts['opponent']=int(self.np_random.choice(len(W),p=W))
        opts.setdefault('max_steps',H)
        return self.env.reset(options=opts,**kwargs)
def make(port):
    def f(): return P(FactorizedCombatEnv(TypedSelfPlayEnv(port=port)))
    return f
out=Path('runs/typed-pvp-factorized-2x-5k');out.mkdir(parents=True,exist_ok=True)
venv=VecMonitor(SubprocVecEnv([make(8899+i) for i in range(2)],start_method='fork'))
model=RecurrentPPO('MlpLstmPolicy',venv,learning_rate=3e-4,n_steps=256,batch_size=256,n_epochs=4,gamma=0.99,gae_lambda=0.95,ent_coef=0.01,verbose=0,device='cpu',seed=42)
curve=[]
for chunk in range(10):
    model.learn(total_timesteps=512,reset_num_timesteps=False)
    b=model.ep_info_buffer
    if b: curve.append([int(model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
    (out/'curve.json').write_text(json.dumps(curve)); print('chunk',chunk+1,'steps',int(model.num_timesteps),'rew',round(curve[-1][1],3) if curve else None,flush=True)
model.save(out/'policy.zip');venv.close()

def ev(opponents):
    res={};env=FactorizedCombatEnv(TypedSelfPlayEnv(port=8899))
    for op,nseed in opponents:
        wins=0;ds=[];ts=[];ss=[];combat=[0,0,0];moves=[0]*6
        for seed in range(178300,178300+nseed):
            o,info=env.reset(seed=seed,options={'opponent':op,'max_steps':H});st=None;start=np.ones((1,),dtype=bool);done=False;n=0;cd=0;ct=0
            while not done and n<260:
                a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
                arr=np.asarray(a).reshape(-1);combat[int(arr[1])]+=1;moves[int(arr[0])]+=1
                o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
            wins+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
        res[str(op)]={'wins':wins,'n':nseed,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'combat':combat,'moves':moves}
        print(op,res[str(op)],flush=True)
    env.close();return res
res=ev([(0,10),(1,5),(2,5),(3,5),(4,5)])
(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2))
