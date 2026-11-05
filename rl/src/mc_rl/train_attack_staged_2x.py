from __future__ import annotations
import json, numpy as np, gymnasium as gym
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import MaskablePPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.factorized_actions import FactorizedCombatEnv
from mc_rl.attack_staged import StagedAttackEnv

H=240; A=2000; M=4000
W=np.array([0.5,0.2,0.1,0.1,0.1])
class P(gym.Wrapper):
    def reset(self, **kwargs):
        opts=dict(kwargs.pop('options',None) or {})
        if 'opponent' not in opts: opts['opponent']=int(self.np_random.choice(len(W),p=W))
        opts.setdefault('max_steps',H)
        return self.env.reset(options=opts,**kwargs)
def make(port):
    def f(): return P(StagedAttackEnv(FactorizedCombatEnv(TypedSelfPlayEnv(port=port)),stage_attack=A,stage_mix=M))
    return f
out=Path('runs/typed-pvp-attack-staged-2x');out.mkdir(parents=True,exist_ok=True)
venv=VecMonitor(SubprocVecEnv([make(8899+i) for i in range(2)],start_method='fork'))
model=MaskablePPO('MlpPolicy',venv,learning_rate=3e-4,n_steps=256,batch_size=256,n_epochs=4,gamma=0.99,gae_lambda=0.95,ent_coef=0.02,verbose=0,device='cpu',seed=11)
curve=[]
for chunk in range(12):
    model.learn(total_timesteps=512,reset_num_timesteps=False)
    b=model.ep_info_buffer
    if b: curve.append([int(model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
    (out/'curve.json').write_text(json.dumps(curve)); print('chunk',chunk+1,'steps',int(model.num_timesteps),'rew',round(curve[-1][1],3) if curve else None,flush=True)
model.save(out/'policy.zip');venv.close()

def ev(opponents):
    res={};env=StagedAttackEnv(FactorizedCombatEnv(TypedSelfPlayEnv(port=8899)),stage_attack=0,stage_mix=0)
    for op,nseed in opponents:
        wins=0;ds=[];ts=[];ss=[];cb=[0,0,0];mb=[0]*6
        for seed in range(179100,179100+nseed):
            o,info=env.reset(seed=seed,options={'opponent':op,'max_steps':H});done=False;n=0;cd=0;ct=0
            while not done and n<260:
                a,_=model.predict(o,deterministic=True,action_masks=env.action_masks())
                arr=np.asarray(a).reshape(-1);cb[int(arr[1])]+=1;mb[int(arr[0])]+=1
                o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
            wins+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
        res[str(op)]={'wins':wins,'n':nseed,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'combat':cb,'moves':mb}
        print(op,res[str(op)],flush=True)
    env.close();return res
res=ev([(0,10),(1,5),(2,5),(4,5)])
(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2))
