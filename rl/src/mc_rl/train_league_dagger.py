from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from mc_rl.selfplay_pair import RawRoleEnv

OUT=Path('runs/typed-pvp-league-dagger');OUT.mkdir(parents=True,exist_ok=True)
BC=Path('runs/bc-selfplay/bc_policy.zip');H=240;PORT=8899

def make(role,opp=None,seed=1):
    env=DummyVecEnv([lambda: RawRoleEnv(role,port=PORT,opponent_path=opp)])
    m=PPO('MlpPolicy',env,learning_rate=5e-5,n_steps=128,batch_size=64,n_epochs=6,gamma=0.99,gae_lambda=0.95,ent_coef=0.005,device='cpu',seed=seed)
    base=PPO.load(BC,device='cpu');m.policy.load_state_dict(base.policy.state_dict())
    return m,env

p0,e0=make('A',None,1);p1,e1=make('B',None,2)
p0.save(OUT/'p0.zip');p1.save(OUT/'p1.zip');e0.close();e1.close()
curve=[]
for rnd in range(2):
    ea=DummyVecEnv([lambda: RawRoleEnv('A',port=PORT,opponent_path=str(OUT/'p1.zip'))])
    p0.set_env(ea);p0.learn(total_timesteps=512,reset_num_timesteps=False);p0.save(OUT/'p0.zip');ea.close()
    eb=DummyVecEnv([lambda: RawRoleEnv('B',port=PORT,opponent_path=str(OUT/'p0.zip'))])
    p1.set_env(eb);p1.learn(total_timesteps=512,reset_num_timesteps=False);p1.save(OUT/'p1.zip');eb.close()
    curve.append({'round':rnd+1,'p0':int(p0.num_timesteps),'p1':int(p1.num_timesteps)});print(curve[-1],flush=True);(OUT/'curve.json').write_text(json.dumps(curve))
# eval p0 vs p1 self-play
e=RawRoleEnv('A',port=PORT,opponent_path=str(OUT/'p1.zip'));w=0;ds=[];ts=[];ss=[]
for seed in range(181000,181010):
    o,info=e.reset(seed=seed,options={'max_steps':H});done=False;n=0;cd=0;ct=0
    while not done and n<260:
        a,_=p0.predict(o,deterministic=True);o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
    w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
e.close();res={'wins':w,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1)}
(OUT/'eval_selfplay.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2));print('SELFPLAY',res,flush=True)
