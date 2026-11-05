from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from mc_rl.selfplay_pair import FactorizedRoleEnv

PORT=8899; H=240
out=Path('runs/typed-pvp-selfplay-knight-2x');out.mkdir(parents=True,exist_ok=True)
def env(role, opp=None):
    return DummyVecEnv([lambda: FactorizedRoleEnv(role,port=PORT,opponent_path=opp)])
p0=PPO('MlpPolicy',env('A'),learning_rate=3e-4,n_steps=256,batch_size=128,n_epochs=10,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,verbose=0,device='cpu',seed=1)
p1=PPO('MlpPolicy',env('B'),learning_rate=3e-4,n_steps=256,batch_size=128,n_epochs=10,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,verbose=0,device='cpu',seed=2)
p0.save(out/'p0.zip');p1.save(out/'p1.zip')
curve=[]
for rnd in range(4):
    ea=env('A',str(out/'p1.zip'));p0.set_env(ea)
    p0.learn(total_timesteps=512,reset_num_timesteps=False)
    p0.save(out/'p0.zip');ea.close()
    eb=env('B',str(out/'p0.zip'));p1.set_env(eb)
    p1.learn(total_timesteps=512,reset_num_timesteps=False)
    p1.save(out/'p1.zip');eb.close()
    curve.append({'round':rnd+1,'p0':int(p0.num_timesteps),'p1':int(p1.num_timesteps)})
    print(curve[-1],flush=True)
    (out/'curve.json').write_text(json.dumps(curve))
# evaluate p0 vs frozen p1 on independent seeds
ev_env=FactorizedRoleEnv('A',port=PORT,opponent_path=str(out/'p1.zip'))
w=0;ds=[];ts=[];ss=[]
for seed in range(178500,178510):
    o,info=ev_env.reset(seed=seed,options={'max_steps':H});done=False;n=0;cd=0;ct=0
    while not done and n<260:
        a,_=p0.predict(o,deterministic=True)
        o,r,term,trunc,info=ev_env.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
    w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
ev_env.close()
res={'wins':w,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1)}
(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2))
print('EVAL',res,flush=True)
