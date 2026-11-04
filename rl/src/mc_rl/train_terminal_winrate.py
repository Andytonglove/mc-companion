from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
out=Path('runs/typed-pvp-terminal-20-5000');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-health-15-5000/policy.zip',env=env,device='cpu');model.learning_rate=1e-4
def evaluate(seeds):
    w=0; steps=0
    for seed in seeds:
        o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0;last=info['oppHealth']
        while not done and n<160:
            a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;last=info.get('oppHealth',last)
        w+=int(bool(info.get('bDied')) or last<=0);steps+=n
    return w,steps/len(seeds)
curve=[];evals=[];best=(-1,-1)
for chunk in range(10):
    env.reset()
    model._last_obs=None
    model.learn(total_timesteps=512,reset_num_timesteps=False)
    b=model.ep_info_buffer
    if b:
        curve.append([int(model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
    w,avg=evaluate(range(167811,167816))
    evals.append([int(model.num_timesteps),w,round(avg,1)])
    (out/'curve.json').write_text(json.dumps({'curve':curve,'evals':evals}))
    print('chunk',chunk+1,'wins',w,'/5','avg',round(avg,1),flush=True)
    if w>best[0]: best=(w,int(model.num_timesteps));model.save(out/'best_policy.zip')
model.save(out/'final_policy.zip')
for name,path in [('best','best_policy.zip'),('final','final_policy.zip')]:
    model=RecurrentPPO.load(str(out/path),device='cpu');w,avg=evaluate(range(167801,167811));evals.append([name,w,round(avg,1)]);model.save(out/path)
print('best',best,'eval',evals,flush=True)
(out/'curve.json').write_text(json.dumps({'curve':curve,'evals':evals}))
env.close()
