from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv
out=Path('runs/typed-pvp-damage1-20-5000');out.mkdir(parents=True,exist_ok=True)
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=RecurrentPPO.load('runs/typed-pvp-health-15-5000/policy.zip',env=env,device='cpu');model.learning_rate=1e-4
def evaluate(seeds):
    dealt=[];taken=[];wins=[];steps=[]
    for seed in seeds:
        o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0;lastB=info['oppHealth'];minB=lastB;lastA=info['selfHealth'];minA=lastA
        while not done and n<160:
            a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1
            lastB=info.get('oppHealth',lastB);minB=min(minB,lastB);lastA=info.get('selfHealth',lastA);minA=min(minA,lastA)
        wins.append(int(bool(info.get('bDied')) or lastB<=0));dealt.append(20-minB);taken.append(20-minA);steps.append(n)
    return float(np.mean(dealt)),float(np.mean(taken)),int(sum(wins)),float(np.mean(steps))
curve=[];evals=[];best=(-1,-1)
for chunk in range(10):
    env.reset();model._last_obs=None
    model.learn(total_timesteps=512,reset_num_timesteps=False)
    b=model.ep_info_buffer
    if b: curve.append([int(model.num_timesteps),float(np.mean([x['r'] for x in b])),float(np.mean([x['l'] for x in b]))])
    d,t,w,s=evaluate(range(167811,167816))
    evals.append([int(model.num_timesteps),round(d,1),round(t,1),w,round(s,1)])
    (out/'curve.json').write_text(json.dumps({'curve':curve,'evals':evals}))
    print('chunk',chunk+1,'dmg',round(d,1),'taken',round(t,1),'rate',round((d-1.0*t)/max(s,1.0),2),'wins',w,'/5',flush=True)
    score=(d-1.0*t)/max(s,1.0)
    if score>best[0]: best=(score,int(model.num_timesteps));model.save(out/'best_policy.zip')
model.save(out/'final_policy.zip')
for name,path in [('best','best_policy.zip'),('final','final_policy.zip')]:
    model=RecurrentPPO.load(str(out/path),device='cpu');d,t,w,s=evaluate(range(167801,167811));evals.append([name,round(d,1),round(t,1),w,round(s,1)]);model.save(out/path)
print('best',best,'eval',evals,flush=True)
(out/'curve.json').write_text(json.dumps({'curve':curve,'evals':evals}))
env.close()
