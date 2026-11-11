"""Evaluate a 334-d target-head learner vs a frozen opponent on the 2-bot bridge."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from mc_rl.two_bot_target_env import TwoBotTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--opponent',required=True)
    p.add_argument('--port',type=int,default=8899)
    p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--seed',type=int,default=90000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    model=RecurrentPPO.load(a.checkpoint,device='cpu')
    env=TwoBotTargetEnv(port=a.port,opponent_path=a.opponent)
    wins=0; rows=[]
    try:
        for i in range(a.episodes):
            obs,info=env.reset(seed=a.seed+i)
            state=None; start=np.ones((1,),dtype=bool); done=False; steps=0
            while not done and steps<120:
                action,state=model.predict(obs,state=state,episode_start=start,deterministic=True)
                start=np.zeros((1,),dtype=bool)
                obs,_,term,trunc,info=env.step(action); done=term or trunc; steps+=1
            win=bool(info.get('bDied')) or float(info.get('oppHealth',20) or 20)<=0
            wins+=int(win); rows.append({'win':bool(win),'steps':steps,'selfHP':info.get('selfHealth'),'oppHP':info.get('oppHealth')})
    finally:
        env.close()
    out={'checkpoint':a.checkpoint,'opponent':a.opponent,'episodes':a.episodes,'wins':wins,'rows':rows}
    Path(a.out).write_text(json.dumps(out,indent=2)); print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
    return 0

if __name__=='__main__': raise SystemExit(main())
