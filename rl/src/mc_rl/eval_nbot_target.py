"""Evaluate a learned 334-d target-head policy in the 2v2 N-bot env."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from mc_rl.nbot_target_env import NbotTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--port',type=int,default=8920)
    p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--seed',type=int,default=160000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    model=RecurrentPPO.load(a.checkpoint,device='cpu'); env=NbotTargetEnv(port=a.port)
    wins=0; rows=[]
    try:
        for i in range(a.episodes):
            obs,info=env.reset(seed=a.seed+i); state=None; start=np.ones((1,),dtype=bool); done=False; steps=0
            while not done and steps<240:
                act,state=model.predict(obs,state=state,episode_start=start,deterministic=True); start=np.zeros((1,),dtype=bool)
                obs,_,term,trunc,info=env.step(act); done=term or trunc; steps+=1
            win=bool(info.get('won')) or bool(info.get('bTeamWiped'))
            wins+=int(win); rows.append({'win':bool(win),'steps':steps,'teamHP':info.get('teamHP')})
    finally:
        env.close()
    out={'checkpoint':a.checkpoint,'episodes':a.episodes,'wins':wins,'rows':rows}
    Path(a.out).write_text(json.dumps(out,indent=2)); print(json.dumps({'checkpoint':a.checkpoint,'episodes':a.episodes,'wins':wins}))
    return 0

if __name__=='__main__': raise SystemExit(main())
