"""Evaluate the bridge's scripted A1 baseline in 2v2 (no learned actions)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from mc_rl.nbot_target_env import NbotTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8920)
    p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--seed',type=int,default=110000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    env=NbotTargetEnv(port=a.port)
    wins=0; rows=[]
    try:
        for i in range(a.episodes):
            obs,info=env.reset(seed=a.seed+i); done=False; steps=0
            while not done and steps<240:
                mask=env.action_masks()
                target=int(np.flatnonzero(mask)[0]) if mask.any() else 0
                action=np.zeros(8,dtype=np.int64); action[0]=target; action[3]=1
                obs,reward,term,trunc,info=env.step(action); done=term or trunc; steps+=1
            win=bool(info.get('won')) or bool(info.get('bTeamWiped'))
            wins+=int(win); rows.append({'win':bool(win),'steps':steps,'teamHP':info.get('teamHP')})
    finally:
        env.close()
    out={'episodes':a.episodes,'wins':wins,'rows':rows}
    Path(a.out).write_text(json.dumps(out,indent=2)); print(json.dumps({'episodes':a.episodes,'wins':wins}))
    return 0

if __name__=='__main__': raise SystemExit(main())
