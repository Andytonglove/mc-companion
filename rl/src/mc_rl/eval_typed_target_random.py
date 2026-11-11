"""Evaluate a RecurrentPPO checkpoint on RandomizedTypedTargetLockEnv."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from mc_rl.typed_target_lock import RandomizedTypedTargetLockEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--port', type=int, required=True)
    p.add_argument('--episodes', type=int, default=25)
    p.add_argument('--seed', type=int, default=80000)
    p.add_argument('--max-targets', type=int, default=2)
    p.add_argument('--types', default='zombie,skeleton')
    p.add_argument('--out', required=True)
    a=p.parse_args()
    model=RecurrentPPO.load(a.checkpoint, device='cpu')
    env=RandomizedTypedTargetLockEnv(port=a.port, max_targets=a.max_targets, types=tuple(a.types.split(',')))
    wins=0; rows=[]
    try:
        for i in range(a.episodes):
            obs,info=env.reset(seed=a.seed+i)
            state=None; start=np.ones((1,),dtype=bool); done=False; steps=0
            while not done and steps<100:
                action,state=model.predict(obs,state=state,episode_start=start,deterministic=True)
                start=np.zeros((1,),dtype=bool)
                obs,_,term,trunc,info=env.step(action); done=term or trunc; steps+=1
            win=info.get('alive')==0 and float(info.get('selfHealth',0) or 0)>0
            wins+=int(win); rows.append({'win':bool(win),'steps':steps,'targets':len(info.get('targets') or [])})
    finally:
        env.close()
    out={'checkpoint':a.checkpoint,'port':a.port,'episodes':a.episodes,'wins':wins,'rows':rows}
    Path(a.out).write_text(json.dumps(out,indent=2)); print(json.dumps({k:v for k,v in out.items() if k!='rows'}))
    return 0

if __name__=='__main__': raise SystemExit(main())
