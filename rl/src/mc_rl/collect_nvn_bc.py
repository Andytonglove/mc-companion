"""Collect 577-d token demos from the dynamic-roster scripted teacher."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from mc_rl.nvn_target_env import NvnTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8930)
    p.add_argument('--episodes',type=int,default=20)
    p.add_argument('--a-size',type=int,default=2)
    p.add_argument('--b-size',type=int,default=3)
    p.add_argument('--seed',type=int,default=220000)
    p.add_argument('--max-steps',type=int,default=240)
    p.add_argument('--b-hp',type=int,default=20)
    p.add_argument('--b-behavior',default='standard')
    p.add_argument('--b-gear',default='default')
    p.add_argument('--distance',type=float,default=3.5)
    p.add_argument('--obs-v2',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    sizes={'A':a.a_size,'B':a.b_size}
    env=NvnTargetEnv(port=a.port,sizes=sizes,obs_v2=a.obs_v2)
    obs_rows=[]; act_rows=[]; ep_rows=[]
    try:
        for ep in range(a.episodes):
            opts={'sizes':sizes,'controllers':{'A1':'scripted'},'bBehavior':a.b_behavior,'bGear':a.b_gear,'distance':a.distance}
            if a.b_hp < 20:
                opts['healths']={f'B{i}':a.b_hp for i in range(1,a.b_size+1)}
            obs,info=env.reset(seed=a.seed+ep,options=opts)
            done=False; steps=0
            while not done and steps<a.max_steps:
                action=env.last_teacher_action
                obs_rows.append(np.asarray(obs,dtype=np.float32)); act_rows.append(np.asarray(action,dtype=np.int64)); ep_rows.append(ep)
                obs,_,term,trunc,info=env.step(action); done=term or trunc; steps+=1
    finally:
        env.close()
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,observations=np.asarray(obs_rows,dtype=np.float32),actions=np.asarray(act_rows,dtype=np.int64),episodeIds=np.asarray(ep_rows,dtype=np.int64))
    print(json.dumps({'episodes':a.episodes,'samples':len(obs_rows),'obs_dim':577,'sizes':sizes}))
    return 0

if __name__=='__main__': raise SystemExit(main())
