"""DAgger for the 2v2 NbotTargetEnv (334 obs)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from mc_rl.entity_pointer import EntityPointerPolicy, RecurrentEntityPointerPolicy
from mc_rl.nbot_target_env import NbotTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--init',required=True)
    p.add_argument('--port',type=int,default=8920)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed',type=int,default=720000)
    p.add_argument('--max-steps',type=int,default=120)
    p.add_argument('--recurrent',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    ck=torch.load(a.init,map_location='cpu')
    cls=RecurrentEntityPointerPolicy if a.recurrent else EntityPointerPolicy
    m=cls(hidden=ck.get('hidden',128),heads=4); m.load_state_dict(ck['state_dict']); m.eval()
    env=NbotTargetEnv(port=a.port); obs_rows=[]; act_rows=[]; ep_rows=[]
    for ep in range(a.episodes):
        obs,info=env.reset(seed=a.seed+ep); done=False; k=0; hidden=None
        while not done and k<a.max_steps:
            teacher=env.last_teacher_action
            obs_rows.append(np.asarray(obs,dtype=np.float32)); act_rows.append(teacher.astype(np.int64)); ep_rows.append(ep)
            if a.recurrent:
                action,_,_,hidden=m.act(torch.as_tensor(obs,dtype=torch.float32),max_entities=4,deterministic=True,hidden=hidden)
            else:
                action,_,_=m.act(torch.as_tensor(obs,dtype=torch.float32),max_entities=4,deterministic=True)
            obs,_,term,trunc,info=env.step(action.numpy()); done=term or trunc; k+=1
    env.close()
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,observations=np.asarray(obs_rows,dtype=np.float32),actions=np.asarray(act_rows,dtype=np.int64),episodeIds=np.asarray(ep_rows,dtype=np.int64))
    print(json.dumps({'episodes':a.episodes,'samples':len(obs_rows)}))
    return 0

if __name__=='__main__': raise SystemExit(main())
