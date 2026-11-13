"""Trace teacher vs BC action on the same 1v2 episode (teacher-driven rollout)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from mc_rl.entity_pointer import EntityPointerPolicy
from mc_rl.nvn_target_env import NvnTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--port',type=int,default=8930)
    p.add_argument('--a-size',type=int,default=1)
    p.add_argument('--b-size',type=int,default=2)
    p.add_argument('--b-hp',type=int,default=12)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--seed',type=int,default=580000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu'); m=EntityPointerPolicy(hidden=ck.get('hidden',128),heads=4)
    m.load_state_dict(ck['state_dict']); m.eval()
    env=NvnTargetEnv(port=a.port,sizes={'A':a.a_size,'B':a.b_size})
    opts={'sizes':{'A':a.a_size,'B':a.b_size},'maxSteps':a.steps}
    if a.b_hp<20: opts['healths']={f'B{i}':a.b_hp for i in range(1,a.b_size+1)}
    obs,info=env.reset(seed=a.seed,options=opts)
    rows=[]; first=None
    for step in range(a.steps):
        teacher=env.last_teacher_action.astype(int).tolist()
        model,_,_=m.act(torch.as_tensor(obs,dtype=torch.float32),max_entities=7,deterministic=True)
        pred=model.numpy().astype(int).tolist()
        mismatch=pred!=teacher
        row={'step':step,'teacher':teacher,'model':pred,'mismatch':mismatch,'hp':env.team_hp}
        rows.append(row)
        if mismatch and first is None:
            first=row
        # follow the teacher so the next state matches what the teacher would visit
        obs,_,term,trunc,info=env.step(np.asarray(teacher,dtype=np.int64))
        if term or trunc: break
    env.close()
    Path(a.out).write_text(json.dumps({'first_mismatch':first,'rows':rows},indent=2))
    print(json.dumps({'first_mismatch':first,'steps':len(rows)}))
    return 0

if __name__=='__main__': raise SystemExit(main())
