"""Evaluate the entity-attention + pointer policy on the 2v2 N-bot env."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from mc_rl.entity_pointer import EntityPointerPolicy, RecurrentEntityPointerPolicy, FlatRecurrentPointerPolicy
from mc_rl.nbot_target_env import NbotTargetEnv
from mc_rl.nvn_target_env import NvnTargetEnv

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--port',type=int,default=8920)
    p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--seed',type=int,default=210000)
    p.add_argument('--out',required=True)
    p.add_argument('--nvn',action='store_true')
    p.add_argument('--a-size',type=int,default=2)
    p.add_argument('--b-size',type=int,default=3)
    p.add_argument('--max-entities',type=int,default=4)
    p.add_argument('--b-hp',type=int,default=20)
    p.add_argument('--recurrent',action='store_true')
    p.add_argument('--flat',action='store_true')
    p.add_argument('--b-behavior',default='standard')
    p.add_argument('--b-gear',default='default')
    p.add_argument('--distance',type=float,default=3.5)
    p.add_argument('--obs-v2',action='store_true')
    p.add_argument('--ego-centric',action='store_true')
    p.add_argument('--random-sides',action='store_true')
    p.add_argument('--a-gear',default='default')
    a=p.parse_args()
    ckpt=torch.load(a.checkpoint,map_location='cpu')
    ego_centric=bool(a.ego_centric or ckpt.get('ego_centric',False))
    if a.flat:
        cls=FlatRecurrentPointerPolicy
    elif a.recurrent:
        cls=RecurrentEntityPointerPolicy
    else:
        cls=EntityPointerPolicy
    identity_size=int(ckpt.get('identity_size',0))
    model=cls(hidden=ckpt.get('hidden',128),heads=4,obs_size=ckpt.get('obs_size',334),target_n=ckpt.get('target_n',5)) if a.flat else cls(hidden=ckpt.get('hidden',128),heads=4,obs_v2=a.obs_v2,identity_size=identity_size,a2_adapter=bool(ckpt.get('a2_adapter',False)))
    model.load_state_dict(ckpt['state_dict'] if 'state_dict' in ckpt else ckpt); model.eval()
    sizes={'A':a.a_size,'B':a.b_size}
    env=NvnTargetEnv(port=a.port,sizes=sizes,obs_v2=a.obs_v2,ego_centric=ego_centric) if a.nvn else NbotTargetEnv(port=a.port)
    reset_kwargs={'options':{'sizes':sizes,'bBehavior':a.b_behavior,'aGear':a.a_gear,'bGear':a.b_gear,'distance':a.distance,'randomSides':bool(a.random_sides)}} if a.nvn else {}
    if a.nvn and a.b_hp < 20:
        reset_kwargs['options']['healths']={f'B{i}':a.b_hp for i in range(1,a.b_size+1)}
    wins=0; rows=[]
    try:
        for i in range(a.episodes):
            obs,info=env.reset(seed=a.seed+i,**reset_kwargs); done=False; steps=0
            hidden=None
            while not done and steps<240:
                use_hidden=a.recurrent or a.flat
                ident=torch.tensor([1.0,0.0]) if identity_size else None
                out=model.act(torch.as_tensor(obs,dtype=torch.float32),max_entities=a.max_entities,deterministic=True,hidden=hidden,identity=ident) if use_hidden else model.act(torch.as_tensor(obs,dtype=torch.float32),max_entities=a.max_entities,deterministic=True,identity=ident)
                act=out[0]
                if use_hidden: hidden=out[3]
                obs,_,term,trunc,info=env.step(act.numpy()); done=term or trunc; steps+=1
            win=bool(info.get('won')); wins+=int(win); rows.append({'win':win,'steps':steps,'teamHP':info.get('teamHP')})
    finally:
        env.close()
    out={'checkpoint':a.checkpoint,'episodes':a.episodes,'wins':wins,'rows':rows}
    Path(a.out).write_text(json.dumps(out,indent=2)); print(json.dumps({'checkpoint':a.checkpoint,'episodes':a.episodes,'wins':wins}))
    return 0

if __name__=='__main__': raise SystemExit(main())
