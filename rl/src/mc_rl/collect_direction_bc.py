from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from mc_rl.env import _validate_combat_loadout
from mc_rl.mask import MaskedCombatEnv
from mc_rl.direction_teacher import direction_teacher

def main():
 p=argparse.ArgumentParser();p.add_argument('--url',default='http://127.0.0.1:8890');p.add_argument('--opponent',default='skeleton');p.add_argument('--episodes',type=int,default=30);p.add_argument('--out',default='runs/direction-bc');p.add_argument('--max-steps',type=int,default=100)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);load=_validate_combat_loadout({'weapon':'iron_sword','shield':False,'armor':'none'})
 data=[];wins=0;steps=0
 for ep in range(a.episodes):
  e=MaskedCombatEnv(a.url,task='combat',loadout=load);o,info=e.reset(seed=280000+ep,options={'task':'combat','opponent':a.opponent});obs=[];acts=[];done=False;n=0
  while not done and n<a.max_steps:
   act=direction_teacher(o);obs.append(o.copy());acts.append(act.copy());o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1
  ok=bool(info.get('killConfirmed') or info.get('reason')=='kill');wins+=int(ok);steps+=n;data.append((np.asarray(obs,dtype=np.float32),np.asarray(acts,dtype=np.int64)));e.close();print('ep',ep,'win',ok,'steps',n,flush=True)
 np.savez_compressed(out/'demos.npz',**{f'o{i}':o for i,(o,x) in enumerate(data)},**{f'a{i}':x for i,(o,x) in enumerate(data)});(out/'summary.json').write_text(json.dumps({'episodes':len(data),'wins':wins,'steps':steps,'opponent':a.opponent},indent=2));print('wins',wins,'/',a.episodes)
if __name__=='__main__':main()
