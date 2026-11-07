from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.pvp_direction_teacher import pvp_direction_teacher

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8899);p.add_argument('--episodes',type=int,default=20);p.add_argument('--out',default='runs/pvp-direction-bc');p.add_argument('--max-steps',type=int,default=240)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);data=[];wins=0;steps=0
 for ep in range(a.episodes):
  e=SelfPlayEnv(port=a.port);o,info=e.reset(seed=300000+ep);obs=[];acts=[];done=False;n=0
  while not done and n<a.max_steps:
   act=pvp_direction_teacher(o);obs.append(o.copy());acts.append(act.copy());o,r,done,trunc,info=e.step(act);n+=1
  ok=bool(info.get('bDied'));wins+=int(ok);steps+=n;data.append((np.asarray(obs,dtype=np.float32),np.asarray(acts,dtype=np.int64)));e.close();print('ep',ep,'win',ok,'steps',n,flush=True)
 np.savez_compressed(out/'demos.npz',**{f'o{i}':o for i,(o,x) in enumerate(data)},**{f'a{i}':x for i,(o,x) in enumerate(data)});(out/'summary.json').write_text(json.dumps({'episodes':len(data),'wins':wins,'steps':steps},indent=2));print('wins',wins,'/',a.episodes)
if __name__=='__main__':main()
