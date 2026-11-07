from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from mc_rl.multi_mob_env import MultiMobEnv
from mc_rl.multi_mob_teacher import teacher_action

def main():
 p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8910);p.add_argument('--episodes',type=int,default=20);p.add_argument('--out',default='runs/multi-mob-bc');p.add_argument('--max-steps',type=int,default=220)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 data=[];wins=0;steps=0
 for ep in range(a.episodes):
  e=MultiMobEnv(port=a.port);o,info=e.reset(seed=260000+ep);e.last_targets=info.get('targets',[]);obs=[];acts=[];done=False;n=0
  while not done and n<a.max_steps:
   act=teacher_action(e);obs.append(o.copy());acts.append(act.copy())
   o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1;e.last_targets=info.get('targets',e.last_targets)
  wins+=int(info.get('alive',2)==0);steps+=n;data.append((np.asarray(obs,dtype=np.float32),np.asarray(acts,dtype=np.int64)));e.close();print('ep',ep,'win',info.get('alive',2)==0,'steps',n,'targets',info.get('targets'),flush=True)
 np.savez_compressed(out/'multi_mob_demos.npz',**{f'o{i}':o for i,(o,a) in enumerate(data)},**{f'a{i}':a for i,(o,a) in enumerate(data)})
 (out/'summary.json').write_text(json.dumps({'episodes':len(data),'wins':wins,'steps':steps},indent=2));print('wins',wins,'/',a.episodes,'steps',steps)
if __name__=='__main__':main()
