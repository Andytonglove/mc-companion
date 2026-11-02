from __future__ import annotations
import glob, json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
files=sorted(glob.glob('runs/typed-pvp-scratch-50k/ckpt/*.zip'))
rows=[]
for f in files:
 m=RecurrentPPO.load(f,device='cpu');w=0;ret=0
 for seed in range(162001,162006):
  e=TypedSelfPlayEnv(port=8899);o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0;rsum=0
  while not done and n<100:
   a,st=m.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
   o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1;rsum+=float(r)
  k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);ret+=rsum;e.close()
 rows.append({'ckpt':Path(f).name,'wins':w,'seeds':5,'mean_reward':ret/5})
 print(rows[-1],flush=True)
Path('runs/typed-pvp-scratch-50k/ckpt_eval.json').write_text(json.dumps(rows,indent=2))
