from __future__ import annotations
import numpy as np
from pathlib import Path
from mc_rl.imitation import _combat_teacher_action
from mc_rl.typed_envs import TypedCombatEnv
L={"weapon":"iron_sword","shield":False,"armor":"none"}
obs=[];act=[];ids=[]
e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent="skeleton")
wins=0
for ep in range(100):
 o,info=e.reset(seed=70000+ep,options={"task":"combat","opponent":"skeleton"});n=0;term=trunc=False
 while not(term or trunc) and n<100:
  a=_combat_teacher_action(o[:92],"skeleton");obs.append(o.copy());act.append(a);ids.append(f"ep-{ep}")
  o,r,term,trunc,info=e.step(a);n+=1
 wins+=int(info.get("targetHealth",20)<=0 or info.get("killConfirmed"))
e.close();Path("runs/typed-rnn-demos").mkdir(parents=True,exist_ok=True)
np.savez_compressed("runs/typed-rnn-demos/demonstrations.npz",observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(act,dtype=np.int64),episodeIds=np.asarray(ids))
print("wins",wins,"/100 samples",len(obs))
