from __future__ import annotations
import argparse, numpy as np
from pathlib import Path
from mc_rl.imitation import _combat_teacher_action
from mc_rl.typed_envs import TypedCombatEnv
p=argparse.ArgumentParser();p.add_argument('--opponent',default='zombie');p.add_argument('--episodes',type=int,default=100);p.add_argument('--seed',type=int,default=80000);a=p.parse_args()
L={"weapon":"iron_sword","shield":False,"armor":"none"}
obs=[];act=[];ids=[]
e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent=a.opponent);wins=0
for ep in range(a.episodes):
 o,info=e.reset(seed=a.seed+ep,options={"task":"combat","opponent":a.opponent});n=0;term=trunc=False
 while not(term or trunc) and n<100:
  x=_combat_teacher_action(o[:92],a.opponent);obs.append(o.copy());act.append(x);ids.append(f"ep-{ep}")
  o,r,term,trunc,info=e.step(x);n+=1
 wins+=int(info.get("targetHealth",20)<=0 or info.get("killConfirmed"))
e.close();d=Path(f"runs/typed-rnn-demos-{a.opponent}");d.mkdir(parents=True,exist_ok=True)
np.savez_compressed(d/"demonstrations.npz",observations=np.asarray(obs,dtype=np.float32),actions=np.asarray(act,dtype=np.int64),episodeIds=np.asarray(ids))
print("wins",wins,"/",a.episodes,"samples",len(obs))
