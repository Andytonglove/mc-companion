"""DAgger with the scripted combat teacher on student states."""
from __future__ import annotations
import numpy as np, torch
from torch import nn
from mc_rl.entity_types import type_vector
from mc_rl.imitation import _combat_teacher_action
from mc_rl.selfplay_bc import Policy
from mc_rl.typed_envs import TypedCombatEnv
L={"weapon":"iron_sword","shield":False,"armor":"none"}
m=np.load("runs/demos-snn-skeleton-arrow-1/demonstrations.npz",allow_pickle=True)
X=[np.concatenate([m["observations"],np.tile(type_vector("skeleton"),(len(m["observations"]),1))],axis=1)]
Y=[np.asarray(m["actions"],dtype=np.int64)]
def train():
 x=torch.as_tensor(np.concatenate(X),dtype=torch.float32);y=torch.as_tensor(np.concatenate(Y),dtype=torch.int64)
 model=Policy(obs_dim=170);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
 for _ in range(80):
  logits=model(x);loss=0
  for h in range(9):
   w=torch.tensor([1.0,8.0]) if h==4 else None
   loss=loss+nn.functional.cross_entropy(logits[h],y[:,h],weight=w)
  opt.zero_grad();loss.backward();opt.step()
 return model
def evalm(model,seeds):
 e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent="skeleton");w=0
 for s in seeds:
  o,info=e.reset(seed=s,options={"task":"combat","opponent":"skeleton"});n=0;term=trunc=False
  while not(term or trunc) and n<100:
   o,r,term,trunc,info=e.step(model.act(o));n+=1
  w+=int(info.get("targetHealth",20)<=0 or info.get("killConfirmed"))
 e.close();return w
seeds=[40001,40002,40003,40004,40005]
model=train();print("initial",evalm(model,seeds),flush=True)
for rnd in range(3):
 for ep in range(4):
  e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent="skeleton")
  o,info=e.reset(seed=55000+rnd*100+ep,options={"task":"combat","opponent":"skeleton"});done=False;n=0
  while not done and n<100:
   X.append(o.copy()[None,:]);Y.append(_combat_teacher_action(o[:92],"skeleton")[None,:])
   o,r,term,trunc,info=e.step(model.act(o));done=term or trunc;n+=1
  e.close()
 model=train();print("round",rnd,evalm(model,seeds),sum(len(x) for x in X),flush=True)
torch.save(model.state_dict(),"runs/typed-dagger-rule.pt")
