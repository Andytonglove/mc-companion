"""Collect fresh rule-teacher data on the typed env, then train BC."""
from __future__ import annotations
import numpy as np, torch
from torch import nn
from mc_rl.imitation import _combat_teacher_action
from mc_rl.selfplay_bc import Policy
from mc_rl.typed_envs import TypedCombatEnv
L={"weapon":"iron_sword","shield":False,"armor":"none"}
X=[];Y=[]
e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent="skeleton")
wins=0
for ep in range(100):
 o,info=e.reset(seed=60000+ep,options={"task":"combat","opponent":"skeleton"});n=0;term=trunc=False
 while not(term or trunc) and n<100:
  a=_combat_teacher_action(o[:92],"skeleton");X.append(o.copy());Y.append(a)
  o,r,term,trunc,info=e.step(a);n+=1
 wins+=int(info.get("targetHealth",20)<=0 or info.get("killConfirmed"))
e.close();print("teacher wins",wins,"samples",len(X),flush=True)
x=torch.as_tensor(np.asarray(X,dtype=np.float32));y=torch.as_tensor(np.asarray(Y,dtype=np.int64))
model=Policy(obs_dim=170);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
for ep in range(300):
 logits=model(x);loss=sum(nn.functional.cross_entropy(logits[h],y[:,h]) for h in range(9));opt.zero_grad();loss.backward();opt.step()
print("loss",float(loss.detach()));torch.save(model.state_dict(),"runs/typed-bc-rule.pt")
e=TypedCombatEnv("http://127.0.0.1:8890",task="combat",loadout=L,opponent="skeleton");w=0
for seed in (40001,40002,40003,40004,40005):
 o,info=e.reset(seed=seed,options={"task":"combat","opponent":"skeleton"});n=0;term=trunc=False
 while not(term or trunc) and n<100:
  o,r,term,trunc,info=e.step(model.act(o));n+=1
 k=info.get("targetHealth",20)<=0 or info.get("killConfirmed");w+=int(k);print(seed,n,info.get("targetHealth"),info.get("selfHealth"),k)
print("wins",w,"/5");e.close()
