import sys;sys.path.insert(0,'src')
import numpy as np, torch
from stable_baselines3 import PPO
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.selfplay_unified_env import SelfPlayUnifiedEnv, map_observation
from mc_rl.selfplay_bc import Policy
from torch import nn
teacher=PPO.load('runs/combat-selfplay-full20-bcppo/policy.zip',device='cpu')
obs_rows=[];act_rows=[];ok=0
for ep in range(60):
 e=SelfPlayEnv(port=8899);o,info=e.reset(seed=70000+ep);buf=[];done=False;n=0
 while not done and n<300:
  a,_=teacher.predict(o,deterministic=True);buf.append((o.copy(),a.copy()));o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1
 if info.get('bDied'):
  ok+=1
  for x,a in buf: obs_rows.append(map_observation(x));act_rows.append(a)
 e.close()
print('episodes',60,'teacher wins',ok,'samples',len(obs_rows))
x=torch.as_tensor(np.asarray(obs_rows,dtype=np.float32));y=torch.as_tensor(np.asarray(act_rows,dtype=np.int64))
m=Policy(obs_dim=92);opt=torch.optim.Adam(m.parameters(),lr=1e-3)
for ep in range(100):
 logits=m(x);loss=sum(nn.functional.cross_entropy(logits[i],y[:,i]) for i in range(9));opt.zero_grad();loss.backward();opt.step()
 if (ep+1)%20==0: print('epoch',ep+1,round(float(loss.detach()),3))
torch.save(m.state_dict(),'runs/selfplay-bc92-distill-full20.pt')
# eval
w=0
for i in range(10):
 e=SelfPlayUnifiedEnv(port=8899);o,info=e.reset(seed=80000+i);done=False;n=0
 while not done and n<300:
  o,r,term,trunc,info=e.step(m.act(o));done=term or trunc;n+=1
 w+=int(info.get('bDied',False));e.close()
print('BC92 distill eval wins',w,'/10')
