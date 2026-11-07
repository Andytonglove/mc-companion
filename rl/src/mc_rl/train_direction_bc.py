from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch, gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO
from mc_rl.env import ACTION_NVEC_COMBAT

class Dummy92(gym.Env):
    observation_space=spaces.Box(-1,1,(92,),dtype=np.float32)
    action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
    def reset(self,**kw):return np.zeros(92,dtype=np.float32),{}
    def step(self,a):return np.zeros(92,dtype=np.float32),0.0,True,False,{}

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='runs/direction-bc/demos.npz');p.add_argument('--init',default='runs/combat-snn-skeleton-arrow-final/policy.zip');p.add_argument('--out',default='runs/direction-bc');p.add_argument('--epochs',type=int,default=30);p.add_argument('--seq',type=int,default=32);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=1e-3)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);z=np.load(a.data);eps=[];i=0
 while f'o{i}' in z.files:eps.append((z[f'o{i}'],z[f'a{i}']));i+=1
 print('episodes',len(eps),'steps',sum(len(o) for o,_ in eps),flush=True)
 model=RecurrentPPO.load(a.init,env=DummyVecEnv([lambda:Dummy92()]),device='cpu');pol=model.policy;pol.train();opt=torch.optim.Adam(pol.parameters(),lr=a.lr)
 chunks=[]
 for o,act in eps:
  L=a.seq
  for st in range(0,max(1,len(o)-L+1),L):
   oo=o[st:st+L];aa=act[st:st+L]
   if len(oo)>=8:chunks.append((oo,aa))
 rng=np.random.default_rng(290000);rows=[]
 for ep in range(a.epochs):
  tot=0;nb=0;order=rng.permutation(len(chunks))
  for bi in range(0,len(order),a.batch):
   picks=order[bi:bi+a.batch];T=max(len(chunks[j][0]) for j in picks);B=len(picks)
   O=np.zeros((T,B,92),dtype=np.float32);A=np.zeros((T,B,9),dtype=np.int64);S=np.zeros((T,B),dtype=np.float32)
   for k,j in enumerate(picks):
    oo,aa=chunks[j];O[:len(oo),k]=oo;A[:len(aa),k]=aa;S[0,k]=1
   Ot=torch.as_tensor(O);At=torch.as_tensor(A);St=torch.as_tensor(S);zeros=(torch.zeros(1,B,64),torch.zeros(1,B,64))
   dist,_=pol.get_distribution(Ot,zeros,St);lp=dist.log_prob(At.reshape(-1,9));loss=-lp.mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(pol.parameters(),1.0);opt.step();tot+=float(loss.detach());nb+=1
  row={'epoch':ep+1,'loss':round(tot/max(nb,1),4)};rows.append(row);print(row,flush=True);(out/'bc_curve.json').write_text(json.dumps(rows,indent=2))
 model.save(out/'policy.zip')
if __name__=='__main__':main()
