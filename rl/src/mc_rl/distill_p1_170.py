"""P1 40->170 distillation: reuse pvp92_bc.npz + player type vector."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np, torch, gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.entity_types import type_vector, VECTOR_SIZE

class Dummy170(gym.Env):
    observation_space=spaces.Box(-1,1,(170,),dtype=np.float32)
    action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
    def reset(self,**kw): return np.zeros(170,dtype=np.float32),{}
    def step(self,a): return np.zeros(170,dtype=np.float32),0.0,True,False,{}

class Curve:
    pass

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='runs/p1-92-bc/pvp92_bc.npz');p.add_argument('--init',default='runs/typed-rnn-bc/rnn_bc.zip');p.add_argument('--out',default='runs/p1-170-bc');p.add_argument('--epochs',type=int,default=30);p.add_argument('--seq',type=int,default=32);p.add_argument('--batch',type=int,default=8);p.add_argument('--lr',type=float,default=1e-3)
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 z=np.load(a.data);tv=type_vector('player').astype(np.float32)
 eps=[];i=0
 while f'o{i}' in z.files:
  o92=z[f'o{i}'];eps.append((np.concatenate([o92,np.tile(tv,(len(o92),1))],axis=1),z[f'a{i}']));i+=1
 print('episodes',len(eps),'steps',sum(len(o) for o,_ in eps),'vec',tv.shape,flush=True)
 model=RecurrentPPO.load(a.init,env=DummyVecEnv([lambda:Dummy170()]),device='cpu')
 policy=model.policy;policy.train();opt=torch.optim.Adam(policy.parameters(),lr=a.lr)
 chunks=[]
 for o,act in eps:
  L=a.seq
  for st in range(0,max(1,len(o)-L+1),L):
   oo=o[st:st+L];aa=act[st:st+L]
   if len(oo)>=8:chunks.append((oo,aa))
 print('chunks',len(chunks),flush=True);rng=np.random.default_rng(240000);rows=[]
 for ep in range(a.epochs):
  tot=0;nb=0;order=rng.permutation(len(chunks))
  for bi in range(0,len(order),a.batch):
   picks=order[bi:bi+a.batch];T=max(len(chunks[j][0]) for j in picks);B=len(picks)
   O=np.zeros((T,B,170),dtype=np.float32);A=np.zeros((T,B,9),dtype=np.int64);S=np.zeros((T,B),dtype=np.float32)
   for k,j in enumerate(picks):
    oo,aa=chunks[j];O[:len(oo),k]=oo;A[:len(aa),k]=aa;S[0,k]=1
   Ot=torch.as_tensor(O);At=torch.as_tensor(A);St=torch.as_tensor(S);zeros=(torch.zeros(1,B,64),torch.zeros(1,B,64))
   dist,_=policy.get_distribution(Ot,zeros,St);lp=dist.log_prob(At.reshape(-1,9));loss=-lp.mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0);opt.step();tot+=float(loss.detach());nb+=1
  row={'epoch':ep+1,'loss':round(tot/max(nb,1),4)};rows.append(row);print(row,flush=True);(out/'bc_curve.json').write_text(json.dumps(rows,indent=2))
 model.save(out/'policy.zip')
if __name__=='__main__':main()
