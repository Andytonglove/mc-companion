"""Collect P1 (40-d) PvP trajectories, map to 92-d, behavior-clone a 92-d RNN."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from mc_rl.env import ACTION_NVEC_COMBAT
from mc_rl.selfplay_pair import PairClient
from mc_rl.multiarena_selfplay import auto_aim
from mc_rl.selfplay_unified_env import map_observation

class Dummy92(gym.Env):
    observation_space=spaces.Box(-1,1,(92,),dtype=np.float32)
    action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
    def reset(self,**kw): return np.zeros(92,dtype=np.float32),{}
    def step(self,a): return np.zeros(92,dtype=np.float32),0.0,True,False,{}

def collect(args):
    p1=RecurrentPPO.load(args.p1,device='cpu');p0=RecurrentPPO.load(args.p0,device='cpu')
    clients=[PairClient(port=p) for p in args.ports]; eps=[];wins=0
    for ep in range(args.episodes):
        c=clients[ep%len(clients)];seed=args.seed+ep
        oA,oB,info=c.reset(seed=seed,options={'max_steps':240})
        sA=sB=None;stA=np.ones((1,),dtype=bool);stB=np.ones((1,),dtype=bool)
        obs=[];acts=[];done=False;n=0
        while not done and n<260:
            aA,sA=p1.predict(oA,state=sA,episode_start=stA,deterministic=True);stA=np.zeros((1,),dtype=bool)
            aB,sB=p0.predict(oB,state=sB,episode_start=stB,deterministic=True);stB=np.zeros((1,),dtype=bool)
            aa=auto_aim(oA,aA);ab=auto_aim(oB,aB)
            obs.append(map_observation(oA));acts.append(np.asarray(aa,dtype=np.int64))
            oA,oB,rA,rB,done,info=c.step(aa,ab);n+=1
        if info.get('bDied'): wins+=1
        eps.append((np.asarray(obs,dtype=np.float32),np.asarray(acts,dtype=np.int64)))
    for c in clients:c.close()
    return eps,wins

def train_bc(eps,args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    model=RecurrentPPO.load(args.init,env=DummyVecEnv([lambda:Dummy92()]),device='cpu')
    policy=model.policy;policy.train();opt=torch.optim.Adam(policy.parameters(),lr=args.lr)
    # chunk dataset
    chunks=[]
    for o,a in eps:
        T=len(o);L=args.seq
        for st in range(0,max(1,T-L+1),L):
            oo=o[st:st+L];aa=a[st:st+L]
            if len(oo)>=8: chunks.append((oo,aa))
    rng=np.random.default_rng(args.seed);rows=[]
    for epoch in range(args.epochs):
        tot=0;nb=0
        order=rng.permutation(len(chunks))
        for bi in range(0,len(order),args.batch):
            picks=order[bi:bi+args.batch]
            T=max(len(chunks[i][0]) for i in picks);B=len(picks)
            O=np.zeros((T,B,92),dtype=np.float32);A=np.zeros((T,B,9),dtype=np.int64);S=np.zeros((T,B),dtype=np.float32)
            for j,i in enumerate(picks):
                oo,aa=chunks[i];O[:len(oo),j]=oo;A[:len(aa),j]=aa;S[0,j]=1
            Ot=torch.as_tensor(O);At=torch.as_tensor(A);St=torch.as_tensor(S)
            zeros=(torch.zeros(1,B,64),torch.zeros(1,B,64))
            dist,_=policy.get_distribution(Ot,zeros,St)
            lp=dist.log_prob(At.reshape(-1,9));loss=-lp.mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0);opt.step();tot+=float(loss.detach());nb+=1
        row={'epoch':epoch+1,'loss':round(tot/max(nb,1),4)};rows.append(row);print(row,flush=True);(out/'bc_curve.json').write_text(json.dumps(rows,indent=2))
    model.save(out/'policy.zip');return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902,8903,8904,8905,8906');p.add_argument('--episodes',type=int,default=40);p.add_argument('--p1',default='artifacts/dual-rppo/p1-fixedpool-20k.zip');p.add_argument('--p0',default='artifacts/dual-rppo/p0-knight-attack-20k.zip');p.add_argument('--init',default='runs/combat-snn-skeleton-arrow-final/policy.zip');p.add_argument('--out',default='runs/p1-92-bc');p.add_argument('--seq',type=int,default=32);p.add_argument('--batch',type=int,default=8);p.add_argument('--epochs',type=int,default=40);p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--seed',type=int,default=230000);p.add_argument('--data',default=None)
    a=p.parse_args();a.ports=[int(x) for x in a.ports.split(',')]
    Path(a.out).mkdir(parents=True,exist_ok=True)
    if a.data:
        z=np.load(a.data);eps=[];i=0
        while f'o{i}' in z.files: eps.append((z[f'o{i}'],z[f'a{i}']));i+=1
        wins=-1
    else:
        eps,wins=collect(a)
    print('data',len(eps),'wins',wins,'steps',sum(len(x[0]) for x in eps),flush=True)
    if not a.data: np.savez_compressed(Path(a.out)/'pvp92_bc.npz',**{f'o{i}':o for i,(o,act) in enumerate(eps)},**{f'a{i}':act for i,(o,act) in enumerate(eps)})
    train_bc(eps,a)
if __name__=='__main__':main()
