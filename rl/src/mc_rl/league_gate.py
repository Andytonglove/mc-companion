"""League gate: candidate RPPO must beat the DAgger anchor."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO
from mc_rl.selfplay_pair import PairClient
from mc_rl.multiarena_selfplay import auto_aim

class RP:
    def __init__(self,path): self.m=RecurrentPPO.load(path,device='cpu');self.st=None;self.start=np.ones((1,),dtype=bool)
    def act(self,o):
        a,self.st=self.m.predict(o,state=self.st,episode_start=self.start,deterministic=True);self.start=np.zeros((1,),dtype=bool);return auto_aim(o,a)
    def reset(self): self.st=None;self.start=np.ones((1,),dtype=bool)
class PP:
    def __init__(self,path): self.m=PPO.load(path,device='cpu')
    def act(self,o): return np.asarray(self.m.predict(o,deterministic=True)[0]).reshape(-1)
    def reset(self): pass

def eval_candidate(candidate_path, anchor_path, port=8899, seeds=20, seed0=185000):
    cand=RP(candidate_path);anchor=PP(anchor_path);c=PairClient(port=port)
    wins=0;ds=[];ts=[];ss=[]
    for seed in range(seed0,seed0+seeds):
        oA,oB,info=c.reset(seed=seed,options={'max_steps':240});cand.reset();done=False;n=0;cd=0;ct=0
        while not done and n<260:
            aA=cand.act(oA);aB=anchor.act(oB)
            oA,oB,rA,rB,done,info=c.step(aA,aB);n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
        wins+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
    c.close()
    return {'candidate':str(candidate_path),'anchor':str(anchor_path),'seeds':seeds,'wins':wins,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'passed':wins>=seeds*0.6}

if __name__=='__main__':
    cand=sys.argv[1];anchor=sys.argv[2]
    print(json.dumps(eval_candidate(cand,anchor),indent=2))
