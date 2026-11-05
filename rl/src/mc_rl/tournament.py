"""Parallel multi-arena tournament collector over the self-play bridges."""
from __future__ import annotations
import json, time, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
import numpy as np
from stable_baselines3 import PPO
from mc_rl.selfplay_pair import PairClient
from mc_rl.teacher40 import teacher_action40

class Policy:
    def __init__(self, name: str, kind: str, model=None, seed=0):
        self.name=name; self.kind=kind; self.model=model; self.rng=np.random.RandomState(seed)
    def act(self, obs):
        if self.kind=='teacher': return teacher_action40(obs)
        if self.kind=='random': return self.rng.randint(0,np.array([3,3,7,3,2,2,2,2,3]))
        a,_=self.model.predict(obs,deterministic=True); return np.asarray(a).reshape(-1)

def load_pool(root='.'):
    root=Path(root); pols=[Policy('teacher','teacher')]
    bc=root/'runs/bc-selfplay/bc_policy.zip'
    if bc.exists(): pols.append(Policy('dagger','ppo',PPO.load(bc,device='cpu')))
    for n in ('p0','p1'):
        p=root/f'runs/typed-pvp-league-dagger/{n}.zip'
        if p.exists(): pols.append(Policy(n,'ppo',PPO.load(p,device='cpu')))
    pols.append(Policy('random','random',seed=7))
    return pols

class Match:
    def __init__(self, arena: int, port: int, pool: list[Policy], seed: int):
        self.arena=arena; self.client=PairClient(port=port); self.pool=pool; self.rng=random.Random(seed); self.pair=[]
        self.reset(seed)
    def reset(self,seed=None,keep=None):
        if keep is not None:
            other=self.rng.choice([p for p in self.pool if p is not keep])
            if self.pair and self.pair[0] is keep: self.pair=[keep,other]
            else: self.pair=[other,keep]
        else:
            self.pair=self.rng.sample(self.pool,2)
        self.obsA,self.obsB,self.info=self.client.reset(seed=seed,options={'max_steps':240})
        self.steps=0;self.done=False
    def rotate(self,winner):
        if winner is None:
            self.reset()
            return
        keep=self.pair[0] if self.pair[0].name==winner else self.pair[1]
        self.reset(keep=keep)
    def actions(self):
        return self.pair[0].act(self.obsA), self.pair[1].act(self.obsB)
    def finish(self):
        info=self.info
        if info.get('bDied') and not info.get('aDied'): return self.pair[0].name
        if info.get('aDied') and not info.get('bDied'): return self.pair[1].name
        return None

def collect(ports, steps=1200, out_dir='runs/tournament', seed=300000, pool_root='.'):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    pool=load_pool(pool_root)
    matches=[Match(i,p,pool,seed+i) for i,p in enumerate(ports)]
    data={'obsA':[],'actA':[],'rewA':[],'obsB':[],'actB':[],'rewB':[],'done':[],'aPolicy':[],'bPolicy':[]}
    wins={p.name:0 for p in pool}; matches_played=0; errors=0
    start=time.perf_counter(); produced=0
    with ThreadPoolExecutor(max_workers=len(ports)) as ex:
        while produced<steps:
            jobs=[]; meta=[]
            for m in matches:
                if m.done: m.reset(seed+produced+m.arena)
                aA,aB=m.actions();jobs.append((m,aA,aB))
            def run(job):
                m,aA,aB=job
                try: return m.client.step(aA,aB)
                except Exception as e: return ('ERR',str(e))
            results=list(ex.map(run,jobs))
            for (m,aA,aB),res in zip(jobs,results):
                if isinstance(res,tuple) and len(res)==2 and isinstance(res[0],str) and res[0]=='ERR':
                    errors+=1; data['done'].append(True); m.done=True; continue
                obsA,obsB,rA,rB,done,info=res
                data['obsA'].append(m.obsA);data['actA'].append(np.asarray(aA));data['rewA'].append(rA);data['aPolicy'].append(m.pair[0].name)
                data['obsB'].append(m.obsB);data['actB'].append(np.asarray(aB));data['rewB'].append(rB);data['bPolicy'].append(m.pair[1].name)
                data['done'].append(bool(done));produced+=1;m.steps+=1
                m.obsA,m.obsB,m.info=obsA,obsB,info;m.done=bool(done)
                if done:
                    w=m.finish();matches_played+=1
                    if w: wins[w]+=1
                    m.rotate(w)
    dt=time.perf_counter()-start
    np.savez_compressed(out/'data.npz',**{k:np.asarray(v) for k,v in data.items()})
    stats={'steps':produced,'matches':matches_played,'errors':errors,'seconds':round(dt,2),'steps_per_s':round(produced/max(dt,1e-9),2),'wins':wins,'ports':ports}
    (out/'stats.json').write_text(json.dumps(stats,indent=2))
    for m in matches: m.client.close()
    return stats
