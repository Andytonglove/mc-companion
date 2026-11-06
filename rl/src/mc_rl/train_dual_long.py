"""Long from-scratch dual-RPPO self-play with per-round metrics and reward variants."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from sb3_contrib import RecurrentPPO
from mc_rl.multiarena_selfplay import RPPORoleEnv
from mc_rl.env import ACTION_NVEC_COMBAT

class ShapedRoleEnv(RPPORoleEnv):
    def __init__(self, role, port, opponent_path, cfg):
        super().__init__(role, port, opponent_path)
        self.cfg=cfg
    def step(self, action):
        o,r,done,trunc,info=super().step(action)
        cfg=self.cfg
        if cfg:
            sh=0.0
            if 'damage' in cfg: sh += float(cfg['damage'])*float(info.get('dmgOpp',0) or 0)
            if 'closing' in cfg:
                db=float(info.get('distBefore',0) or 0); da=float(info.get('distance',0) or 0)
                sh += float(cfg['closing'])*max(-1.0,min(1.0,db-da))
            if 'time' in cfg: sh += float(cfg['time'])
            if 'taken' in cfg:
                taken=float(info.get('dmgSelf',0) or 0) if self.role=='A' else float(info.get('dmgOpp',0) or 0)
                sh += float(cfg['taken'])*taken
            if 'miss' in cfg:
                opp_attack=bool(info.get('bAttack',False)) if self.role=='A' else bool(info.get('aAttack',False))
                taken=float(info.get('dmgSelf',0) or 0) if self.role=='A' else float(info.get('dmgOpp',0) or 0)
                if opp_attack and taken==0: sh += float(cfg['miss'])
            if 'spacing' in cfg:
                dist=info.get('distance')
                if dist is not None:
                    d=float(dist)
                    if 2.2 <= d <= 5.0: sh += float(cfg['spacing'])
                    elif d < 1.5: sh -= float(cfg['spacing'])*1.5
            if 'health' in cfg:
                sh += float(cfg['health'])*(float(info.get('oppHealth',0) or 0)-float(info.get('selfHealth',0) or 0))
            if cfg.get('relative') and self.role=='A': sh += float(info.get('rewardB',0) or 0)*-1.0
            r=float(r)+sh
        return o,r,done,trunc,info

class _Dummy(gym.Env):
    observation_space=gym.spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
    action_space=gym.spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
    def reset(self,**kw): return np.zeros(40,dtype=np.float32),{}
    def step(self,a): return np.zeros(40,dtype=np.float32),0.0,True,False,{}

def make_model(out,seed,n,init=None):
    denv=DummyVecEnv([lambda: _Dummy() for _ in range(n)])
    if init:
        m=RecurrentPPO.load(init,env=denv,device='cpu')
    else:
        m=RecurrentPPO('MlpLstmPolicy',denv,learning_rate=3e-4,n_steps=64,batch_size=32,n_epochs=2,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,device='cpu',seed=seed)
    m.save(out);return m

def evaluate(pa, pB, port, seeds=8, seed0=190000):
    e=RPPORoleEnv('A',port,str(pB));w=0;ds=[];ts=[];ss=[]
    for seed in range(seed0,seed0+seeds):
        o,info=e.reset(seed=seed,options={'max_steps':240});st=None;start=np.ones((1,),dtype=bool);done=False;n=0;cd=0;ct=0
        while not done and n<260:
            a,st=pa.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            o,r,term,trunc,info=e.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
        w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
    e.close();return {'wins':w,'n':seeds,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1)}

def run_config(name,cfg,ports,steps,rounds,eval_every,out,init_a=None,init_b=None):
    d=out/name;d.mkdir(parents=True,exist_ok=True)
    pa=make_model(d/'pA.zip',1,n=len(ports),init=init_a);pb=make_model(d/'pB.zip',2,n=len(ports),init=init_b)
    def env(role,opp):
        return VecMonitor(SubprocVecEnv([lambda p=p: ShapedRoleEnv(role,p,opp,cfg) for p in ports],start_method='fork'))
    rows=[];t0=time.perf_counter()
    for rnd in range(1,rounds+1):
        ea=env('A',str(d/'pB.zip'));pa.set_env(ea);pa.learn(total_timesteps=steps,reset_num_timesteps=False)
        ea.close();pa.save(d/'pA.zip')
        eb=env('B',str(d/'pA.zip'));pb.set_env(eb);pb.learn(total_timesteps=steps,reset_num_timesteps=False)
        eb.close();pb.save(d/'pB.zip')
        row={'round':rnd,'pA_steps':int(pa.num_timesteps),'pB_steps':int(pb.num_timesteps)}
        if pa.ep_info_buffer:
            row['pA_ep_rew_mean']=round(float(np.mean([x['r'] for x in pa.ep_info_buffer])),4)
            row['pA_ep_len_mean']=round(float(np.mean([x['l'] for x in pa.ep_info_buffer])),2)
        if pb.ep_info_buffer:
            row['pB_ep_rew_mean']=round(float(np.mean([x['r'] for x in pb.ep_info_buffer])),4)
            row['pB_ep_len_mean']=round(float(np.mean([x['l'] for x in pb.ep_info_buffer])),2)
        if rnd%eval_every==0 or rnd==rounds:
            row.update(evaluate(pa,d/'pB.zip',ports[0]))
        rows.append(row);(d/'metrics.json').write_text(json.dumps({'config':name,'cfg':cfg,'rows':rows},indent=2));print(name,row,flush=True)
    (d/'summary.json').write_text(json.dumps({'config':name,'cfg':cfg,'rows':rows,'seconds':round(time.perf_counter()-t0,2)},indent=2))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--steps',type=int,default=1024);p.add_argument('--rounds',type=int,default=10);p.add_argument('--eval-every',type=int,default=2);p.add_argument('--configs',default='knight,knight_attack');p.add_argument('--out',default='runs/selfplay-long');p.add_argument('--init-a',default=None);p.add_argument('--init-b',default=None)
    a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cfgs={
      'knight':{},
      'knight_attack':{'damage':0.5,'closing':0.1,'time':-0.005},
      'knight_potential':{'damage':0.2,'health':0.01},
      'knight_relative':{'damage':0.3,'relative':True},
      'kite':{'damage':0.3,'taken':-0.8,'miss':0.1,'spacing':0.03,'time':-0.005},
    }
    for name in [x.strip() for x in a.configs.split(',') if x.strip()]:
        run_config(name,cfgs[name],ports,a.steps,a.rounds,a.eval_every,out,a.init_a,a.init_b)
if __name__=='__main__': main()
