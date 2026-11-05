from __future__ import annotations
import argparse, json, time
from pathlib import Path
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, DummyVecEnv
from sb3_contrib import RecurrentPPO
from mc_rl.multiarena_selfplay import RPPORoleEnv
from mc_rl.env import ACTION_NVEC_COMBAT

class Dummy(gym.Env):
    def __init__(self):
        self.observation_space=spaces.Box(-np.inf,np.inf,(40,),dtype=np.float32)
        self.action_space=spaces.MultiDiscrete(ACTION_NVEC_COMBAT)
    def reset(self,**kw): return np.zeros(40,dtype=np.float32),{}
    def step(self,a): return np.zeros(40,dtype=np.float32),0.0,True,False,{}

def make_model(out,seed,n=4):
    denv=DummyVecEnv([lambda: Dummy() for _ in range(n)])
    m=RecurrentPPO('MlpLstmPolicy',denv,learning_rate=3e-4,n_steps=64,batch_size=32,n_epochs=2,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,device='cpu',seed=seed)
    m.save(out);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--steps',type=int,default=512);p.add_argument('--rounds',type=int,default=2);p.add_argument('--out',default='runs/dual-rppo')
    a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    pa=make_model(out/'pA.zip',1,n=len(ports));pb=make_model(out/'pB.zip',2,n=len(ports))
    def venv(role,opp):
        return VecMonitor(SubprocVecEnv([lambda p=p: RPPORoleEnv(role,p,opp) for p in ports],start_method='fork'))
    curve=[];t0=time.perf_counter()
    for rnd in range(a.rounds):
        ea=venv('A',str(out/'pB.zip'));pa.set_env(ea);pa.learn(total_timesteps=a.steps,reset_num_timesteps=False);pa.save(out/'pA.zip');ea.close()
        eb=venv('B',str(out/'pA.zip'));pb.set_env(eb);pb.learn(total_timesteps=a.steps,reset_num_timesteps=False);pb.save(out/'pB.zip');eb.close()
        curve.append({'round':rnd+1,'pA':int(pa.num_timesteps),'pB':int(pb.num_timesteps)});print(curve[-1],flush=True);(out/'curve.json').write_text(json.dumps(curve))
    # eval pA vs pB (role A), sequential, 8 seeds
    e=RPPORoleEnv('A',ports[0],str(out/'pB.zip'));w=0;ds=[];ts=[];ss=[]
    for seed in range(182000,182008):
        o,info=e.reset(seed=seed,options={'max_steps':240});state=None;start=np.ones((1,),dtype=bool);done=False;n=0;cd=0;ct=0
        while not done and n<260:
            act,state=pa.predict(o,state=state,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
        w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
    e.close();res={'wins':w,'n':8,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'seconds':round(time.perf_counter()-t0,2)}
    (out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res},indent=2));print(json.dumps(res,indent=2),flush=True)

if __name__=='__main__': main()
