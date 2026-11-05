from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.shared_selfplay import SharedPairVecEnv

def main():
    p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--steps',type=int,default=20480);p.add_argument('--out',default='runs/shared-rppo')
    a=p.parse_args();ports=[int(x) for x in a.ports.split(',')];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    venv=VecMonitor(SharedPairVecEnv(ports))
    model=RecurrentPPO('MlpLstmPolicy',venv,learning_rate=3e-4,n_steps=64,batch_size=128,n_epochs=2,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,device='cpu',seed=21)
    t=time.perf_counter();model.learn(total_timesteps=a.steps,reset_num_timesteps=False);sec=time.perf_counter()-t
    model.save(out/'policy.zip')
    # self-play evaluation: same policy controls both sides
    ev=SharedPairVecEnv(ports[:1]); ob=ev.reset(); wins=bwins=draws=0; eps=0
    while eps<10:
        acts,_=model.predict(ob,deterministic=True)
        ob,rew,dones,infos=ev.step(acts)
        for i,d in enumerate(dones):
            if not d or i%2: continue
            info=infos[i]
            if info.get('bDied') and not info.get('aDied'): wins+=1
            elif info.get('aDied') and not info.get('bDied'): bwins+=1
            else: draws+=1
            eps+=1
    ev.close()
    stats={'ports':ports,'steps':int(model.num_timesteps),'envs':venv.num_envs,'seconds':round(sec,2),'steps_per_s':round(int(model.num_timesteps)/max(sec,1e-9),2),'ep_rew_mean':float(np.mean([x['r'] for x in model.ep_info_buffer]) if model.ep_info_buffer else 0.0),'ep_len_mean':float(np.mean([x['l'] for x in model.ep_info_buffer]) if model.ep_info_buffer else 0.0),'eval':{'episodes':eps,'A_wins':wins,'B_wins':bwins,'draws':draws}}
    (out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__': main()
