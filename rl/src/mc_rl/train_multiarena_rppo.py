"""Phase 1: central RecurrentPPO over N arenas; B is scripted for this step."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.selfplay_env import SelfPlayEnv

def main():
    p=argparse.ArgumentParser();p.add_argument('--ports',default='8899,8900,8901,8902');p.add_argument('--steps',type=int,default=1024);p.add_argument('--n-steps',type=int,default=128);p.add_argument('--out',default='runs/multiarena-rppo')
    a=p.parse_args();ports=[int(x) for x in a.ports.split(',')]
    def make(port):
        def f(): return SelfPlayEnv(port=port)
        return f
    venv=VecMonitor(SubprocVecEnv([make(x) for x in ports],start_method='fork'))
    t0=time.perf_counter()
    model=RecurrentPPO('MlpLstmPolicy',venv,learning_rate=3e-4,n_steps=a.n_steps,batch_size=64,n_epochs=2,gamma=0.99,gae_lambda=0.95,ent_coef=0.05,device='cpu',seed=11)
    model.learn(total_timesteps=a.steps,reset_num_timesteps=False)
    seconds=time.perf_counter()-t0
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
    stats={'ports':ports,'steps':int(model.num_timesteps),'n_steps':a.n_steps,'n_envs':len(ports),'ep_rew_mean':float(np.mean([x['r'] for x in model.ep_info_buffer]) if model.ep_info_buffer else 0.0),'ep_len_mean':float(np.mean([x['l'] for x in model.ep_info_buffer]) if model.ep_info_buffer else 0.0),'seconds':round(seconds,2),'steps_per_s':round(int(model.num_timesteps)/max(seconds,1e-9),2)}
    (out/'stats.json').write_text(json.dumps(stats,indent=2));print(json.dumps(stats,indent=2));venv.close()
if __name__=='__main__': main()
