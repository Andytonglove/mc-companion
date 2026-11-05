from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.teacher40 import teacher_action40
from mc_rl.bc_selfplay import train_bc, evaluate, OUT, H

def collect_policy(model, n_episodes=20, seed0=179800):
    O=[];A=[];env=SelfPlayEnv(port=8899)
    for k in range(n_episodes):
        seed=seed0+k;o,info=env.reset(seed=seed,options={'opponent':0,'max_steps':H});done=False;n=0
        while not done and n<260:
            a,_=model.predict(o,deterministic=True);a=np.asarray(a).reshape(-1)
            O.append(o.copy());A.append(teacher_action40(o))  # DAgger labels from teacher on visited state
            o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1
        print('dagger collect',seed,n,'policy_win',info.get('bDied'),flush=True)
    env.close();return np.asarray(O,dtype=np.float32),np.asarray(A,dtype=np.int64)

if __name__=='__main__':
    d=np.load(OUT/'teacher_data.npz',allow_pickle=True);O=d['obs'];A=d['actions']
    model=PPO.load(OUT/'bc_policy.zip',device='cpu')
    for rnd in range(2):
        O2,A2=collect_policy(model,n_episodes=15,seed0=179800+rnd*100)
        O=np.concatenate([O,O2]);A=np.concatenate([A,A2])
        model=train_bc(O,A,epochs=120,init_path=OUT/'bc_policy.zip',save_path=OUT/f'dagger_policy_{rnd+1}.zip')
        model.save(OUT/'bc_policy.zip')
        ev=evaluate(model)
        (OUT/f'dagger_eval_{rnd+1}.json').write_text(json.dumps({'round':rnd+1,'eval':ev},indent=2))
        print('ROUND',rnd+1,ev,flush=True)
