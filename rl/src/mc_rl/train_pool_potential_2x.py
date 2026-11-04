from __future__ import annotations
import json, numpy as np, gymnasium as gym
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv

class PoolEnv(gym.Wrapper):
    def __init__(self, env, n_opponents=6):
        super().__init__(env); self.n_opponents = n_opponents
    def reset(self, **kwargs):
        opts = dict(kwargs.pop('options', None) or {})
        if 'opponent' not in opts:
            opts['opponent'] = int(self.np_random.integers(0, self.n_opponents))
        return self.env.reset(options=opts, **kwargs)

def make(port):
    def f(): return PoolEnv(DiscreteCombatEnv(TypedSelfPlayEnv(port=port)), 6)
    return f

out = Path('runs/typed-pvp-pool-potential-2x-5000'); out.mkdir(parents=True, exist_ok=True)
venv = VecMonitor(SubprocVecEnv([make(8899+i) for i in range(2)], start_method='fork'))
model = RecurrentPPO.load('runs/typed-pvp-health-15-5000/policy.zip', env=venv, device='cpu')
model.learning_rate = 1e-4
model.batch_size = 512
model.n_epochs = 4
curve = []
for chunk in range(10):
    model.learn(total_timesteps=512, reset_num_timesteps=False)
    b = model.ep_info_buffer
    if b:
        curve.append([int(model.num_timesteps), float(np.mean([x['r'] for x in b])), float(np.mean([x['l'] for x in b]))])
    (out/'curve.json').write_text(json.dumps(curve))
    print('chunk', chunk+1, 'steps', int(model.num_timesteps), 'rew', round(float(np.mean([x['r'] for x in b])) if b else 0, 3), flush=True)
model.save(out/'policy.zip')
venv.close()
# evaluation: arena0, one fixed opponent at a time
res = {}
env = DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
for op in range(6):
    wins=0; dealt=0; taken=0; steps=0
    for seed in range(175000, 175005):
        o, info = env.reset(seed=seed, options={'opponent': op})
        st=None; start=np.ones((1,),dtype=bool); done=False; n=0; lastB=info['oppHealth']; lastA=info['selfHealth']; cumD=0; cumT=0
        while not done and n < 160:
            a, st = model.predict(o, state=st, episode_start=start, deterministic=True); start=np.zeros((1,),dtype=bool)
            o, r, term, trunc, info = env.step(a); done=term or trunc; n+=1
            cumD += float(info.get('dmgOpp',0)); cumT += float(info.get('dmgSelf',0)); lastB=info.get('oppHealth',lastB); lastA=info.get('selfHealth',lastA)
        wins += int(bool(info.get('bDied')) or lastB <= 0); dealt += cumD; taken += cumT; steps += n
    res[op] = {'wins': wins, 'dealt': round(dealt/5,2), 'taken': round(taken/5,2), 'steps': round(steps/5,1)}
    print('opp', op, res[op], flush=True)
(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':res}))
env.close(); venv.close()
