from __future__ import annotations
import json, numpy as np, gymnasium as gym
from pathlib import Path
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv

H = 240
WEIGHTS = np.array([0.5, 0.2, 0.1, 0.1, 0.1])  # full20/full15/full10/walk20/passive20

class WeightedPoolEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    def reset(self, **kwargs):
        opts = dict(kwargs.pop('options', None) or {})
        if 'opponent' not in opts:
            opts['opponent'] = int(self.np_random.choice(len(WEIGHTS), p=WEIGHTS))
        opts.setdefault('max_steps', H)
        return self.env.reset(options=opts, **kwargs)

def make(port):
    def f(): return WeightedPoolEnv(DiscreteCombatEnv(TypedSelfPlayEnv(port=port)))
    return f

out = Path('runs/typed-pvp-pool-weighted-2x-5000'); out.mkdir(parents=True, exist_ok=True)
venv = VecMonitor(SubprocVecEnv([make(8899+i) for i in range(2)], start_method='fork'))
model = RecurrentPPO.load('runs/typed-pvp-pool-potential-2x-5000/policy.zip', env=venv, device='cpu')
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

def evaluate(opponents, seeds):
    res = {}
    env = DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
    for op in opponents:
        w=0; ds=[]; ts=[]; ss=[]; tos=0
        for seed in seeds:
            o, info = env.reset(seed=seed, options={'opponent': op, 'max_steps': H})
            st=None; start=np.ones((1,),dtype=bool); done=False; n=0; cd=0.0; ct=0.0
            while not done and n < H+20:
                a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
                o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
            died=bool(info.get('bDied'));w+=int(died);tos+=int((not died) and n>=H);ds.append(cd);ts.append(ct);ss.append(n)
        res[str(op)]={'wins':w,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'timeouts':tos}
        print('opp',op,res[str(op)],flush=True)
    env.close(); return res

eval_res = evaluate([0,1,2,3,4], range(177000,177010))
for op in [0,1,2,3,4]:
    # full20 10 seeds already; other opponents use first 5 of same test set for cheaper read
    pass
(out/'eval.json').write_text(json.dumps({'curve':curve,'eval':eval_res}, indent=2))
