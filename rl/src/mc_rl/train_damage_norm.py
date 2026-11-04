from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv

W = 1.0
out = Path('runs/typed-pvp-damage-norm-20-5000'); out.mkdir(parents=True, exist_ok=True)
env = DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model = RecurrentPPO.load('runs/typed-pvp-health-15-5000/policy.zip', env=env, device='cpu')
model.learning_rate = 1e-4

def evaluate(seeds):
    ds, ts, ss, wins = [], [], [], []
    for seed in seeds:
        o, info = env.reset(seed=seed)
        st = None; start = np.ones((1,), dtype=bool); done = False
        cum_d = 0.0; cum_t = 0.0; n = 0
        while not done and n < 160:
            a, st = model.predict(o, state=st, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
            o, r, term, trunc, info = env.step(a)
            done = term or trunc; n += 1
            cum_d += float(info.get('dmgOpp', 0.0))
            cum_t += float(info.get('dmgSelf', 0.0))
        ds.append(cum_d); ts.append(cum_t); ss.append(n)
        wins.append(int(bool(info.get('bDied'))))
    score = (np.mean(ds) - W * np.mean(ts)) / max(float(np.mean(ss)), 1.0)
    return {'dealt': round(float(np.mean(ds)), 2), 'taken': round(float(np.mean(ts)), 2),
            'steps': round(float(np.mean(ss)), 1), 'score': round(float(score), 4), 'wins': int(sum(wins))}

curve = []; evals = []; best = (-1e9, -1)
for chunk in range(10):
    env.reset(); model._last_obs = None
    model.learn(total_timesteps=512, reset_num_timesteps=False)
    b = model.ep_info_buffer
    if b:
        curve.append([int(model.num_timesteps), float(np.mean([x['r'] for x in b])), float(np.mean([x['l'] for x in b]))])
    e = evaluate(range(167811, 167821))
    evals.append([int(model.num_timesteps), e])
    (out / 'curve.json').write_text(json.dumps({'curve': curve, 'evals': evals}))
    print('chunk', chunk + 1, e, flush=True)
    if e['score'] > best[0]:
        best = (e['score'], int(model.num_timesteps))
        model.save(out / 'best_policy.zip')
model.save(out / 'final_policy.zip')
for name, path in [('best', 'best_policy.zip'), ('final', 'final_policy.zip')]:
    model = RecurrentPPO.load(str(out / path), device='cpu')
    e = evaluate(range(167801, 167811))
    evals.append([name, e]); model.save(out / path)
print('best', best, 'eval', evals, flush=True)
(out / 'curve.json').write_text(json.dumps({'curve': curve, 'evals': evals}))
env.close()
