from __future__ import annotations
import json, numpy as np
from pathlib import Path
from sb3_contrib import RecurrentPPO
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv

model = RecurrentPPO.load('runs/typed-pvp-pool-potential-2x-5000/policy.zip', device='cpu')
env = DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
out = Path('runs/typed-pvp-horizon-sweep'); out.mkdir(parents=True, exist_ok=True)
ops = {0: 'full20', 3: 'walk20', 4: 'passive20'}
hs = [120, 160, 200, 240]
res = {}
for op, name in ops.items():
    for H in hs:
        wins = 0; ds = []; ts = []; ss = []; tos = 0
        for seed in range(176300, 176310):
            o, info = env.reset(seed=seed, options={'opponent': op, 'max_steps': H})
            st = None; start = np.ones((1,), dtype=bool); done = False; n = 0; cd = 0.0; ct = 0.0
            while not done and n < H + 20:
                a, st = model.predict(o, state=st, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
                o, r, term, trunc, info = env.step(a); done = term or trunc; n += 1
                cd += float(info.get('dmgOpp', 0.0)); ct += float(info.get('dmgSelf', 0.0))
            died = bool(info.get('bDied'))
            wins += int(died)
            tos += int((not died) and n >= H)
            ds.append(cd); ts.append(ct); ss.append(n)
        key = f'{name}_{H}'
        res[key] = {'wins': wins, 'dealt': round(float(np.mean(ds)), 2), 'taken': round(float(np.mean(ts)), 2), 'steps': round(float(np.mean(ss)), 1), 'timeouts': tos}
        print(key, res[key], flush=True)
        (out / 'sweep.json').write_text(json.dumps(res, indent=2))
env.close()
