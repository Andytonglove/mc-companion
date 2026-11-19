"""Evaluate the scripted teacher on an NvN configuration."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from mc_rl.nvn_target_env import NvnTargetEnv

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8930)
    p.add_argument('--a-size', type=int, default=1)
    p.add_argument('--b-size', type=int, default=2)
    p.add_argument('--b-hp', type=int, default=12)
    p.add_argument('--episodes', type=int, default=10)
    p.add_argument('--seed', type=int, default=910000)
    p.add_argument('--b-behavior', default='standard')
    p.add_argument('--b-gear', default='default')
    p.add_argument('--distance', type=float, default=3.5)
    p.add_argument('--obs-v2', action='store_true')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    sizes = {'A': a.a_size, 'B': a.b_size}
    env = NvnTargetEnv(port=a.port, sizes=sizes, obs_v2=a.obs_v2)
    wins = 0; rows = []
    try:
        for i in range(a.episodes):
            opts = {'sizes': sizes, 'controllers': {'A1': 'scripted'},
                    'bBehavior': a.b_behavior, 'bGear': a.b_gear, 'distance': a.distance}
            if a.b_hp < 20:
                opts['healths'] = {f'B{j}': a.b_hp for j in range(1, a.b_size + 1)}
            obs, _ = env.reset(seed=a.seed + i, options=opts)
            done = False; steps = 0
            while not done and steps < 240:
                obs, _, term, trunc, info = env.step(env.last_teacher_action)
                done = term or trunc; steps += 1
            wins += int(bool(info.get('won')))
            rows.append({'win': bool(info.get('won')), 'steps': steps})
    finally:
        env.close()
    out = {'episodes': a.episodes, 'wins': wins, 'rows': rows,
           'config': {'a': a.a_size, 'b': a.b_size, 'b_hp': a.b_hp,
                      'b_behavior': a.b_behavior, 'b_gear': a.b_gear, 'distance': a.distance}}
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({'wins': wins, 'episodes': a.episodes, 'config': out['config']}))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
