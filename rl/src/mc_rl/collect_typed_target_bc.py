"""Collect oracle demos for TypedTargetLockEnv (334-d obs, 8 target-lock heads)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from mc_rl.multi_mob_oracle import oracle_action
from mc_rl.typed_target_lock import TypedTargetLockEnv

def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8912)
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed', type=int, default=30000)
    p.add_argument('--max-steps', type=int, default=100)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    env = TypedTargetLockEnv(port=a.port)
    obs_rows, act_rows, ep_rows = [], [], []
    try:
        for ep in range(a.episodes):
            obs, info = env.reset(seed=a.seed + ep)
            done = False
            n = 0
            while not done and n < a.max_steps:
                act = oracle_action(env.client.entities, lock=True)
                obs_rows.append(np.asarray(obs, dtype=np.float32))
                act_rows.append(np.asarray(act, dtype=np.int64))
                ep_rows.append(ep)
                obs, _, done, trunc, info = env.step(act)
                done = done or trunc
                n += 1
    finally:
        env.close()
    data = {'observations': np.asarray(obs_rows, dtype=np.float32),
            'actions': np.asarray(act_rows, dtype=np.int64),
            'episodeIds': np.asarray(ep_rows, dtype=np.int64)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    print(json.dumps({'episodes': a.episodes, 'samples': len(obs_rows), 'obs_dim': int(data['observations'].shape[1])}))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
