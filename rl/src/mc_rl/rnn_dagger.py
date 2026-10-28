"""Collect teacher labels on states visited by a recurrent learner."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from .env import MinecraftEnv
from .imitation import teacher_action


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--base-url', default='http://127.0.0.1:8890')
    p.add_argument('--model', required=True)
    p.add_argument('--run-dir', required=True)
    p.add_argument('--opponent', default='skeleton')
    p.add_argument('--loadout', required=True)
    p.add_argument('--episodes', type=int, default=30)
    p.add_argument('--max-steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=98000)
    args = p.parse_args()

    loadout = json.loads(args.loadout)
    model = RecurrentPPO.load(args.model, device='cpu')
    env = MinecraftEnv(args.base_url, task='combat', opponent=args.opponent, loadout=loadout)
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    observations, actions, episode_ids, rewards = [], [], [], []
    for index in range(args.episodes):
        obs, info = env.reset(seed=args.seed + index, options={'task': 'combat', 'opponent': args.opponent})
        lstm = None
        start = np.ones((1,), dtype=bool)
        n = 0; term = trunc = False
        while not (term or trunc) and n < args.max_steps:
            label = teacher_action(obs, 'combat', opponent=args.opponent)
            observations.append(obs.copy()); actions.append(label.copy())
            episode_ids.append(f'learner-{index}')
            action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward); n += 1
        print(f'episode {index+1}/{args.episodes} reason={info.get("reason")} steps={n}', flush=True)
    env.close()
    np.savez_compressed(
        run_dir / 'demonstrations.npz',
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        episodeIds=np.asarray(episode_ids),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.zeros(len(observations), dtype=bool),
        truncated=np.zeros(len(observations), dtype=bool),
        meta=np.asarray(['rnn-dagger']),
    )
    (run_dir / 'collection.json').write_text(json.dumps({'episodes': args.episodes, 'transitions': len(observations)}) + '\n')
    print(f'saved {run_dir / "demonstrations.npz"} transitions={len(observations)}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
