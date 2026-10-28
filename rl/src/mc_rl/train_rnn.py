"""RecurrentPPO training for the combat task.

The 2-tick combat control loop is deliberately paired with a recurrent policy:
skeleton arrows are a timing problem that a single-frame MLP cannot see.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .env import COMBAT_ARMORS, COMBAT_WEAPONS, MinecraftEnv, _validate_combat_loadout
from .mask import MaskedCombatEnv


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--base-url', default='http://127.0.0.1:8890')
    p.add_argument('--task', default='combat', choices=('combat',))
    p.add_argument('--opponent', default='zombie')
    p.add_argument('--loadout', required=True, help='JSON loadout, e.g. {"weapon":"iron_sword","shield":false,"armor":"none"}')
    p.add_argument('--mask', action='store_true')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--total-timesteps', type=int, default=4096)
    p.add_argument('--bc-init', default=None, help='optional MLP BC policy zip; compatible layers are copied')
    p.add_argument('--rnn-init', default=None, help='optional RecurrentPPO zip to warm-start from')
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--ent-coef', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n-steps', type=int, default=128)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--n-epochs', type=int, default=5)
    p.add_argument('--lstm-hidden', type=int, default=64)
    p.add_argument('--device', default='cpu')
    return p.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    loadout = _validate_combat_loadout(json.loads(args.loadout))

    def make_env():
        env = MaskedCombatEnv(
            args.base_url, task='combat', opponent=args.opponent, loadout=loadout,
        ) if args.mask else MinecraftEnv(
            args.base_url, task='combat', opponent=args.opponent, loadout=loadout,
        )
        return Monitor(env, filename=str(run_dir / 'monitor.csv'))

    vec = DummyVecEnv([make_env])
    vec.seed(args.seed)
    policy_kwargs = {
        'net_arch': [64, 64],
        'lstm_hidden_size': args.lstm_hidden,
        'n_lstm_layers': 1,
        'enable_critic_lstm': True,
    }
    if args.rnn_init:
        model = RecurrentPPO.load(
            args.rnn_init, env=vec, device=args.device,
            learning_rate=args.learning_rate, ent_coef=args.ent_coef,
        )
        model._last_obs = None
        model._last_episode_starts = np.ones((1,), dtype=np.float32)
        import torch
        zeros = (torch.zeros(1, 1, args.lstm_hidden), torch.zeros(1, 1, args.lstm_hidden))
        model._last_lstm_states = RNNStates(pi=zeros, vf=zeros)
        print(f'rnn-init loaded from {args.rnn_init}', flush=True)
    else:
        model = RecurrentPPO(
            'MlpLstmPolicy', vec,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            ent_coef=args.ent_coef,
            seed=args.seed,
            device=args.device,
            policy_kwargs=policy_kwargs,
            verbose=1,
        )
    copied = []
    if args.bc_init:
        bc = PPO.load(args.bc_init, device='cpu')
        target = model.policy.state_dict()
        source = bc.policy.state_dict()
        with __import__('torch').no_grad():
            for key, value in source.items():
                if key in target and target[key].shape == value.shape:
                    target[key].copy_(value)
                    copied.append(key)
        print(f'bc-init copied {len(copied)} tensors from {args.bc_init}', flush=True)

    (run_dir / 'config.json').write_text(json.dumps({
        'task': 'combat', 'opponent': args.opponent, 'loadout': loadout,
        'mask': bool(args.mask), 'rnn': 'RecurrentPPO/MlpLstmPolicy',
        'combatActionTicks': 2, 'totalTimesteps': args.total_timesteps,
        'bcInit': args.bc_init, 'rnnInit': args.rnn_init, 'copiedTensors': copied,
    }, indent=2) + '\n')

    started = time.time()
    try:
        model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
        model.save(str(run_dir / 'final.zip'))
        status = 'completed'
    except KeyboardInterrupt:
        model.save(str(run_dir / 'final.zip'))
        status = 'interrupted'
    elapsed = time.time() - started
    (run_dir / 'metrics.json').write_text(json.dumps({
        'status': status, 'elapsedSeconds': round(elapsed, 2),
        'totalTimesteps': int(model.num_timesteps), 'nUpdates': int(model._n_updates),
    }, indent=2) + '\n')
    vec.close()
    print(f'rnn training {status}: {model.num_timesteps} steps in {elapsed:.1f}s -> {run_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
