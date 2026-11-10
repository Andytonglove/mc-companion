"""Evaluate a saved A PPO checkpoint on TargetLockEnv."""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO

from mc_rl.multi_mob_modes import TargetLockEnv
from mc_rl.train_target_a_ppo import evaluate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--port', type=int, default=8912)
    parser.add_argument('--episodes', type=int, default=20)
    parser.add_argument('--seed', type=int, default=60000)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    model = PPO.load(args.checkpoint, device='cpu')
    env = TargetLockEnv(port=args.port)
    try:
        evaluate(model, env, args.episodes, args.seed, Path(args.out))
    finally:
        env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
