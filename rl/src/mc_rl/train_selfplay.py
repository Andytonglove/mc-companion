"""Minimal self-play pilot: PPO controls A, scripted B is the opponent."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .selfplay_env import SelfPlayEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/selfplay-ppo-1")
    p.add_argument("--timesteps", type=int, default=2048)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--opponent", default=None, help="frozen PPO opponent; omit for scripted aggressive B")
    p.add_argument("--env-ports", default="8899", help="comma-separated self-play bridge ports")
    p.add_argument("--init", default=None, help="checkpoint to warm-start PPO (curriculum)")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ports = [int(p) for p in args.env_ports.split(',') if p.strip()]
    def _make(port):
        return Monitor(SelfPlayEnv(port=port, opponent_path=args.opponent))
    env = DummyVecEnv([partial(_make, p) for p in ports]) if len(ports) == 1 else SubprocVecEnv([partial(_make, p) for p in ports], start_method='spawn')
    if args.init:
        model = PPO.load(args.init, env=env, device="cpu")
        print(f'warm-started from {args.init}', flush=True)
    else:
        model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=5, learning_rate=0.0003, verbose=1)
    checkpoint = CheckpointCallback(save_freq=256, save_path=str(run_dir), name_prefix='ckpt')
    model.learn(total_timesteps=args.timesteps, callback=checkpoint)
    model.save(run_dir / "final.zip")
    env.close()

    eval_env = Monitor(SelfPlayEnv(opponent_path=args.opponent))
    wins = 0
    rows = []
    for i in range(args.eval_episodes):
        obs, info = eval_env.reset(seed=9000 + i)
        done = False
        total = 0.0
        steps = 0
        while not done and steps < 600:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, info = eval_env.step(action)
            done = term or trunc
            total += reward
            steps += 1
        hp = float(obs[0]) * 20 if len(obs) else 0.0
        opp = float(obs[1]) * 20 if len(obs) else 0.0
        wins += int(hp > 0 and opp <= 0)
        rows.append((round(hp, 1), round(opp, 1), steps, round(total, 1)))
    eval_env.close()
    print("eval", rows, "wins", wins)
    (run_dir / "eval.txt").write_text(f"wins {wins}/{args.eval_episodes}\n{rows}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
