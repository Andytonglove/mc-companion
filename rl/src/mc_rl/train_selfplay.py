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
from .selfplay_unified_env import SelfPlayUnifiedEnv


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/selfplay-ppo-1")
    p.add_argument("--timesteps", type=int, default=2048)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--opponent", default=None, help="frozen PPO opponent; omit for scripted aggressive B")
    p.add_argument("--env-ports", default="8899", help="comma-separated self-play bridge ports")
    p.add_argument("--obs92", action="store_true", help="use the unified 92-dim observation adapter")
    p.add_argument("--init", default=None, help="checkpoint to warm-start PPO (curriculum)")
    p.add_argument("--bc-init", default=None, help="BC .pt to copy into the PPO actor")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ports = [int(p) for p in args.env_ports.split(',') if p.strip()]
    cls = SelfPlayUnifiedEnv if args.obs92 else SelfPlayEnv
    def _make(port):
        return Monitor(cls(port=port, opponent_path=args.opponent))
    env = DummyVecEnv([partial(_make, p) for p in ports]) if len(ports) == 1 else SubprocVecEnv([partial(_make, p) for p in ports], start_method='spawn')
    if args.init:
        model = PPO.load(args.init, env=env, device="cpu")
        print(f'warm-started from {args.init}', flush=True)
    else:
        model = PPO("MlpPolicy", env, n_steps=128, batch_size=64, n_epochs=5, learning_rate=0.0003, policy_kwargs={"net_arch": [128, 128]}, verbose=1)
    if args.bc_init:
        import torch
        sd = torch.load(args.bc_init, map_location="cpu")
        pn = model.policy.mlp_extractor.policy_net
        pn[0].weight.data.copy_(sd["body.0.weight"]); pn[0].bias.data.copy_(sd["body.0.bias"])
        pn[2].weight.data.copy_(sd["body.2.weight"]); pn[2].bias.data.copy_(sd["body.2.bias"])
        w = torch.cat([sd[f"heads.{i}.weight"] for i in range(9)], dim=0)
        b = torch.cat([sd[f"heads.{i}.bias"] for i in range(9)], dim=0)
        model.policy.action_net.weight.data.copy_(w); model.policy.action_net.bias.data.copy_(b)
        print(f'BC warm-started from {args.bc_init}', flush=True)
    checkpoint = CheckpointCallback(save_freq=256, save_path=str(run_dir), name_prefix='ckpt')
    model.learn(total_timesteps=args.timesteps, callback=checkpoint)
    model.save(run_dir / "final.zip")
    env.close()

    eval_env = Monitor((SelfPlayUnifiedEnv if args.obs92 else SelfPlayEnv)(opponent_path=args.opponent))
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
        wins += int(bool(info.get('bDied', False)))
        rows.append((round(hp, 1), round(opp, 1), steps, round(total, 1)))
    eval_env.close()
    print("eval", rows, "wins", wins)
    (run_dir / "eval.txt").write_text(f"wins {wins}/{args.eval_episodes}\n{rows}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
