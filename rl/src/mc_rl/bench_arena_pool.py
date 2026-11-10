"""Benchmark throughput of N multi-mob arenas on one server.

Usage (server + pool must already be running):
  python -m mc_rl.bench_arena_pool --ports 8912,8913 --steps 100
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from mc_rl.multi_mob_modes import TargetLockEnv


def make_env(port: int):
    return TargetLockEnv(port=port)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ports", required=True, help="comma separated bridge ports")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    ports = [int(p) for p in args.ports.split(",") if p.strip()]
    vec = SubprocVecEnv([lambda p=p: make_env(p) for p in ports])
    try:
        vec.reset()
        for _ in range(args.warmup):
            vec.step(np.stack([vec.action_space.sample() for _ in ports]))
        start = time.perf_counter()
        for _ in range(args.steps):
            vec.step(np.stack([vec.action_space.sample() for _ in ports]))
        elapsed = time.perf_counter() - start
        total = args.steps * len(ports)
        print(
            f"arenas={len(ports)} steps_per_env={args.steps} total_steps={total} "
            f"elapsed={elapsed:.2f}s steps_per_s={total / elapsed:.2f} "
            f"per_env_steps_per_s={args.steps / elapsed:.2f}"
        )
    finally:
        vec.close()


if __name__ == "__main__":
    main()
