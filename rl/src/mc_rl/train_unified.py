"""Unified 92-dim policy: warm-start the mob RNN and fine-tune on self-play."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .env import _validate_combat_loadout
from .mask import MaskedCombatEnv
from .selfplay_unified_env import SelfPlayUnifiedEnv

LOADOUT = _validate_combat_loadout({"weapon": "iron_sword", "shield": False, "armor": "none"})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--init", default="runs/combat-snn-skeleton-arrow-final/policy.zip")
    p.add_argument("--run-dir", default="runs/unified-ppo-1")
    p.add_argument("--timesteps", type=int, default=1024)
    p.add_argument("--port", type=int, default=8899)
    p.add_argument("--eval", type=int, default=5)
    p.add_argument("--mix", action="store_true", help="mix mob env (8890) with self-play")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    factories = [lambda: Monitor(SelfPlayUnifiedEnv(port=args.port))]
    if args.mix:
        factories.insert(0, lambda: Monitor(MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT)))
    env = DummyVecEnv(factories)
    model = RecurrentPPO.load(args.init, env=env, device="cpu", learning_rate=1e-4, ent_coef=0.001)
    model._last_episode_starts = np.ones((1,), dtype=np.float32)
    import torch
    zeros = (torch.zeros(1, 1, 64), torch.zeros(1, 1, 64))
    model._last_lstm_states = RNNStates(pi=zeros, vf=zeros)
    model.learn(total_timesteps=args.timesteps)
    model.save(run_dir / "final.zip")
    env.close()

    # PvP evaluation on full 20HP B.
    wins = 0; rows = []
    pvp = SelfPlayUnifiedEnv(port=args.port)
    for i in range(args.eval):
        obs, info = pvp.reset()
        lstm = None; start = np.ones((1,), dtype=bool); done = False; n = 0
        while not done and n < 300:
            action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
            obs, r, term, trunc, info = pvp.step(action)
            done = term or trunc; n += 1
        wins += int(info.get("bDied", False))
        rows.append((n, round(float(obs[0])*20, 1), round(float(obs[1])*20, 1), bool(info.get("bDied"))))
    pvp.close()
    print("pvp", rows, "wins", wins, "/", args.eval)

    # Mob retention evaluation (skeleton).
    skeleton_wins = 0
    mob_env = MaskedCombatEnv("http://127.0.0.1:8890", task="combat", loadout=LOADOUT)
    for i in range(args.eval):
        obs, info = mob_env.reset(seed=50000+i, options={"task": "combat", "opponent": "skeleton"})
        lstm = None; start = np.ones((1,), dtype=bool); done = False; n = 0
        while not done and n < 100:
            action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=True)
            start = np.zeros((1,), dtype=bool)
            obs, r, term, trunc, info = mob_env.step(action)
            done = term or trunc; n += 1
        skeleton_wins += int(info.get("reason") == "kill" and float(obs[0])*20 > 0)
    mob_env.close()
    print("skeleton wins", skeleton_wins, "/", args.eval)
    (run_dir / "eval.txt").write_text(f"pvp {wins}/{args.eval}\n{rows}\nskeleton {skeleton_wins}/{args.eval}\n")


if __name__ == "__main__":
    main()
