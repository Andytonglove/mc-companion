"""DAgger: 40-dim full20 teacher labels 92-dim student states."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from .selfplay_bc import Policy
from .selfplay_env import SelfPlayEnv
from .selfplay_unified_env import SelfPlayUnifiedEnv, map_observation

INIT_BC = "runs/selfplay-bc92-distill-full20/policy.pt"
TEACHER = "runs/combat-selfplay-full20-bcppo/policy.zip"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--eval", type=int, default=10)
    p.add_argument("--run-dir", default="runs/selfplay-bc92-dagger")
    args = p.parse_args()
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    teacher = PPO.load(TEACHER, device="cpu")
    student = Policy(obs_dim=92)
    student.load_state_dict(torch.load(INIT_BC, map_location="cpu")); student.eval()

    # Initial successful-transition dataset from the distilled BC file is reused
    # by loading the same teacher labels for the first round only as needed.
    all_obs = []; all_act = []
    for rnd in range(args.rounds):
        wins = 0
        for ep in range(args.episodes):
            env = SelfPlayUnifiedEnv(port=8899)
            obs, info = env.reset(seed=90000 + rnd * 1000 + ep)
            done = False; n = 0
            while not done and n < 300:
                raw = env.last_raw
                act_teacher, _ = teacher.predict(raw, deterministic=True)
                act_student = student.act(obs)
                all_obs.append(obs.copy()); all_act.append(np.asarray(act_teacher, dtype=np.int64))
                obs, r, term, trunc, info = env.step(act_student)
                done = term or trunc; n += 1
            wins += int(info.get("bDied", False))
            env.close()
        print(f"round {rnd}: student wins {wins}/{args.episodes} samples {len(all_obs)}", flush=True)
        # Retrain BC on aggregated DAgger data.
        x = torch.as_tensor(np.asarray(all_obs, dtype=np.float32))
        y = torch.as_tensor(np.asarray(all_act, dtype=np.int64))
        student = Policy(obs_dim=92)
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        for epoch in range(args.epochs):
            logits = student(x)
            loss = sum(nn.functional.cross_entropy(logits[i], y[:, i]) for i in range(9))
            opt.zero_grad(); loss.backward(); opt.step()
        student.eval()
        torch.save(student.state_dict(), run_dir / f"round{rnd}.pt")
        # Evaluate.
        eval_wins = 0
        for i in range(args.eval):
            env = SelfPlayUnifiedEnv(port=8899)
            obs, info = env.reset(seed=95000 + rnd * 100 + i)
            done = False; n = 0
            while not done and n < 300:
                obs, r, term, trunc, info = env.step(student.act(obs)); done = term or trunc; n += 1
            eval_wins += int(info.get("bDied", False)); env.close()
        print(f"round {rnd}: eval wins {eval_wins}/{args.eval}", flush=True)
        (run_dir / f"eval-{rnd}.txt").write_text(f"wins {eval_wins}/{args.eval}\n")
    torch.save(student.state_dict(), run_dir / "final.pt")


if __name__ == "__main__":
    main()
