"""Warm-start / evaluate the 334-d target-head learner in the 2v2 N-bot env.

A1 is learned (target-head RecurrentPPO); A2/B1/B2 are the bridge's scripted
bots.  The warm start is the two-bot 8k checkpoint, which uses the same 334-d
observation and 8-head action, so no adapter is needed.

Evaluation counts team wins (team B wiped), not individual HP.  A 50-seed
evaluation must be run explicitly (``--eval-episodes 50``); a short training
run or a 10-episode eval is not evidence of 2v2 success.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

from mc_rl.nbot_target_env import NbotTargetEnv

DEFAULT_INIT = "runs/two-bot-target-8k/policy.zip"


def evaluate(model, port: int, episodes: int, seed: int) -> dict:
    env = NbotTargetEnv(port=port)
    wins = 0
    rows = []
    try:
        for i in range(episodes):
            obs, info = env.reset(seed=seed + i)
            state = None
            start = np.ones((1,), dtype=bool)
            done = False
            steps = 0
            while not done and steps < 240:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
                steps += 1
            win = bool(info.get("won")) or bool(info.get("bTeamWiped"))
            wins += int(win)
            rows.append({
                "win": bool(win),
                "steps": steps,
                "selfHP": info.get("teamHP", {}).get("A1"),
                "teamHP": info.get("teamHP"),
            })
    finally:
        env.close()
    return {"episodes": episodes, "wins": wins, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8920)
    p.add_argument("--init", default=DEFAULT_INIT, help="warm-start checkpoint (334-d target head)")
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed", type=int, default=60000)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--n-epochs", type=int, default=2)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=None)
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--rand-distance-min", type=float, default=2.5)
    p.add_argument("--rand-distance-max", type=float, default=7.5)
    p.add_argument("--rand-health-min", type=int, default=10)
    p.add_argument("--rand-health-max", type=int, default=20)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([lambda: NbotTargetEnv(
        port=a.port,
        randomize=a.randomize,
        randomize_distance=(a.rand_distance_min, a.rand_distance_max),
        randomize_health=(a.rand_health_min, a.rand_health_max),
    )])
    if a.init:
        model = RecurrentPPO.load(a.init, env=env, device="cpu")
        model.learning_rate = a.learning_rate
        model.n_epochs = a.n_epochs
        model.clip_range = (lambda _progress: a.clip_range)
        if a.target_kl is not None:
            model.target_kl = a.target_kl
        print(f"warm-started from {a.init} lr={a.learning_rate}", flush=True)
    else:
        model = RecurrentPPO(
            "MlpLstmPolicy", env, n_steps=a.n_steps, batch_size=128, n_epochs=a.n_epochs,
            learning_rate=a.learning_rate, gamma=0.99, ent_coef=0.01,
            clip_range=(lambda _progress: a.clip_range),
            target_kl=a.target_kl if a.target_kl is not None else None,
            policy_kwargs=dict(net_arch=[128, 128], lstm_hidden_size=128, n_lstm_layers=1),
            seed=a.seed, device="cpu", verbose=1,
        )
    model.learn(total_timesteps=a.steps)
    model.save(out / "policy.zip")
    env.close()
    result = evaluate(model, a.port, a.eval_episodes, a.eval_seed)
    (out / "eval.json").write_text(json.dumps(result, indent=2))
    print("EVAL", json.dumps({k: v for k, v in result.items() if k != "rows"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
