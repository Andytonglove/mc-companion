"""Self-play league for the 334-d target-head model on the two-bot bridge.

A = learner (target-head RecurrentPPO), B = frozen target-head opponent.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv

from mc_rl.two_bot_target_env import TwoBotTargetEnv


def evaluate(model, port: int, opponent: str | None, episodes: int, seed: int) -> dict:
    env = TwoBotTargetEnv(port=port, opponent_path=opponent)
    wins = 0; rows = []
    try:
        for i in range(episodes):
            obs, info = env.reset(seed=seed + i)
            state = None; start = np.ones((1,), dtype=bool)
            done = False; steps = 0
            while not done and steps < 120:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc; steps += 1
            win = bool(info.get("bDied")) or float(info.get("oppHealth", 20) or 20) <= 0
            wins += int(win); rows.append({"win": bool(win), "steps": steps})
    finally:
        env.close()
    return {"episodes": episodes, "wins": wins, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8899)
    p.add_argument("--opponent", default="runs/typed-target-bc-mixed/ppo4k/checkpoints/ppo_2048_steps.zip")
    p.add_argument("--opponents", default=None, help="comma-separated frozen opponent pool")
    p.add_argument("--randomize", action="store_true")
    p.add_argument("--rand-distance-min", type=float, default=2.5)
    p.add_argument("--rand-distance-max", type=float, default=7.5)
    p.add_argument("--rand-health-min", type=int, default=10)
    p.add_argument("--rand-health-max", type=int, default=20)
    p.add_argument("--init", default=None)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--eval-episodes", type=int, default=10)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = [p.strip() for p in a.opponents.split(",") if p.strip()] if a.opponents else [a.opponent]
    env = DummyVecEnv([lambda: TwoBotTargetEnv(port=a.port, opponent_paths=paths, randomize=a.randomize,
                                        randomize_distance=(a.rand_distance_min, a.rand_distance_max),
                                        randomize_health=(a.rand_health_min, a.rand_health_max))])
    if a.init:
        model = RecurrentPPO.load(a.init, env=env, device="cpu")
        model.learning_rate = 3e-4
        print(f"warm-started from {a.init}", flush=True)
    else:
        model = RecurrentPPO("MlpLstmPolicy", env, n_steps=a.n_steps, batch_size=128, n_epochs=2,
                             learning_rate=3e-4, gamma=0.99, ent_coef=0.01,
                             policy_kwargs=dict(net_arch=[128, 128], lstm_hidden_size=128, n_lstm_layers=1),
                             seed=a.seed, device="cpu", verbose=1)
    model.learn(total_timesteps=a.steps)
    model.save(out / "policy.zip")
    result = evaluate(model, a.port, a.opponent, a.eval_episodes, 60000)
    (out / "eval.json").write_text(json.dumps(result, indent=2))
    print("EVAL", json.dumps({k: v for k, v in result.items() if k != "rows"}))
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
