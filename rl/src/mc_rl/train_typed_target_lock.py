"""Train the typed target-lock model (334-d obs, 8 heads) with RecurrentPPO."""
from __future__ import annotations

import argparse
import json

import gymnasium as gym
from functools import partial
from pathlib import Path

import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from mc_rl.train_target_a_ppo import TaskOutcomeReward
from mc_rl.typed_target_lock import RandomizedTypedTargetLockEnv, TypedTargetLockEnv


class ScaledReward(gym.Wrapper):
    def __init__(self, env, scale: float = 1.0):
        super().__init__(env)
        self.scale = float(scale)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        return obs, reward * self.scale, done, truncated, info


def _scenario_specs(value: str) -> dict:
    out = {}
    for part in str(value).split(";"):
        if not part.strip():
            continue
        pieces = part.strip().split(":")
        port = int(pieces[0])
        max_targets = int(pieces[1]) if len(pieces) > 1 and pieces[1] else 2
        types = [t for t in (pieces[2].split(",") if len(pieces) > 2 and pieces[2] else ["zombie"]) if t]
        out[port] = (max_targets, tuple(types))
    return out


def make_env(port: int, args):
    if args.randomize:
        max_targets, types = _scenario_specs(args.scenario_specs).get(port, (2, ("zombie",)))
        base = RandomizedTypedTargetLockEnv(port=port, max_targets=max_targets, types=types)
    else:
        base = TypedTargetLockEnv(port=port)
    env = TaskOutcomeReward(
        base,
        target_credit=args.target_credit,
        clear_bonus=args.clear_bonus,
        ally_penalty=args.ally_penalty,
        target_masked_penalty=args.target_masked_penalty,
    )
    return ScaledReward(env, args.reward_scale)


def evaluate(model, ports, episodes: int, seed: int) -> dict:
    env = TypedTargetLockEnv(port=ports[0])
    wins = 0
    rows = []
    try:
        for i in range(episodes):
            obs, info = env.reset(seed=seed + i)
            state = None
            start = np.ones((1,), dtype=bool)
            done = False
            steps = 0
            while not done and steps < 100:
                action, state = model.predict(obs, state=state, episode_start=start, deterministic=True)
                start = np.zeros((1,), dtype=bool)
                obs, reward, term, trunc, info = env.step(action)
                done = term or trunc
                steps += 1
            win = info.get("alive") == 0 and float(info.get("selfHealth", 0) or 0) > 0
            wins += int(win)
            rows.append({"win": bool(win), "steps": steps, "selfHP": info.get("selfHealth")})
    finally:
        env.close()
    return {"episodes": episodes, "wins": wins, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ports", default="8912,8913,8914,8915")
    p.add_argument("--steps", type=int, default=2048)
    p.add_argument("--n-steps", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--target-credit", type=float, default=0.10)
    p.add_argument("--clear-bonus", type=float, default=5.0)
    p.add_argument("--ally-penalty", type=float, default=1.0)
    p.add_argument("--target-masked-penalty", type=float, default=1.0)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=60)
    p.add_argument("--checkpoint-every", type=int, default=512)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--reward-scale", type=float, default=1.0)
    p.add_argument("--init", default=None, help="RecurrentPPO checkpoint (e.g. RNN BC) to warm-start")
    p.add_argument("--randomize", action="store_true", help="randomize target count/type/HP/position per episode")
    p.add_argument("--scenario-specs", default="8912:2:zombie;8913:2:zombie,skeleton;8914:2:zombie,skeleton;8915:3:zombie,skeleton,spider")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ports = [int(x) for x in args.ports.split(",") if x.strip()]
    wrappers = [partial(make_env, port, args) for port in ports]
    vec = DummyVecEnv(wrappers) if len(ports) == 1 else SubprocVecEnv(wrappers)
    if args.init:
        model = RecurrentPPO.load(args.init, env=vec, device="cpu")
        model.learning_rate = 3e-4
        model.ent_coef = 0.01
        print(f"warm-started from {args.init}", flush=True)
    else:
        model = RecurrentPPO(
            "MlpLstmPolicy",
            vec,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=2,
            learning_rate=3e-4,
            gamma=0.99,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=[128, 128], lstm_hidden_size=128, n_lstm_layers=1),
            seed=args.seed,
            verbose=1,
            device="cpu",
        )
    callbacks = []
    if args.checkpoint_every > 0:
        callbacks.append(CheckpointCallback(save_freq=args.checkpoint_every, save_path=str(out / "checkpoints"), name_prefix="ppo"))
    model.learn(total_timesteps=args.steps, callback=callbacks or None)
    model.save(out / "policy.zip")
    result = evaluate(model, ports, args.eval_episodes, 60000)
    (out / "eval.json").write_text(json.dumps(result, indent=2))
    print("EVAL", json.dumps({k: v for k, v in result.items() if k != "rows"}))
    vec.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
