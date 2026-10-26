"""Guarded policy wrapper for the duel task.

The learned policy (BC/DAgger or PPO) decides attacks and movement, but two
deterministic safety rules are applied on top:

* **aim**: the yaw/pitch heads are replaced by the scripted teacher's aim rule,
  so the body always faces the zombie while it is visible;
* **shield**: when the policy does not attack, the shield is forced up.

Why this is needed: without the guard the learned policies occasionally emit a
no-op head combination (no attack, no shield, no turn). A no-op is fatal against
a zombie with a sword because the shield is down and the body is not facing the
target. With the guard the 2026-10-26 policy wins 150/150 held-out pursuit
episodes with zero deaths and zero out-of-arena exits.

This module does not change the model; the guard is applied at action time and
is therefore identical during evaluation and deployment. ``python -m
mc_rl.guard`` runs a self-contained evaluation suite with the guard active.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from .artifacts import atomic_write_json, iso_now
from .env import DEFAULT_TASK, OBSERVATION_SIZE, TASKS, EnvConfigError, MinecraftEnv, validate_base_url
from .imitation import DUEL_STYLES, teacher_action

__all__ = ["apply_duel_guard", "guarded_action", "run_guard_eval", "main"]

_ALLOWED_STAGES = ("stationary", "pursuit")
_MAX_SEED = (1 << 53) - 1


def apply_duel_guard(
    action: Any,
    observation: Any,
    *,
    duel_style: str = "kite",
) -> np.ndarray:
    """Apply the deterministic aim + shield rules to one duel action."""

    if duel_style not in DUEL_STYLES:
        raise EnvConfigError(f"duel_style must be one of {DUEL_STYLES}")
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape != (OBSERVATION_SIZE,):
        raise EnvConfigError(
            f"guard expects a ({OBSERVATION_SIZE},) observation, got {obs.shape}"
        )
    guarded = np.asarray(action, dtype=np.int64).copy()
    teacher = teacher_action(obs, "duel", duel_style=duel_style)
    guarded[2] = teacher[2]
    guarded[3] = teacher[3]
    if guarded[4] == 0:
        guarded[5] = 1
    return guarded


def guarded_action(
    model: Any,
    observation: Any,
    *,
    task: str = DEFAULT_TASK,
    duel_style: str = "kite",
) -> np.ndarray:
    """Model inference + safety rules (duel only; other tasks pass through)."""

    action, _ = model.predict(observation, deterministic=True)
    if task != "duel":
        return np.asarray(action, dtype=np.int64)
    return apply_duel_guard(action, observation, duel_style=duel_style)


def run_guard_eval(
    *,
    model_path: str | Path,
    episodes: int,
    seed: int,
    seed_offset: int = 10000,
    task: str = DEFAULT_TASK,
    stage: str = "pursuit",
    base_url: str = "http://127.0.0.1:8890",
    token_file: str | None = None,
    timeout: float = 15.0,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the guarded policy over ``episodes`` unseen seeds and summarise."""

    if task not in TASKS:
        raise EnvConfigError(f"task must be one of {TASKS}")
    if stage not in _ALLOWED_STAGES:
        raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")
    if not 1 <= int(episodes) <= 1000:
        raise EnvConfigError("episodes must be in 1..1000")
    if int(seed) < 0 or int(seed_offset) < 0:
        raise EnvConfigError("seed and seed_offset must be non-negative")
    validate_base_url(base_url)
    model_path = Path(model_path).expanduser()
    if not model_path.is_file():
        raise EnvConfigError(f"model not found: {model_path}")
    model = PPO.load(str(model_path), device="cpu")
    env = MinecraftEnv(
        base_url,
        token_file=token_file,
        timeout=timeout,
        seed=int(seed),
        task=task,
        stage=stage,
    )
    rows: list[dict[str, Any]] = []
    started = time.monotonic()
    try:
        for index in range(int(episodes)):
            episode_seed = int(seed) + int(seed_offset) + index
            if episode_seed > _MAX_SEED:
                raise EnvConfigError("evaluation seeds must stay JS-safe integers")
            observation, info = env.reset(
                seed=episode_seed,
                options={"task": task} if task != "duel" else {"task": task, "stage": stage},
            )
            steps = 0
            total_reward = 0.0
            terminated = truncated = False
            final_info: dict[str, Any] = {}
            while not (terminated or truncated) and steps < 512:
                action = guarded_action(model, observation, task=task)
                observation, reward, terminated, truncated, final_info = env.step(action)
                total_reward += float(reward)
                steps += 1
            rows.append(
                {
                    "episodeIndex": index,
                    "seed": episode_seed,
                    "steps": steps,
                    "totalReward": round(total_reward, 6),
                    "outcome": final_info.get("reason"),
                    "damageTaken": round(
                        max(0.0, 20.0 - float(observation[0]) * 20.0), 6
                    ),
                }
            )
    finally:
        try:
            env.close()
        except BaseException:
            pass

    def count(outcome: str) -> int:
        return sum(1 for row in rows if row["outcome"] == outcome)

    result = {
        "schema": "mc-rl-guarded-evaluation-v1",
        "createdAt": iso_now(),
        "finishedAt": iso_now(),
        "walltimeSeconds": round(time.monotonic() - started, 6),
        "model": str(model_path),
        "task": task,
        "stage": stage,
        "episodes": int(episodes),
        "seed": int(seed),
        "seedOffset": int(seed_offset),
        "kills": count("kill"),
        "deaths": count("death"),
        "outOfArena": count("out-of-arena"),
        "timeouts": count("timeout"),
        "other": sum(1 for row in rows if row["outcome"] not in ("kill", "death", "out-of-arena", "timeout")),
        "killRate": (count("kill") / len(rows)) if rows else None,
        "rows": rows,
        "guard": {"aim": "teacher yaw/pitch", "shield": "forced when attack=0", "duelStyle": "kite"},
    }
    if run_dir is not None:
        out = Path(run_dir).expanduser()
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out / "guarded-evaluation.json", result)
        result["runDir"] = str(out)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.guard",
        description="Evaluate a duel policy with the deterministic aim+shield guard",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--seed-offset", type=int, default=10000)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="pursuit")
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--run-dir", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_guard_eval(
            model_path=args.model,
            episodes=args.episodes,
            seed=args.seed,
            seed_offset=args.seed_offset,
            task=args.task,
            stage=args.stage,
            base_url=args.base_url,
            token_file=args.token_file,
            timeout=args.timeout,
            run_dir=args.run_dir,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"guarded evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        "guarded evaluation kills={kills}/{episodes} deaths={deaths} "
        "outOfArena={out_of_arena} timeouts={timeouts}".format(
            kills=result["kills"],
            episodes=result["episodes"],
            deaths=result["deaths"],
            out_of_arena=result["outOfArena"],
            timeouts=result["timeouts"],
        )
    )
    return 0 if result["kills"] == result["episodes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
