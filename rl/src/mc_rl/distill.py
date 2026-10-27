"""Distill the per-opponent policy portfolio into one demonstration dataset.

The combat experiments produced specialists: a zero-damage creeper policy, the
old balanced BC for zombie/skeleton, and a unified policy that is best on
spider.  This module rolls those experts out per opponent and writes a normal
``demonstrations.npz`` so the ordinary BC trainer can fit a single student
policy that routes on the opponent-type observation features.

Usage::

    python -B -m mc_rl.distill --base-url http://127.0.0.1:8890 \
        --run-dir runs/demos-combat-distill-1 --episodes 30 --seed 18000

The expert paths default to the artifacts in this workspace; override them with
``--zombie-expert`` etc.  The student is trained separately with
``mc_rl.imitation train``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from .artifacts import atomic_write_json, atomic_write_npz, iso_now, prepare_run_dir
from .env import (
    ACTION_NVEC_COMBAT,
    COMBAT_FEATURE_NAMES,
    COMBAT_OBSERVATION_SIZE,
    COMBAT_OPPONENTS,
    EnvConfigError,
    MinecraftEnv,
    validate_base_url,
)
from .imitation import DEMONSTRATION_SOURCE, TEACHER_VERSION

__all__ = ["DistillConfig", "distill_portfolio", "main"]

DEFAULT_EXPERTS: dict[str, str] = {
    "zombie": "rl/runs/combat-melee-final/policy.zip",
    "skeleton": "rl/runs/combat-melee-final/policy.zip",
    "creeper": "rl/runs/combat-creeper-zero/policy.zip",
    "spider": "rl/runs/dagger-combat-melee-mixed-3-skeleton/round-1/bc/bc_policy.zip",
}
DEMO_MARKERS = ("config.json", "demonstrations.npz")
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_model(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (_REPO_ROOT / candidate)
_MAX_SEED = (1 << 53) - 1


@dataclass
class DistillConfig:
    base_url: str = "http://127.0.0.1:8890"
    run_dir: Path = Path("rl/runs/demos-combat-distill")
    episodes: int = 30
    max_steps: int = 100
    seed: int = 18000
    experts: dict[str, Path] = field(default_factory=lambda: {k: Path(v) for k, v in DEFAULT_EXPERTS.items()})
    token: str | None = None
    token_file: str | None = None
    timeout: float = 15.0

    def validate(self) -> None:
        validate_base_url(self.base_url)
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int) or self.episodes < 2:
            raise EnvConfigError("episodes must be an integer >= 2")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise EnvConfigError("max_steps must be a positive integer")
        if not 0 <= int(self.seed) <= _MAX_SEED - self.episodes * len(COMBAT_OPPONENTS):
            raise EnvConfigError("seed + episodes must stay a JS-safe integer")
        for opponent, path in self.experts.items():
            if opponent not in COMBAT_OPPONENTS:
                raise EnvConfigError(f"unknown opponent in expert map: {opponent}")
            if not _resolve_model(path).is_file():
                raise EnvConfigError(f"expert model not found for {opponent}: {path}")


def distill_portfolio(config: DistillConfig) -> dict[str, Any]:
    config.validate()
    run_dir = prepare_run_dir(config.run_dir, markers=DEMO_MARKERS)
    started = time.monotonic()
    env = MinecraftEnv(
        config.base_url,
        token=config.token,
        token_file=config.token_file,
        timeout=config.timeout,
        task="combat",
    )
    models = {opponent: PPO.load(str(_resolve_model(path)), device="cpu") for opponent, path in config.experts.items()}
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    episode_ids: list[str] = []
    rewards: list[float] = []
    terminated: list[bool] = []
    truncated: list[bool] = []
    episodes_meta: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    try:
        for opponent in COMBAT_OPPONENTS:
            model = models[opponent]
            counts[opponent] = 0
            for index in range(config.episodes):
                seed = int(config.seed) + list(COMBAT_OPPONENTS).index(opponent) * config.episodes + index
                observation, info = env.reset(
                    seed=seed,
                    options={"task": "combat", "opponent": opponent},
                )
                episode_id = str(info.get("episodeId") or env.episode_id)
                steps = 0
                total_reward = 0.0
                final_info: dict[str, Any] = {}
                term = trunc = False
                while not (term or trunc) and steps < config.max_steps:
                    action, _ = model.predict(observation, deterministic=True)
                    action = np.asarray(action, dtype=np.int64).copy()
                    observations.append(np.asarray(observation, dtype=np.float32).copy())
                    actions.append(action)
                    episode_ids.append(f"{opponent}-{episode_id}")
                    observation, reward, term, trunc, final_info = env.step(action)
                    rewards.append(float(reward))
                    terminated.append(bool(term))
                    truncated.append(bool(trunc))
                    total_reward += float(reward)
                    steps += 1
                counts[opponent] += steps
                episodes_meta.append(
                    {
                        "opponent": opponent,
                        "seed": seed,
                        "episodeId": episode_id,
                        "steps": steps,
                        "totalReward": round(total_reward, 6),
                        "reason": final_info.get("reason"),
                        "selfHealth": final_info.get("selfHealth"),
                        "terminated": bool(term),
                        "truncated": bool(trunc),
                    }
                )
                print(
                    f"{opponent} episode {index + 1}/{config.episodes} "
                    f"seed={seed} steps={steps} reason={final_info.get('reason')}",
                    file=sys.stderr,
                )
    finally:
        try:
            env.close()
        except BaseException:
            pass

    meta = {
        "schema": "mc-rl-demonstrations-v1",
        "createdAt": iso_now(),
        "source": DEMONSTRATION_SOURCE,
        "teacher": "portfolio-distill-v1",
        "training": False,
        "complete": True,
        "task": "combat",
        "opponent": "mixed",
        "observationSize": COMBAT_OBSERVATION_SIZE,
        "featureNames": list(COMBAT_FEATURE_NAMES),
        "actionNvec": list(ACTION_NVEC_COMBAT),
        "seedBase": int(config.seed),
        "episodes": len(episodes_meta),
        "experts": {k: str(v) for k, v in config.experts.items()},
        "counts": counts,
        "episodeRows": episodes_meta,
        "walltimeSeconds": round(time.monotonic() - started, 6),
    }
    atomic_write_npz(
        run_dir / "demonstrations.npz",
        {
            "observations": np.asarray(observations, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "episodeIds": np.asarray(episode_ids),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "terminated": np.asarray(terminated, dtype=bool),
            "truncated": np.asarray(truncated, dtype=bool),
            "meta": np.asarray(json.dumps(meta)),
        },
    )
    atomic_write_json(run_dir / "config.json", meta)
    result = {
        "status": "complete",
        "runDir": str(run_dir),
        "episodes": len(episodes_meta),
        "transitions": len(observations),
        "counts": counts,
        "npz": str(run_dir / "demonstrations.npz"),
    }
    atomic_write_json(run_dir / "metrics.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -B -m mc_rl.distill")
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--run-dir", default="rl/runs/demos-combat-distill")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=18000)
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    for opponent in COMBAT_OPPONENTS:
        parser.add_argument(f"--{opponent}-expert", default=DEFAULT_EXPERTS[opponent])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    experts = {opponent: Path(getattr(args, f"{opponent}_expert")) for opponent in COMBAT_OPPONENTS}
    config = DistillConfig(
        base_url=args.base_url,
        run_dir=Path(args.run_dir),
        episodes=args.episodes,
        max_steps=args.max_steps,
        seed=args.seed,
        experts=experts,
        token_file=args.token_file,
        timeout=args.timeout,
    )
    try:
        result = distill_portfolio(config)
    except Exception as exc:  # noqa: BLE001
        print(f"distillation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        "distillation status={status} episodes={episodes} transitions={transitions} "
        "npz={npz}".format(**result)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
