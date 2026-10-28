"""DAgger-style interactive imitation for the task-oriented RL bridge.

Plain behaviour cloning fails on the duel task because a small number of
movement-head mistakes changes the state distribution: the body is knocked out
of attack range and never closes again.  DAgger fixes the distribution shift by
letting the *current* policy drive the body while the scripted teacher labels
every visited state.  The aggregated dataset is retrained with the existing
offline BC trainer, so no new model container is introduced.

This module never drives the production server.  Every rollout goes through the
authenticated ``mc-rl-v2`` bridge bound to loopback, exactly like the collector
and evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from .artifacts import atomic_write_json, atomic_write_npz, iso_now, prepare_run_dir
from .env import (
    ACTION_NVEC,
    DEFAULT_TASK,
    FEATURE_NAMES,
    OBSERVATION_SIZE,
    PROTOCOL_VERSION,
    TASKS,
    EnvConfigError,
    MinecraftEnv,
    validate_base_url,
)
from .evaluate import classify_episode
from .imitation import (
    BCConfig,
    DEMONSTRATION_SOURCE,
    DUEL_STYLES,
    TEACHER_VERSION,
    load_dataset,
    teacher_action,
    train_bc,
)

__all__ = ["DaggerConfig", "run_dagger", "main"]

_ALLOWED_STAGES = ("stationary", "pursuit")
_MAX_SEED = (1 << 53) - 1
DAGGER_RUN_MARKERS = ("config.json", "metrics.json")


@dataclass
class DaggerConfig:
    base_url: str = "http://127.0.0.1:8890"
    dataset: Path = Path("rl/runs/demos/demonstrations.npz")
    model: Path = Path("rl/runs/bc/bc_policy.zip")
    run_dir: Path = Path("rl/runs/dagger")
    rounds: int = 2
    episodes_per_round: int = 30
    max_steps: int = 40
    seed: int = 5000
    task: str = DEFAULT_TASK
    stage: str = "stationary"
    opponent: str = "zombie"
    loadout: dict[str, Any] | None = None
    duel_style: str = "basic"
    epochs: int = 300
    batch_size: int = 128
    learning_rate: float = 0.001
    device: str = "cpu"
    token: str | None = None
    token_file: str | None = None
    timeout: float = 15.0

    def validate(self) -> None:
        validate_base_url(self.base_url)
        if not Path(self.dataset).expanduser().is_file():
            raise EnvConfigError(f"dataset not found: {self.dataset}")
        if not Path(self.model).expanduser().is_file():
            raise EnvConfigError(f"initial model not found: {self.model}")
        if isinstance(self.rounds, bool) or not isinstance(self.rounds, int) or self.rounds < 1:
            raise EnvConfigError("rounds must be a positive integer")
        if (
            isinstance(self.episodes_per_round, bool)
            or not isinstance(self.episodes_per_round, int)
            or self.episodes_per_round < 1
        ):
            raise EnvConfigError("episodes_per_round must be a positive integer")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise EnvConfigError("max_steps must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise EnvConfigError("seed must be an integer")
        if not 0 <= int(self.seed) <= _MAX_SEED:
            raise EnvConfigError("seed must be a JS-safe non-negative integer")
        if self.task not in TASKS:
            raise EnvConfigError(f"task must be one of {TASKS}")
        if self.duel_style not in DUEL_STYLES:
            raise EnvConfigError(f"duel_style must be one of {DUEL_STYLES}")
        if self.task == "combat" and self.opponent not in ("zombie", "skeleton", "creeper"):
            raise EnvConfigError("opponent must be zombie, skeleton or creeper")
        if self.task in ("navigate", "combat"):
            if self.task == "navigate" and self.stage != "stationary":
                raise EnvConfigError("stage only applies to the duel task")
        elif self.stage not in _ALLOWED_STAGES:
            raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")
        if self.device != "cpu":
            raise EnvConfigError("DAgger rollouts run with the CPU-only contract")
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs < 1
        ):
            raise EnvConfigError("epochs must be a positive integer")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size < 1
        ):
            raise EnvConfigError("batch_size must be a positive integer")
        if not isinstance(self.learning_rate, (int, float)) or not np.isfinite(self.learning_rate):
            raise EnvConfigError("learning_rate must be finite")
        if self.learning_rate <= 0:
            raise EnvConfigError("learning_rate must be > 0")


def _reset_options(config: DaggerConfig) -> dict[str, Any]:
    options: dict[str, Any] = {"task": config.task}
    if config.task == "duel":
        options["stage"] = config.stage
    elif config.task == "combat":
        options["opponent"] = config.opponent
        if config.loadout is not None:
            options["loadout"] = config.loadout
    return options


def rollout_episode(
    env: Any,
    model: Any,
    *,
    seed: int,
    task: str,
    options: dict[str, Any],
    max_steps: int,
    duel_style: str = "basic",
    opponent: str = "zombie",
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Run one learner-driven episode and label every state with the teacher."""

    bucket: dict[str, list[Any]] = {
        "observations": [],
        "actions": [],
        "rewards": [],
        "terminated": [],
        "truncated": [],
        "episodeIds": [],
    }
    observation, info = env.reset(seed=seed, options=dict(options))
    info = dict(info or {})
    episode_id = info.get("episodeId")
    if not isinstance(episode_id, str) or not episode_id:
        raise RuntimeError("reset did not provide an episodeId")
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    final_info: dict[str, Any] = {}
    for _ in range(max_steps):
        label = teacher_action(observation, task, duel_style=duel_style, opponent=opponent)
        action, _ = model.predict(observation, deterministic=True)
        bucket["observations"].append(np.asarray(observation, dtype=np.float32).copy())
        bucket["actions"].append(np.asarray(label, dtype=np.int64).copy())
        bucket["episodeIds"].append(episode_id)
        observation, reward, terminated, truncated, final_info = env.step(
            np.asarray(action, dtype=np.int64)
        )
        bucket["rewards"].append(float(reward))
        bucket["terminated"].append(bool(terminated))
        bucket["truncated"].append(bool(truncated))
        total_reward += float(reward)
        steps += 1
        if terminated or truncated:
            break
    final_info = dict(final_info or {})
    classification = classify_episode(bool(terminated), bool(truncated), final_info)
    if not (terminated or truncated):
        classification["reason"] = "local-step-limit"
        classification["outcome"] = "incompleteOther"
        classification["complete"] = False
    meta = {
        "seed": int(seed),
        "episodeId": episode_id,
        "steps": steps,
        "totalReward": round(total_reward, 6),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        **classification,
    }
    return bucket, meta


def _stack_rollouts(
    buckets: list[dict[str, list[Any]]],
    base_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    def concat(key: str, dtype: Any) -> np.ndarray:
        pieces: list[np.ndarray] = []
        if base_arrays is not None and key in base_arrays:
            pieces.append(np.asarray(base_arrays[key], dtype=dtype))
        for bucket in buckets:
            values = bucket[key]
            if not values:
                continue
            if key == "observations":
                pieces.append(np.stack(values).astype(dtype, copy=False))
            else:
                pieces.append(np.asarray(values, dtype=dtype))
        if not pieces:
            width = OBSERVATION_SIZE
            if base_arrays is not None and "observations" in base_arrays:
                width = int(np.asarray(base_arrays["observations"]).shape[1])
            return np.zeros((0, width) if key == "observations" else (0,), dtype=dtype)
        return np.concatenate(pieces, axis=0)

    return {
        "observations": concat("observations", np.float32),
        "actions": concat("actions", np.int64),
        "episodeIds": concat("episodeIds", str),
        "rewards": concat("rewards", np.float32),
        "terminated": concat("terminated", bool),
        "truncated": concat("truncated", bool),
    }


def run_dagger(
    config: DaggerConfig,
    *,
    env: Any | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    """Run ``config.rounds`` learner rollouts + retraining cycles."""

    config.validate()
    run_dir = prepare_run_dir(config.run_dir, markers=DAGGER_RUN_MARKERS)
    created_at = iso_now()
    started = time.monotonic()
    dataset = load_dataset(config.dataset)
    base_arrays = {
        key: np.asarray(value)
        for key, value in dataset.arrays.items()
        if key in {"observations", "actions", "episodeIds", "rewards", "terminated", "truncated"}
    }
    model_obj = model if model is not None else PPO.load(str(config.model), device=config.device)
    env_obj = env
    rounds: list[dict[str, Any]] = []
    error: BaseException | None = None
    error_tb = None
    config_doc = {
        "schema": "mc-rl-dagger-config-v1",
        "kind": "dagger",
        "createdAt": created_at,
        "baseUrl": config.base_url,
        "runDir": str(run_dir),
        "dataset": str(config.dataset),
        "initialModel": str(config.model),
        "rounds": config.rounds,
        "episodesPerRound": config.episodes_per_round,
        "maxSteps": config.max_steps,
        "seed": int(config.seed),
        "task": config.task,
        "stage": config.stage,
        "opponent": config.opponent,
        "duelStyle": config.duel_style,
        "epochs": config.epochs,
        "batchSize": config.batch_size,
        "learningRate": config.learning_rate,
        "teacher": TEACHER_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "training": True,
    }
    atomic_write_json(run_dir / "config.json", config_doc)

    try:
        if env_obj is None:
            env_obj = MinecraftEnv(
                config.base_url,
                token=config.token,
                token_file=config.token_file,
                timeout=config.timeout,
                seed=config.seed,
                task=config.task,
                stage=config.stage,
            )
        for round_index in range(config.rounds):
            round_dir = run_dir / f"round-{round_index + 1}"
            round_dir.mkdir(parents=True, exist_ok=True)
            buckets: list[dict[str, list[Any]]] = []
            episodes: list[dict[str, Any]] = []
            round_started = time.monotonic()
            for index in range(config.episodes_per_round):
                episode_seed = int(config.seed) + round_index * config.episodes_per_round + index
                bucket, meta = rollout_episode(
                    env_obj,
                    model_obj,
                    seed=episode_seed,
                    task=config.task,
                    options=_reset_options(config),
                    max_steps=config.max_steps,
                    duel_style=config.duel_style,
                    opponent=config.opponent,
                )
                buckets.append(bucket)
                episodes.append(meta)
            arrays = _stack_rollouts(buckets, base_arrays)
            round_id = f"dagger-{round_index + 1}"
            meta_doc = dict(dataset.meta)
            meta_doc.update(
                {
                    "schema": "mc-rl-demonstrations-v1",
                    "source": DEMONSTRATION_SOURCE,
                    "training": False,
                    "teacher": TEACHER_VERSION,
                    "protocolVersion": PROTOCOL_VERSION,
                    "task": config.task,
                    "stage": config.stage,
                    "dagger": {
                        "round": round_index + 1,
                        "baseDataset": str(config.dataset),
                        "episodes": len(episodes),
                        "maxSteps": config.max_steps,
                        "seedBase": int(config.seed),
                    },
                    "featureNames": list(dataset.meta.get("featureNames") or FEATURE_NAMES),
                    "actionNvec": list(dataset.meta.get("actionNvec") or ACTION_NVEC),
                    "episodes": episodes,
                }
            )
            dataset_path = round_dir / "aggregated.npz"
            atomic_write_npz(
                dataset_path,
                dict(arrays, meta=np.asarray(json.dumps(meta_doc))),
            )
            policy_dir = round_dir / "bc"
            bc_metrics = train_bc(
                BCConfig(
                    dataset=dataset_path,
                    run_dir=policy_dir,
                    epochs=config.epochs,
                    batch_size=config.batch_size,
                    learning_rate=config.learning_rate,
                    seed=int(config.seed) + round_index,
                    device=config.device,
                )
            )
            model_obj = PPO.load(str(policy_dir / "bc_policy.zip"), device=config.device)
            outcomes: dict[str, int] = {}
            for episode in episodes:
                outcome = str(episode.get("outcome"))
                outcomes[outcome] = outcomes.get(outcome, 0) + 1
            round_doc = {
                "round": round_index + 1,
                "roundId": round_id,
                "episodes": len(episodes),
                "transitionsAdded": int(
                    sum(len(bucket["observations"]) for bucket in buckets)
                ),
                "transitionsTotal": int(arrays["observations"].shape[0]),
                "outcomes": outcomes,
                "episodeRows": episodes,
                "aggregatedDataset": str(dataset_path),
                "policy": str(policy_dir / "bc_policy.zip"),
                "bcStatus": bc_metrics.get("status"),
                "bcEvaluation": bc_metrics.get("evaluation"),
                "walltimeSeconds": round(time.monotonic() - round_started, 6),
            }
            rounds.append(round_doc)
            atomic_write_json(round_dir / "round.json", round_doc)
    except BaseException as exc:  # noqa: BLE001
        error = exc
        error_tb = exc.__traceback__
    finally:
        if env_obj is not None:
            try:
                env_obj.close()
            except BaseException:
                pass

    final_policy = None
    if rounds:
        final_policy = rounds[-1]["policy"]
    metrics = {
        "schema": "mc-rl-dagger-metrics-v1",
        "kind": "dagger",
        "status": "failed" if error is not None else "completed",
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "walltimeSeconds": round(time.monotonic() - started, 6),
        "baseUrl": config.base_url,
        "protocolVersion": PROTOCOL_VERSION,
        "task": config.task,
        "stage": config.stage,
        "rounds": rounds,
        "finalPolicy": final_policy,
        "error": (
            {"type": type(error).__name__, "message": str(error)[:700]}
            if error is not None
            else None
        ),
        "note": "DAgger labels learner-visited states with the scripted teacher; retraining is offline BC.",
    }
    atomic_write_json(run_dir / "metrics.json", metrics)
    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.dagger",
        description="DAgger correction for the isolated mc-rl-v2 bridge",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--episodes-per-round", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--duel-style", choices=DUEL_STYLES, default="basic")
    parser.add_argument("--opponent", choices=("zombie","skeleton","creeper","spider"), default="zombie")
    parser.add_argument("--loadout", default=None, help="JSON loadout for combat")
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="stationary")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = DaggerConfig(
        base_url=args.base_url,
        dataset=Path(args.dataset),
        model=Path(args.model),
        run_dir=Path(args.run_dir),
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        max_steps=args.max_steps,
        seed=args.seed,
        task=args.task,
        opponent=args.opponent,
        duel_style=args.duel_style,
        stage=args.stage,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        token_file=args.token_file,
        timeout=args.timeout,
    )
    try:
        metrics = run_dagger(config)
    except KeyboardInterrupt:
        print("dagger interrupted; metrics were written if the run directory was created")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"dagger failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        "dagger status={status} rounds={rounds} final_policy={policy} run_dir={run_dir}".format(
            status=metrics["status"],
            rounds=len(metrics["rounds"]),
            policy=metrics["finalPolicy"],
            run_dir=config.run_dir,
        )
    )
    return 0 if metrics["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
