"""Independent evaluation of PPO/BC checkpoints against the RL bridge.

Rules enforced here (spec 11.5):

* only ``model.predict(..., deterministic=True)`` is used; the scripted teacher
  never participates in model inference;
* a kill is counted only when ``killConfirmed`` is true or ``reason == "kill"``;
  ``targetDead`` alone is not a kill;
* a timeout is counted only with an explicit flag/reason, never inferred from a
  bare truncation;
* out-of-arena is a separate outcome (terminated, but ``death`` may be false);
* other truncations/terminations are ``incompleteOther`` with their reason;
* the random baseline samples every head and consumes the exact same reset-seed
  order as the model evaluation;
* the JSON records whether the evaluated policy was ``ppo``, ``bc`` or
  ``scripted`` so results cannot be silently relabelled.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from stable_baselines3 import PPO

from .artifacts import (
    EVAL_RUN_MARKERS,
    atomic_write_json,
    iso_now,
    prepare_run_dir,
    read_json,
)
from .env import (
    ACTION_NVEC,
    DEFAULT_TASK,
    PROTOCOL_VERSION,
    TASKS,
    EnvConfigError,
    MinecraftEnv,
    validate_base_url,
)

__all__ = [
    "EvalConfig",
    "classify_episode",
    "evaluate_policy",
    "infer_model_label",
    "run_evaluation",
    "main",
]

_ALLOWED_STAGES = ("stationary", "pursuit")
_ALLOWED_LABELS = ("ppo", "bc", "scripted")
_MAX_SEED = (1 << 53) - 1


@dataclass
class EvalConfig:
    model: Path | None = None
    run_dir: Path = Path("rl/runs/eval")
    episodes: int = 5
    seed: int = 42
    seed_offset: int = 10000
    random_baseline: bool = False
    stage: str = "stationary"
    task: str = DEFAULT_TASK
    max_steps: int = 512
    model_label: str | None = None
    base_url: str = "http://127.0.0.1:8890"
    token: str | None = None
    token_file: str | None = None
    timeout: float = 15.0

    def validate(self) -> None:
        validate_base_url(self.base_url)
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int) or self.episodes < 1:
            raise EnvConfigError("episodes must be a positive integer")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int) or self.max_steps < 1:
            raise EnvConfigError("max_steps must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise EnvConfigError("seed must be an integer")
        if isinstance(self.seed_offset, bool) or not isinstance(self.seed_offset, (int, np.integer)):
            raise EnvConfigError("seed_offset must be an integer")
        if int(self.seed) < 0 or int(self.seed_offset) < 0:
            raise EnvConfigError("seed and seed_offset must be non-negative")
        if int(self.seed) + int(self.seed_offset) + self.episodes - 1 > _MAX_SEED:
            raise EnvConfigError("evaluation seeds must stay JS-safe integers")
        if self.task not in TASKS:
            raise EnvConfigError(f"task must be one of {TASKS}")
        if self.task == "navigate":
            if self.stage != "stationary":
                raise EnvConfigError("stage only applies to the duel task")
        elif self.stage not in _ALLOWED_STAGES:
            raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")
        if self.model_label is not None and self.model_label not in _ALLOWED_LABELS:
            raise EnvConfigError(f"model_label must be one of {_ALLOWED_LABELS}")

    def seeds(self) -> list[int]:
        base = int(self.seed) + int(self.seed_offset)
        return [base + index for index in range(self.episodes)]


def classify_episode(
    terminated: bool, truncated: bool, info: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Classify one finished (or locally capped) episode without guessing.

    Precedence follows the bridge termination order: kill, death, out-of-arena,
    target-lost-unconfirmed, timeout, other.  ``targetDead`` alone is *not* a
    kill; a bare truncation is *not* a timeout.
    """

    info = dict(info or {})
    reason = info.get("reason") if isinstance(info.get("reason"), str) else None
    kill_confirmed = info.get("killConfirmed") is True or reason == "kill"
    success = info.get("success") is True or reason == "success"
    fell = reason == "fell"
    out_of_course = reason == "out-of-course"
    death = info.get("death") is True or reason == "death"
    out_of_arena = info.get("outOfArena") is True or reason == "out-of-arena"
    target_lost = (
        info.get("targetLost") is True
        or info.get("targetDead") is True
        or reason in ("target-lost-unconfirmed", "target-lost", "targetDead", "target-dead")
    )
    timeout = info.get("timeout") is True or reason == "timeout"

    if kill_confirmed:
        outcome = "kill"
    elif success:
        outcome = "success"
    elif death:
        outcome = "death"
    elif fell:
        outcome = "fell"
    elif out_of_arena:
        outcome = "outOfArena"
    elif out_of_course:
        outcome = "outOfCourse"
    elif target_lost:
        outcome = "unconfirmed"
    elif timeout:
        outcome = "timeout"
    elif terminated or truncated:
        outcome = "incompleteOther"
    else:
        outcome = "incompleteOther"

    complete = bool(terminated or truncated)
    return {
        "outcome": outcome,
        "complete": complete,
        "reason": reason,
        "killConfirmed": bool(kill_confirmed),
        "success": bool(success),
        "fell": bool(fell),
        "outOfCourse": bool(out_of_course),
        "death": bool(death),
        "outOfArena": bool(out_of_arena),
        "targetLostUnconfirmed": bool(target_lost),
        "timeout": bool(timeout),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def infer_model_label(path: str | Path) -> str:
    """Infer ppo/bc from filename and sidecar metrics; defaults to ppo."""

    model_path = Path(path).expanduser()
    name = model_path.name.lower()
    parent_name = model_path.parent.name.lower()
    # A BC container is named bc_policy.zip or lives in a bc-* run directory.
    # "ppo-bc-*" is a BC->PPO fine-tune and must stay labelled ppo.
    if "scripted" in name or "scripted" in parent_name:
        return "scripted"
    if name.startswith("bc_policy") or name.startswith("bc-") or parent_name.startswith("bc"):
        return "bc"
    sidecar = model_path.parent / "metrics.json"
    if sidecar.is_file():
        try:
            metrics = read_json(sidecar)
        except Exception:  # noqa: BLE001 - sidecar is advisory only
            metrics = {}
        if isinstance(metrics, dict):
            kind = str(metrics.get("kind", "")).lower()
            if kind == "bc":
                return "bc"
            if kind == "ppo":
                return "ppo"
            if bool(metrics.get("imitationUpdated")) or bool(metrics.get("imitation_updated")):
                return "bc"
    return "ppo"


def _resolve_model_path(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_file():
        return path
    with_zip = path.with_suffix(".zip") if path.suffix != ".zip" else path
    if with_zip.is_file():
        return with_zip
    raise FileNotFoundError(f"model not found: {path} (or {with_zip})")


def _policy_fn_for_model(model: Any) -> Callable[[np.ndarray, np.random.Generator], np.ndarray]:
    def policy(observation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Deterministic model inference only; the teacher is never involved.
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.int64)

    return policy


def _random_policy(observation: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.asarray(
        [int(rng.integers(0, int(n))) for n in ACTION_NVEC], dtype=np.int64
    )


def _json_safe_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def evaluate_policy(
    env: Any,
    *,
    policy: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    seeds: list[int],
    stage: str,
    max_steps: int,
    task: str = DEFAULT_TASK,
) -> dict[str, Any]:
    """Evaluate *policy* over *seeds* in order; return rows and aggregates."""

    rows: list[dict[str, Any]] = []
    status = "completed"
    for index, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        row: dict[str, Any] = {
            "episodeIndex": index,
            "seed": int(seed),
            "task": task,
            "stage": stage,
            "episodeId": None,
            "steps": 0,
            "controlTicks": 0,
            "totalReward": 0.0,
            "outcome": "incompleteOther",
            "reason": "local-step-limit",
            "complete": False,
            "terminated": False,
            "truncated": False,
            "killConfirmed": False,
            "success": False,
            "fell": False,
            "outOfCourse": False,
            "goalDistance": None,
            "death": False,
            "outOfArena": False,
            "targetLostUnconfirmed": False,
            "timeout": False,
            "damageDealt": 0.0,
            "damageTaken": 0.0,
            "rewardComponents": {},
            "attackRequests": 0,
            "attackIssued": 0,
            "wallClockSeconds": 0.0,
            "error": None,
        }
        started = time.monotonic()
        try:
            reset_options: dict[str, Any] = {"task": task}
            if task == "duel":
                reset_options["stage"] = stage
            observation, info = env.reset(seed=int(seed), options=reset_options)
            info = dict(info or {})
            row["episodeId"] = info.get("episodeId") or getattr(env, "episode_id", None)
            previous_self_health = float(observation[0]) * 20.0
            previous_target_health = float(observation[1]) * 20.0
            terminated = False
            truncated = False
            final_info: dict[str, Any] = {}
            for _ in range(max_steps):
                action = np.asarray(policy(observation, rng), dtype=np.int64)
                if action.shape != (len(ACTION_NVEC),):
                    raise RuntimeError(
                        f"policy returned action shape {action.shape}, expected ({len(ACTION_NVEC)},)"
                    )
                observation, reward, terminated, truncated, final_info = env.step(action)
                final_info = dict(final_info or {})
                row["steps"] += 1
                row["totalReward"] += float(reward)
                goal_distance = final_info.get("goalDistance")
                if isinstance(goal_distance, (int, float)) and not isinstance(goal_distance, bool):
                    row["goalDistance"] = float(goal_distance)
                control = final_info.get("controlTicks")
                if isinstance(control, int) and not isinstance(control, bool):
                    row["controlTicks"] += control
                row["attackRequests"] += int(action[4] == 1)
                issued = final_info.get("attackIssued")
                if isinstance(issued, bool):
                    row["attackIssued"] += int(issued)
                elif float(observation[28]) > 0.5:
                    row["attackIssued"] += 1
                target_health = float(observation[1]) * 20.0
                self_health = float(observation[0]) * 20.0
                row["damageDealt"] += max(0.0, previous_target_health - target_health)
                row["damageTaken"] += max(0.0, previous_self_health - self_health)
                previous_target_health = target_health
                previous_self_health = self_health
                components = final_info.get("rewardComponents")
                if isinstance(components, Mapping):
                    bucket = row["rewardComponents"]
                    for key, value in components.items():
                        number = _json_safe_number(value)
                        if number is not None:
                            bucket[str(key)] = round(bucket.get(str(key), 0.0) + number, 6)
                if terminated or truncated:
                    break
            row.update(
                classify_episode(
                    bool(terminated), bool(truncated), final_info
                )
            )
            row["episodeId"] = final_info.get("episodeId") or row["episodeId"]
            if terminated or truncated:
                row["complete"] = True
            else:
                # Evaluation safety cap, not a bridge timeout.
                row["reason"] = "local-step-limit"
                row["complete"] = False
        except BaseException as exc:  # noqa: BLE001 - report, never blind-retry
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            row["outcome"] = "error"
            row["complete"] = False
            row["error"] = {"type": type(exc).__name__, "message": str(exc)[:500]}
            status = "failed"
        row["totalReward"] = round(row["totalReward"], 6)
        row["damageDealt"] = round(row["damageDealt"], 6)
        row["damageTaken"] = round(row["damageTaken"], 6)
        row["wallClockSeconds"] = round(time.monotonic() - started, 6)
        rows.append(row)
        if row["outcome"] == "error":
            # A bridge fault/HTTP conflict may have left this Env unusable; do
            # not retry it and do not continue the seed sequence with it.
            break

    aggregates = _aggregate(rows)
    return {"rows": rows, "aggregates": aggregates, "status": status}


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {
        "kill": 0,
        "success": 0,
        "fell": 0,
        "outOfCourse": 0,
        "death": 0,
        "outOfArena": 0,
        "unconfirmed": 0,
        "timeout": 0,
        "incompleteOther": 0,
        "error": 0,
    }
    for row in rows:
        outcome = row.get("outcome")
        if outcome in counts:
            counts[outcome] += 1
    returns = [float(row["totalReward"]) for row in rows if row.get("outcome") != "error"]
    damage_dealt = [float(row["damageDealt"]) for row in rows if row.get("outcome") != "error"]
    damage_taken = [float(row["damageTaken"]) for row in rows if row.get("outcome") != "error"]
    episode_count = len(rows)
    evaluated = len(returns)
    return {
        "episodes": episode_count,
        "episodesEvaluated": evaluated,
        "kills": counts["kill"],
        "successes": counts["success"],
        "falls": counts["fell"],
        "outOfCourse": counts["outOfCourse"],
        "deaths": counts["death"],
        "timeouts": counts["timeout"],
        "outOfArena": counts["outOfArena"],
        "unconfirmed": counts["unconfirmed"],
        "incompleteOther": counts["incompleteOther"],
        "errors": counts["error"],
        "killRate": (counts["kill"] / evaluated) if evaluated else None,
        "successRate": (counts["success"] / evaluated) if evaluated else None,
        "returns": {
            "sum": round(sum(returns), 6),
            "mean": (sum(returns) / evaluated) if evaluated else None,
            "min": min(returns) if returns else None,
            "max": max(returns) if returns else None,
            "rows": [round(value, 6) for value in returns],
        },
        "damage": {
            "dealtTotal": round(sum(damage_dealt), 6),
            "takenTotal": round(sum(damage_taken), 6),
            "dealtMean": (sum(damage_dealt) / len(damage_dealt)) if damage_dealt else None,
            "takenMean": (sum(damage_taken) / len(damage_taken)) if damage_taken else None,
        },
        "attackRequests": sum(int(row["attackRequests"]) for row in rows),
        "attackIssued": sum(int(row["attackIssued"]) for row in rows),
    }


def _default_env_factory(config: EvalConfig) -> Callable[[], Any]:
    def factory() -> Any:
        return MinecraftEnv(
            config.base_url,
            token=config.token,
            token_file=config.token_file,
            timeout=config.timeout,
            seed=config.seed,
            stage=config.stage,
            task=config.task,
        )

    return factory


def run_evaluation(
    config: EvalConfig,
    *,
    model: Any | None = None,
    env_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run model and/or random-baseline evaluation and write ``evaluation.json``."""

    config.validate()
    if model is None and config.model is None and not config.random_baseline:
        raise EnvConfigError("nothing to evaluate: provide --model or --random-baseline")
    run_dir = prepare_run_dir(config.run_dir, markers=EVAL_RUN_MARKERS)
    created_at = iso_now()
    started = time.monotonic()
    seeds = config.seeds()
    factory = env_factory or _default_env_factory(config)

    model_path: Path | None = None
    label: str | None = None
    if config.model is not None:
        model_path = _resolve_model_path(config.model)
    if config.model_label is not None:
        label = config.model_label
    elif model_path is not None:
        label = infer_model_label(model_path)
    elif model is not None:
        label = "ppo"
    if label == "scripted":
        raise EnvConfigError(
            "evaluate only loads ppo/bc checkpoints; scripted diagnostics belong to mc_rl.smoke"
        )
    if model is not None and label is None:
        label = "ppo"

    config_doc = {
        "schema": "mc-rl-evaluation-config-v1",
        "kind": "evaluation",
        "createdAt": created_at,
        "baseUrl": config.base_url,
        "runDir": str(run_dir),
        "model": str(model_path) if model_path is not None else None,
        "modelLabel": label,
        "randomBaseline": bool(config.random_baseline),
        "episodes": config.episodes,
        "seed": int(config.seed),
        "seedOffset": int(config.seed_offset),
        "seeds": seeds,
        "task": config.task,
        "task": config.task,
        "stage": config.stage,
        "maxSteps": config.max_steps,
        "deterministic": True,
        "teacherUsed": False,
        "protocolVersion": PROTOCOL_VERSION,
    }
    atomic_write_json(run_dir / "config.json", config_doc)

    health: dict[str, Any] | None = None
    health_error: dict[str, str] | None = None
    model_result: dict[str, Any] | None = None
    baseline_result: dict[str, Any] | None = None
    error: BaseException | None = None
    error_tb = None

    try:
        if model is not None or model_path is not None:
            loaded_model = model
            if loaded_model is None:
                loaded_model = PPO.load(str(model_path), device="cpu")
            policy = _policy_fn_for_model(loaded_model)
            env = factory()
            try:
                if hasattr(env, "check_health"):
                    health = env.check_health()
                model_result = evaluate_policy(
                    env,
                    policy=policy,
                    seeds=seeds,
                    stage=config.stage,
                    task=config.task,
                    max_steps=config.max_steps,
                )
            finally:
                try:
                    env.close()
                except BaseException:
                    pass
            model_result["label"] = label
            model_result["path"] = str(model_path) if model_path is not None else None
            model_result["deterministic"] = True
            model_result["teacherUsed"] = False

        if config.random_baseline:
            env = factory()
            try:
                if health is None and hasattr(env, "check_health"):
                    health = env.check_health()
                baseline_result = evaluate_policy(
                    env,
                    policy=_random_policy,
                    seeds=seeds,
                    stage=config.stage,
                    task=config.task,
                    max_steps=config.max_steps,
                )
            finally:
                try:
                    env.close()
                except BaseException:
                    pass
            baseline_result["label"] = "random"
            baseline_result["path"] = None
            baseline_result["deterministic"] = False
            baseline_result["teacherUsed"] = False
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            error = exc
            error_tb = exc.__traceback__
        else:
            error = exc
            error_tb = exc.__traceback__
        health_error = {"type": type(exc).__name__, "message": str(exc)[:500]}

    if health is not None:
        atomic_write_json(
            run_dir / "health.json",
            dict(health, capturedAt=iso_now(), endpoint=config.base_url),
        )

    status = "completed"
    if error is not None:
        status = "failed"
    elif model_result is not None and model_result["status"] != "completed":
        status = "failed"
    elif baseline_result is not None and baseline_result["status"] != "completed":
        status = "failed"

    evaluation: dict[str, Any] = {
        "schema": "mc-rl-evaluation-v1",
        "kind": "evaluation",
        "status": status,
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "walltimeSeconds": round(time.monotonic() - started, 6),
        "baseUrl": config.base_url,
        "protocolVersion": PROTOCOL_VERSION,
        "task": config.task,
        "task": config.task,
        "stage": config.stage,
        "episodesPerPolicy": config.episodes,
        "seed": int(config.seed),
        "seedOffset": int(config.seed_offset),
        "seeds": seeds,
        "maxSteps": config.max_steps,
        "model": model_result,
        "baseline": baseline_result,
        "healthCaptured": health is not None,
        "healthError": health_error,
        "error": (
            {"type": type(error).__name__, "message": str(error)[:700]} if error is not None else None
        ),
        "deterministicModelInference": True,
        "teacherUsed": False,
        "notes": [
            "model.predict(deterministic=True) only; the scripted teacher never participates",
            "kill requires killConfirmed=true or reason=kill; targetDead alone is not a kill",
            "timeout requires an explicit flag/reason; other truncations are incompleteOther",
            "out-of-arena is reported separately even when the death flag is false",
            "these episode counts are small diagnostics, not a stable win-rate estimate",
        ],
    }
    atomic_write_json(run_dir / "evaluation.json", evaluation)
    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.evaluate",
        description="Independent PPO/BC evaluation against the isolated mc-rl-v1 bridge",
    )
    parser.add_argument("--model", default=None, help="PPO/BC checkpoint .zip")
    parser.add_argument("--run-dir", default="rl/runs/eval")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed-offset", type=int, default=10000)
    parser.add_argument("--random-baseline", action="store_true")
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="stationary")
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--model-label", choices=_ALLOWED_LABELS, default=None)
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = EvalConfig(
        model=Path(args.model) if args.model else None,
        run_dir=Path(args.run_dir),
        episodes=args.episodes,
        seed=args.seed,
        seed_offset=args.seed_offset,
        random_baseline=args.random_baseline,
        task=args.task,
        stage=args.stage,
        max_steps=args.max_steps,
        model_label=args.model_label,
        base_url=args.base_url,
        token_file=args.token_file,
        timeout=args.timeout,
    )
    try:
        evaluation = run_evaluation(config)
    except KeyboardInterrupt:
        print("evaluation interrupted; metrics were written if the run directory was created")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"evaluation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    def _summary(block: dict[str, Any] | None) -> str:
        if block is None:
            return "none"
        aggregates = block["aggregates"]
        return (
            f"{block['label']}: episodes={aggregates['episodes']} kills={aggregates['kills']} "
            f"timeouts={aggregates['timeouts']} outOfArena={aggregates['outOfArena']} "
            f"unconfirmed={aggregates['unconfirmed']} meanReturn={aggregates['returns']['mean']}"
        )

    print(
        f"evaluation status={evaluation['status']} seeds={evaluation['seeds']} "
        f"model={_summary(evaluation['model'])} baseline={_summary(evaluation['baseline'])} "
        f"run_dir={config.run_dir}"
    )
    return 0 if evaluation["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
