"""Diagnostics-only scripted/random smoke runs.

The smoke runner is for checking that the bridge, observation/action plumbing
and episode accounting work.  It **never** trains and never claims a learning
result: ``training=false``, ``scoreEligible=false`` and
``killsAreModelScore=false`` are always written to ``smoke.json``.  Scripted
kills are teacher diagnostics, not model performance.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .artifacts import (
    SMOKE_RUN_MARKERS,
    append_jsonl,
    atomic_write_json,
    iso_now,
    prepare_run_dir,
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
from .evaluate import classify_episode
from .imitation import DUEL_STYLES, teacher_action

__all__ = ["SmokeConfig", "run_smoke", "main"]

_ALLOWED_STAGES = ("stationary", "pursuit")
_ALLOWED_POLICIES = ("scripted", "random")
_MAX_SEED = (1 << 53) - 1


@dataclass
class SmokeConfig:
    base_url: str = "http://127.0.0.1:8890"
    run_dir: Path = Path("rl/runs/smoke")
    policy: str = "scripted"
    steps: int = 128
    seed: int = 42
    task: str = DEFAULT_TASK
    stage: str = "stationary"
    duel_style: str = "basic"
    token: str | None = None
    token_file: str | None = None
    timeout: float = 15.0

    def validate(self) -> None:
        validate_base_url(self.base_url)
        if self.policy not in _ALLOWED_POLICIES:
            raise EnvConfigError(f"policy must be one of {_ALLOWED_POLICIES}")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise EnvConfigError("steps must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise EnvConfigError("seed must be an integer")
        if not 0 <= int(self.seed) <= _MAX_SEED:
            raise EnvConfigError("seed must be a JS-safe non-negative integer")
        if int(self.seed) + self.steps - 1 > _MAX_SEED:
            raise EnvConfigError("seed + steps - 1 must stay a JS-safe integer")
        if self.task not in TASKS:
            raise EnvConfigError(f"task must be one of {TASKS}")
        if self.duel_style not in DUEL_STYLES:
            raise EnvConfigError(f"duel_style must be one of {DUEL_STYLES}")
        if self.task == "navigate":
            if self.stage != "stationary":
                raise EnvConfigError("stage only applies to the duel task")
        elif self.stage not in _ALLOWED_STAGES:
            raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")


def _random_action(rng: np.random.Generator) -> np.ndarray:
    return np.asarray(
        [int(rng.integers(0, int(n))) for n in ACTION_NVEC], dtype=np.int64
    )


def run_smoke(
    config: SmokeConfig,
    *,
    env: Any | None = None,
    env_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute at most ``config.steps`` diagnostic steps and write ``smoke.json``."""

    config.validate()
    run_dir = prepare_run_dir(config.run_dir, markers=SMOKE_RUN_MARKERS)
    created_at = iso_now()
    started = time.monotonic()
    config_doc = {
        "schema": "mc-rl-smoke-config-v1",
        "kind": "diagnostic",
        "createdAt": created_at,
        "baseUrl": config.base_url,
        "runDir": str(run_dir),
        "policy": config.policy,
        "steps": config.steps,
        "seed": int(config.seed),
        "task": config.task,
        "stage": config.stage,
        "duelStyle": config.duel_style,
        "training": False,
        "protocolVersion": PROTOCOL_VERSION,
    }
    atomic_write_json(run_dir / "config.json", config_doc)

    health: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    error: BaseException | None = None
    error_tb = None
    env_obj = env
    executed = 0
    episodes = 0
    event_path = run_dir / "smoke_episodes.jsonl"

    try:
        if env_obj is None:
            env_obj = (
                env_factory
                or (
                    lambda: MinecraftEnv(
                        config.base_url,
                        token=config.token,
                        token_file=config.token_file,
                        timeout=config.timeout,
                        seed=config.seed,
                        stage=config.stage,
                        task=config.task,
                    )
                )
            )()
        health = env_obj.check_health(strict_features=(config.policy == "scripted"))
        atomic_write_json(
            run_dir / "health.json",
            dict(health, capturedAt=iso_now(), endpoint=config.base_url),
        )

        while executed < config.steps:
            episode_seed = int(config.seed) + episodes
            episodes += 1
            episode_index = episodes - 1
            rng = np.random.default_rng(episode_seed)
            reset_options: dict[str, Any] = {"task": config.task}
            if config.task == "duel":
                reset_options["stage"] = config.stage
            observation, info = env_obj.reset(seed=episode_seed, options=reset_options)
            info = dict(info or {})
            episode_id = info.get("episodeId") or getattr(env_obj, "episode_id", None)
            steps = 0
            total_reward = 0.0
            damage_dealt = 0.0
            damage_taken = 0.0
            attack_requests = 0
            attack_issued = 0
            control_ticks = 0
            terminated = False
            truncated = False
            final_info: dict[str, Any] = {}
            previous_self_health = float(observation[0]) * 20.0
            previous_target_health = float(observation[1]) * 20.0
            cap_reached = False

            while executed < config.steps:
                if config.policy == "scripted":
                    action = teacher_action(observation, config.task, duel_style=config.duel_style)
                else:
                    action = _random_action(rng)
                observation, reward, terminated, truncated, final_info = env_obj.step(action)
                final_info = dict(final_info or {})
                executed += 1
                steps += 1
                total_reward += float(reward)
                attack_requests += int(action[4] == 1)
                control = final_info.get("controlTicks")
                if isinstance(control, int) and not isinstance(control, bool):
                    control_ticks += control
                issued = final_info.get("attackIssued")
                if isinstance(issued, bool):
                    attack_issued += int(issued)
                elif float(observation[28]) > 0.5:
                    attack_issued += 1
                target_health = float(observation[1]) * 20.0
                self_health = float(observation[0]) * 20.0
                damage_dealt += max(0.0, previous_target_health - target_health)
                damage_taken += max(0.0, previous_self_health - self_health)
                previous_target_health = target_health
                previous_self_health = self_health
                if terminated or truncated:
                    break
            else:
                cap_reached = True
            if executed >= config.steps and not (terminated or truncated):
                cap_reached = True

            classification = classify_episode(
                bool(terminated), bool(truncated), final_info
            )
            if cap_reached and not (terminated or truncated):
                classification["reason"] = "local-step-limit"
                classification["outcome"] = "incompleteOther"
                classification["complete"] = False
            row = {
                "episodeIndex": episode_index,
                "seed": episode_seed,
                "episodeId": final_info.get("episodeId") or episode_id,
                "stage": config.stage,
                "task": config.task,
                "steps": steps,
                "controlTicks": control_ticks,
                "totalReward": round(total_reward, 6),
                "damageDealt": round(damage_dealt, 6),
                "damageTaken": round(damage_taken, 6),
                "attackRequests": attack_requests,
                "attackIssued": attack_issued,
                **classification,
                "localStepLimitReached": bool(cap_reached and not (terminated or truncated)),
            }
            rows.append(row)
            append_jsonl(
                event_path,
                {
                    "event": "smoke_episode",
                    "time": iso_now(),
                    "policy": config.policy,
                    **row,
                },
            )
    except BaseException as exc:  # noqa: BLE001
        error = exc
        error_tb = exc.__traceback__
    finally:
        if env_obj is not None:
            try:
                env_obj.close()
            except BaseException:
                pass

    outcomes = {
        "kill": 0,
        "success": 0,
        "fall": 0,
        "outOfCourse": 0,
        "death": 0,
        "outOfArena": 0,
        "unconfirmed": 0,
        "timeout": 0,
        "incompleteOther": 0,
        "error": 0,
    }
    for row in rows:
        if row["outcome"] in outcomes:
            outcomes[row["outcome"]] += 1
    status = "failed" if error is not None else "completed"
    complete = error is None and executed == config.steps

    doc: dict[str, Any] = {
        "schema": "mc-rl-smoke-v1",
        "kind": "diagnostic",
        "status": status,
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "walltimeSeconds": round(time.monotonic() - started, 6),
        "baseUrl": config.base_url,
        "protocolVersion": PROTOCOL_VERSION,
        "policy": config.policy,
        "training": False,
        "learning": False,
        "claimsLearning": False,
        "scoreEligible": False,
        "killsAreModelScore": False,
        "modelScore": None,
        "task": config.task,
        "stage": config.stage,
        "seedBase": int(config.seed),
        "stepTarget": config.steps,
        "stepsExecuted": executed,
        "stepsComplete": bool(complete),
        "episodes": episodes,
        "episodeRows": rows,
        "outcomes": outcomes,
        "killsObserved": outcomes["kill"],
        "successesObserved": outcomes["success"],
        "totalReward": round(sum(float(row["totalReward"]) for row in rows), 6),
        "damageDealtTotal": round(sum(float(row["damageDealt"]) for row in rows), 6),
        "damageTakenTotal": round(sum(float(row["damageTaken"]) for row in rows), 6),
        "attackRequests": sum(int(row["attackRequests"]) for row in rows),
        "attackIssued": sum(int(row["attackIssued"]) for row in rows),
        "health": (
            {
                "captured": health is not None,
                "protocolVersion": health.get("protocolVersion") if health else None,
                "ready": health.get("ready") if health else None,
                "ownerActive": health.get("ownerActive") if health else None,
                "observationSize": health.get("observationSize") if health else None,
                "actionNvec": health.get("actionNvec") if health else None,
                "actionTicks": health.get("actionTicks") if health else None,
                "isolated": health.get("isolated") if health else None,
            }
            if health is not None
            else {"captured": False}
        ),
        "error": (
            {"type": type(error).__name__, "message": str(error)[:700]} if error is not None else None
        ),
        "note": (
            "diagnostics only: this run performs no learning and is not a model/KPI result. "
            "Scripted kills are teacher diagnostics and must not be reported as model scores."
        ),
    }
    atomic_write_json(run_dir / "smoke.json", doc)
    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return doc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.smoke",
        description="Diagnostics-only scripted/random RL smoke run",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--run-dir", default="rl/runs/smoke")
    parser.add_argument("--policy", choices=_ALLOWED_POLICIES, default="scripted")
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--duel-style", choices=DUEL_STYLES, default="basic")
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="stationary")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = SmokeConfig(
        base_url=args.base_url,
        run_dir=Path(args.run_dir),
        policy=args.policy,
        steps=args.steps,
        seed=args.seed,
        task=args.task,
        duel_style=args.duel_style,
        stage=args.stage,
        token_file=args.token_file,
        timeout=args.timeout,
    )
    try:
        doc = run_smoke(config)
    except KeyboardInterrupt:
        print("smoke interrupted; partial smoke artifacts were written if the run started")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"smoke failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        "smoke policy={policy} status={status} steps={steps}/{target} episodes={episodes} "
        "outcomes={outcomes} training=false run_dir={run_dir}".format(
            policy=doc["policy"],
            status=doc["status"],
            steps=doc["stepsExecuted"],
            target=doc["stepTarget"],
            episodes=doc["episodes"],
            outcomes=doc["outcomes"],
            run_dir=config.run_dir,
        )
    )
    return 0 if doc["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
