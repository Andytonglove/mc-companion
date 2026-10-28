"""Scripted teacher demonstration collection and offline behaviour cloning.

Two subcommands:

``collect``
    Drive the live (exclusive-owner) ``mc-rl-v2`` bridge with the diagnostic
    teacher from spec 11.4, store only successful transitions, and write
    ``demonstrations.npz`` with ``source="scripted-expert-live-demonstrations"``
    and ``training=false``.  Incomplete runs are marked and never claim kills.

``train``
    Offline BC on the exact SB3 PPO policy container (random init).  The
    ``OfflineEnv`` only declares spaces: ``reset``/``step`` raise and count
    calls.  There is no rollout and no call to ``learn``.  Six heads use
    cross-entropy with an equal-weight mean; the split is episode-level with a
    ceil(20%) holdout; the checkpoint is selected by lowest holdout CE.

BC updates the actor only; the critic is not trained with returns.  A saved
``bc_policy.zip`` is a PPO-shaped container, not evidence of reinforcement
learning.  ``training_updated`` is therefore false while ``imitation_updated``
is true.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from .artifacts import (
    BC_RUN_MARKERS,
    DEMO_RUN_MARKERS,
    append_jsonl,
    atomic_write_json,
    atomic_write_npz,
    iso_now,
    prepare_run_dir,
    read_npz,
    save_model_atomic,
    sha256_file,
)
from .env import (
    ACTION_HEADS,
    ACTION_NVEC,
    ACTION_NVEC_COMBAT,
    COMBAT_FEATURE_NAMES,
    COMBAT_OBSERVATION_SIZE,
    COMBAT_OPPONENTS,
    DEFAULT_TASK,
    TASKS,
    FEATURE_NAMES,
    OBSERVATION_SIZE,
    PROTOCOL_VERSION,
    EnvConfigError,
    MinecraftEnv,
    validate_base_url,
)

__all__ = [
    "BCConfig",
    "CollectConfig",
    "OfflineEnv",
    "TeacherRuleError",
    "collect_demonstrations",
    "load_dataset",
    "run_bc",
    "split_episodes",
    "teacher_action",
    "train_bc",
    "main",
]

DEMONSTRATION_SOURCE = "scripted-expert-live-demonstrations"
TEACHER_VERSION = "scripted-diagnostic-v1"
HEAD_NAMES = tuple(ACTION_HEADS)
FEATURE_INDEX = {name: index for index, name in enumerate(FEATURE_NAMES)}
COMBAT_FEATURE_INDEX = {name: index for index, name in enumerate(COMBAT_FEATURE_NAMES)}
DUEL_STYLES = ("basic", "kite")
_ALLOWED_STAGES = ("stationary", "pursuit")
_MAX_SEED = (1 << 53) - 1


class TeacherRuleError(RuntimeError):
    """The scripted teacher received an observation it cannot act on."""


class DatasetError(RuntimeError):
    """The demonstration dataset violates the NPZ contract or provenance."""


# ---------------------------------------------------------------------------
# Teacher rule (spec 11.4, exactly)
# ---------------------------------------------------------------------------
def teacher_action(
    observation: Any,
    task: str = DEFAULT_TASK,
    *,
    duel_style: str = "basic",
    opponent: str = "zombie",
) -> np.ndarray:
    """Diagnostic scripted teacher.

    ``duel_style="basic"`` is the original rule (approach + attack, no shield).
    ``duel_style="kite"`` keeps a 2.2..3.2 block attack distance, shields and
    backs off while the attack cooldown recovers, and only attacks from range.
    """

    obs = np.asarray(observation, dtype=np.float32)
    expected = COMBAT_OBSERVATION_SIZE if task == "combat" else OBSERVATION_SIZE
    if obs.shape != (expected,):
        raise TeacherRuleError(f"teacher expects a ({expected},) observation, got {obs.shape}")
    if not np.all(np.isfinite(obs)):
        raise TeacherRuleError("teacher observation contains non-finite values")

    if task == "navigate":
        return _navigate_teacher_action(obs)
    if task == "combat":
        if opponent not in COMBAT_OPPONENTS:
            raise TeacherRuleError(f"opponent must be one of {COMBAT_OPPONENTS}")
        return _combat_teacher_action(obs, opponent)
    if duel_style not in DUEL_STYLES:
        raise TeacherRuleError(f"duel_style must be one of {DUEL_STYLES}, got {duel_style!r}")
    if duel_style == "kite":
        return _duel_kite_teacher_action(obs)
    return _duel_basic_teacher_action(obs)


def _duel_basic_teacher_action(obs: np.ndarray) -> np.ndarray:
    """Original duel teacher (approach and attack, no shield)."""

    action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
    distance = float(obs[2]) * 12.0
    yaw = float(obs[3])
    pitch = float(obs[4])

    if abs(yaw) > 0.015:
        if yaw > 0:
            action[2] = 4 if abs(yaw) > 0.06 else 3
        else:
            action[2] = 1 if abs(yaw) > 0.06 else 2

    if abs(pitch) > 0.035:
        action[3] = 2 if pitch > 0 else 1

    if distance > 2.4:
        action[0] = 1
    elif distance < 1.7:
        action[0] = 2

    if (
        obs[7] > 0.95
        and obs[8] > 0
        and abs(yaw) < 0.08
        and abs(pitch) < 0.15
        and distance < 3.2
    ):
        action[4] = 1

    # strafe (head 1) and shield (head 5) stay 0; no scripted jump.
    if np.any(action < 0) or np.any(action >= np.asarray(ACTION_NVEC, dtype=np.int64)):
        raise TeacherRuleError("teacher produced an out-of-range action")
    return action


def _navigate_teacher_action(obs: np.ndarray) -> np.ndarray:
    """Hand-coded navigation teacher (diagnostic baseline / BC warm start).

    Uses the goal yaw error (``goalSinYawError``/``goalCosYawError``), the
    terrain probes (``gapAhead``/``headBlocked``/``wallAhead``) and
    ``jumpReady``.  It never attacks and never strafes.
    """

    action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
    sin_error = float(obs[FEATURE_INDEX["goalSinYawError"]])
    cos_error = float(obs[FEATURE_INDEX["goalCosYawError"]])
    goal_distance = float(obs[FEATURE_INDEX["goalDistance"]]) * 24.0
    yaw_error = math.atan2(sin_error, cos_error)
    if abs(yaw_error) > 0.03:
        if yaw_error > 0:
            action[2] = 4 if abs(yaw_error) > 0.35 else 3
        else:
            action[2] = 1 if abs(yaw_error) > 0.35 else 2
    if abs(yaw_error) < 0.6 and goal_distance > 0.6:
        action[0] = 1
    blocked = (
        float(obs[23]) > 0.5  # frontBlocked: the near probe catches 1-wide steps
        or float(obs[FEATURE_INDEX["gapAhead"]]) > 0.5
        or float(obs[FEATURE_INDEX["headBlocked"]]) > 0.5
        or float(obs[FEATURE_INDEX["wallAhead"]]) > 0.5
    )
    if blocked and float(obs[FEATURE_INDEX["jumpReady"]]) > 0.5:
        action[6] = 1
    if abs(yaw_error) < 0.12 and goal_distance > 3.0:
        action[7] = 1
    if np.any(action < 0) or np.any(action >= np.asarray(ACTION_NVEC, dtype=np.int64)):
        raise TeacherRuleError("navigation teacher produced an out-of-range action")
    return action


def _duel_kite_teacher_action(obs: np.ndarray) -> np.ndarray:
    """Shield-first duel teacher (2026-10-26, 30/30 vs pursuit zombie).

    * attack only when the cooldown is ready, the target is in range and aimed;
    * otherwise keep the shield up (persisted between steps by the controller)
      and hold position, only walking forward when the target is far away;
    * after taking a hit, immediately shield and step back once to break the
      zombie's combo (``lastSelfDamage`` marks that step).
    """

    action = np.zeros(len(ACTION_NVEC), dtype=np.int64)
    distance = float(obs[FEATURE_INDEX["distance"]]) * 12.0
    yaw = float(obs[FEATURE_INDEX["yawError"]])
    pitch = float(obs[FEATURE_INDEX["pitchError"]])
    cooldown = float(obs[FEATURE_INDEX["attackCooldown"]])
    visible = float(obs[FEATURE_INDEX["visible"]]) > 0.5
    in_range = float(obs[FEATURE_INDEX["inAttackRange"]]) > 0.5
    hurt = float(obs[FEATURE_INDEX["lastSelfDamage"]]) > 0.005

    if abs(yaw) > 0.015:
        if yaw > 0:
            action[2] = 4 if abs(yaw) > 0.06 else 3
        else:
            action[2] = 1 if abs(yaw) > 0.06 else 2
    if abs(pitch) > 0.035:
        action[3] = 2 if pitch > 0 else 1

    aligned = abs(yaw) < 0.16 and abs(pitch) < 0.25
    ready = cooldown > 0.95
    if hurt:
        action[5] = 1
        action[0] = 2
    elif ready and in_range and aligned and visible:
        action[4] = 1
    else:
        action[5] = 1
        if distance > 3.4:
            action[0] = 1
        elif distance < 1.4:
            action[0] = 2

    if np.any(action < 0) or np.any(action >= np.asarray(ACTION_NVEC, dtype=np.int64)):
        raise TeacherRuleError("kite teacher produced an out-of-range action")
    return action


def _combat_teacher_action(obs: np.ndarray, opponent: str) -> np.ndarray:
    """Fair-info combat teacher for the 80-dim observation.

    Zombie: shield-first kite rule.  Skeleton: sprint-chase with the shield up.
    Creeper: hit, back off, repeat.  Near the arena boundary the teacher keeps
    facing the opponent but backpedals toward the centre instead of chasing out.
    """

    action = np.zeros(9, dtype=np.int64)
    self_x = float(obs[COMBAT_FEATURE_INDEX["selfX"]]) * 12.0
    self_z = float(obs[COMBAT_FEATURE_INDEX["selfZ"]]) * 12.0
    boundary = float(obs[COMBAT_FEATURE_INDEX["boundaryDistance"]]) * 12.0
    absolute_yaw = float(obs[COMBAT_FEATURE_INDEX["selfYaw"]]) * math.pi
    distance = float(obs[COMBAT_FEATURE_INDEX["distance"]]) * 16.0
    yaw = float(obs[COMBAT_FEATURE_INDEX["yawError"]]) * math.pi
    pitch = float(obs[COMBAT_FEATURE_INDEX["pitchError"]]) * (math.pi / 2)
    cooldown = float(obs[COMBAT_FEATURE_INDEX["attackCooldown"]])
    visible = float(obs[COMBAT_FEATURE_INDEX["visible"]]) > 0.5
    in_range = float(obs[COMBAT_FEATURE_INDEX["inAttackRange"]]) > 0.5
    hurt = float(obs[COMBAT_FEATURE_INDEX["recentSelfDamage"]]) > 0.005
    has_shield = float(obs[COMBAT_FEATURE_INDEX["offhandShield"]]) > 0.5

    if abs(yaw) > 0.015:
        if yaw > 0:
            action[2] = 6 if abs(yaw) > 0.12 else (5 if abs(yaw) > 0.04 else 4)
        else:
            action[2] = 1 if abs(yaw) > 0.12 else (2 if abs(yaw) > 0.04 else 3)
    if abs(pitch) > 0.035:
        action[3] = 2 if pitch > 0 else 1

    if boundary < 1.0:
        # Keep facing the opponent (shield coverage) but move toward the centre.
        forward_x = -math.sin(absolute_yaw)
        forward_z = -math.cos(absolute_yaw)
        center_dot = forward_x * (-self_x) + forward_z * (-self_z)
        action[0] = 1 if center_dot >= 0 else 2
        if has_shield:
            action[5] = 1
        action[7] = 1
        return action

    aligned = abs(yaw) < 0.16 and abs(pitch) < 0.25
    ready = cooldown > 0.95
    if hurt:
        if has_shield:
            action[5] = 1
        action[0] = 2
    elif ready and in_range and aligned and visible:
        action[4] = 1
    else:
        if has_shield:
            action[5] = 1
        if opponent in ("skeleton", "spider"):
            if distance > 3.4:
                action[0] = 1
                if opponent == "skeleton":
                    projectile_age = float(obs[COMBAT_FEATURE_INDEX["lastProjectileAge"]])
                    # No shield: keep sprinting in, but strafe/jump when an arrow
                    # is in flight instead of trying to block it.
                    if not has_shield:
                        action[7] = 1
                        if projectile_age < 0.5:
                            action[1] = 1
                            action[6] = 1
                    elif projectile_age < 0.5:
                        action[5] = 0
                        action[7] = 1
        elif opponent == "creeper":
            # Hit-and-run: after every attack the cooldown is not ready, so
            # retreat regardless of distance to reset the fuse; only re-approach
            # when the sword is ready again.
            if not ready:
                action[0] = 2
            elif distance > 3.8:
                action[0] = 1
        else:
            if distance > 3.4:
                action[0] = 1
            elif distance < 1.4:
                action[0] = 2

    if np.any(action < 0) or np.any(action >= np.asarray(ACTION_NVEC_COMBAT, dtype=np.int64)):
        raise TeacherRuleError("combat teacher produced an out-of-range action")
    return action


class EmptyHandFSM:
    """Stateful bare-hand teacher: approach, strike, charge through, turn back."""

    def __init__(self) -> None:
        self.phase = "approach"
        self.ticks = 0

    def act(self, obs: np.ndarray, opponent: str) -> np.ndarray:
        action = np.zeros(9, dtype=np.int64)
        self_x = float(obs[COMBAT_FEATURE_INDEX["selfX"]]) * 12.0
        self_z = float(obs[COMBAT_FEATURE_INDEX["selfZ"]]) * 12.0
        boundary = float(obs[COMBAT_FEATURE_INDEX["boundaryDistance"]]) * 12.0
        absolute_yaw = float(obs[COMBAT_FEATURE_INDEX["selfYaw"]]) * math.pi
        distance = float(obs[COMBAT_FEATURE_INDEX["distance"]]) * 16.0
        yaw = float(obs[COMBAT_FEATURE_INDEX["yawError"]]) * math.pi
        pitch = float(obs[COMBAT_FEATURE_INDEX["pitchError"]]) * (math.pi / 2)
        cooldown = float(obs[COMBAT_FEATURE_INDEX["attackCooldown"]])
        visible = float(obs[COMBAT_FEATURE_INDEX["visible"]]) > 0.5
        in_range = float(obs[COMBAT_FEATURE_INDEX["inAttackRange"]]) > 0.5
        projectile_age = float(obs[COMBAT_FEATURE_INDEX["lastProjectileAge"]])
        projectile_right = float(obs[COMBAT_FEATURE_INDEX["projectileRelativeRight"]])
        aligned = abs(yaw) < 0.18 and abs(pitch) < 0.25

        if abs(yaw) > 0.015:
            if yaw > 0:
                action[2] = 6 if abs(yaw) > 0.12 else (5 if abs(yaw) > 0.04 else 4)
            else:
                action[2] = 1 if abs(yaw) > 0.12 else (2 if abs(yaw) > 0.04 else 3)
        if abs(pitch) > 0.035:
            action[3] = 2 if pitch > 0 else 1

        if boundary < 1.0:
            forward_x = -math.sin(absolute_yaw)
            forward_z = -math.cos(absolute_yaw)
            center_dot = forward_x * (-self_x) + forward_z * (-self_z)
            action[0] = 1 if center_dot >= 0 else 2
            action[7] = 1
            return action

        if opponent == "skeleton" and projectile_age < 0.65:
            action[1] = 1 if projectile_right >= 0 else 2
            action[6] = 1
            action[7] = 1
            return action

        self.ticks += 1
        if self.phase == "pass":
            action[0] = 1
            action[7] = 1
            if self.ticks >= 5:
                self.phase = "turn"
                self.ticks = 0
            return action

        if self.phase == "turn":
            if abs(yaw) < 0.25:
                self.phase = "approach"
                self.ticks = 0
            return action

        ready = cooldown > 0.95
        if in_range and ready and aligned and visible:
            action[4] = 1
            self.phase = "pass"
            self.ticks = 0
        elif distance > 3.0:
            action[0] = 1
            action[7] = 1
        else:
            action[1] = 1 if self.ticks % 20 < 10 else 2
            action[7] = 1
        return action


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------
@dataclass
class CollectConfig:
    base_url: str = "http://127.0.0.1:8890"
    run_dir: Path = Path("rl/runs/demos")
    episodes: int = 48
    max_steps: int = 80
    seed: int = 2000
    stage: str = "stationary"
    task: str = DEFAULT_TASK
    opponent: str = "zombie"
    loadout: dict[str, Any] | None = None
    duel_style: str = "basic"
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
        if not 0 <= int(self.seed) <= _MAX_SEED:
            raise EnvConfigError("seed must be a JS-safe non-negative integer")
        if int(self.seed) + self.episodes - 1 > _MAX_SEED:
            raise EnvConfigError("seed + episodes - 1 must stay a JS-safe integer")
        if self.task not in TASKS:
            raise EnvConfigError(f"task must be one of {TASKS}")
        if self.duel_style not in DUEL_STYLES:
            raise EnvConfigError(f"duel_style must be one of {DUEL_STYLES}")
        if self.task == "combat" and self.opponent not in COMBAT_OPPONENTS:
            raise EnvConfigError(f"opponent must be one of {COMBAT_OPPONENTS}")
        if self.loadout is not None:
            if self.task != "combat":
                raise EnvConfigError("loadout is only valid for the combat task")
            if not isinstance(self.loadout, dict):
                raise EnvConfigError("loadout must be an object")
            unknown = set(self.loadout) - {"weapon", "shield", "armor"}
            if unknown:
                raise EnvConfigError(f"unsupported loadout keys: {', '.join(sorted(unknown))}")
        if self.task == "navigate":
            if self.stage != "stationary":
                raise EnvConfigError("stage only applies to the duel task")
        elif self.task == "duel" and self.stage not in _ALLOWED_STAGES:
            raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")


def _empty_transition_arrays() -> dict[str, list[Any]]:
    return {
        "observations": [],
        "actions": [],
        "episodeIds": [],
        "rewards": [],
        "terminated": [],
        "truncated": [],
    }


def _stack_transitions(
    bucket: Mapping[str, list[Any]],
    observation_size: int = OBSERVATION_SIZE,
    action_nvec: tuple[int, ...] = ACTION_NVEC,
) -> dict[str, np.ndarray]:
    observations = bucket["observations"]
    actions = bucket["actions"]
    episode_ids = bucket["episodeIds"]
    rewards = bucket["rewards"]
    terminated = bucket["terminated"]
    truncated = bucket["truncated"]
    count = len(observations)
    if count:
        obs_array = np.stack(observations).astype(np.float32, copy=False)
        action_array = np.stack(actions).astype(np.int64, copy=False)
    else:
        obs_array = np.zeros((0, observation_size), dtype=np.float32)
        action_array = np.zeros((0, len(action_nvec)), dtype=np.int64)
    return {
        "observations": obs_array,
        "actions": action_array,
        "episodeIds": np.asarray(episode_ids, dtype=str),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "terminated": np.asarray(terminated, dtype=bool),
        "truncated": np.asarray(truncated, dtype=bool),
    }


def _validate_transition_arrays(arrays: Mapping[str, np.ndarray], *, require_source: bool = True) -> None:
    required = ("observations", "actions", "episodeIds", "rewards", "terminated", "truncated")
    for key in required:
        if key not in arrays:
            raise DatasetError(f"dataset is missing array {key!r}")
    obs = arrays["observations"]
    actions = arrays["actions"]
    ids = arrays["episodeIds"]
    rewards = arrays["rewards"]
    terminated = arrays["terminated"]
    truncated = arrays["truncated"]

    if obs.ndim != 2 or obs.shape[1] not in (OBSERVATION_SIZE, COMBAT_OBSERVATION_SIZE):
        raise DatasetError(
            f"observations must be (N,{OBSERVATION_SIZE}) or (N,{COMBAT_OBSERVATION_SIZE}), got {obs.shape}"
        )
    count = obs.shape[0]
    nvec = ACTION_NVEC_COMBAT if obs.shape[1] == COMBAT_OBSERVATION_SIZE else ACTION_NVEC
    if actions.shape != (count, len(nvec)):
        raise DatasetError(
            f"actions must be ({count},{len(nvec)}), got {actions.shape}"
        )
    if ids.shape != (count,):
        raise DatasetError(f"episodeIds must be ({count},), got {ids.shape}")
    if rewards.shape != (count,):
        raise DatasetError(f"rewards must be ({count},), got {rewards.shape}")
    if terminated.shape != (count,) or truncated.shape != (count,):
        raise DatasetError("terminated/truncated must be 1-D arrays matching observations")
    if count and not np.all(np.isfinite(obs.astype(np.float64))):
        raise DatasetError("observations contain non-finite values")
    if count and (np.any(obs < -1.0 - 1e-6) or np.any(obs > 1.0 + 1e-6)):
        raise DatasetError("observations contain values outside [-1, 1]")
    if not np.issubdtype(actions.dtype, np.integer) or actions.dtype == np.bool_:
        raise DatasetError(f"actions must be integer, got {actions.dtype}")
    if count and (
        np.any(actions < 0) or np.any(actions >= np.asarray(nvec, dtype=actions.dtype))
    ):
        raise DatasetError("actions are outside the mc-rl-v2 MultiDiscrete space")
    if not np.all(np.isfinite(rewards.astype(np.float64))):
        raise DatasetError("rewards contain non-finite values")
    if terminated.dtype != np.bool_ or truncated.dtype != np.bool_:
        raise DatasetError("terminated/truncated must have boolean dtype")
    for episode_id in ids:
        if not str(episode_id):
            raise DatasetError("episodeIds must be non-empty strings")


def _meta_from_payload(meta: Any) -> dict[str, Any]:
    if isinstance(meta, np.ndarray):
        if meta.shape != ():
            raise DatasetError("meta must be a scalar JSON string")
        meta = meta.item()
    if isinstance(meta, bytes):
        meta = meta.decode("utf-8")
    if not isinstance(meta, str):
        raise DatasetError("meta must be a JSON string")
    try:
        parsed = json.loads(meta)
    except ValueError as exc:
        raise DatasetError(f"meta is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise DatasetError("meta JSON must be an object")
    return parsed


def _partial_episode_path(run_dir: Path, index: int) -> Path:
    return run_dir / "partial" / f"episode_{index:04d}.npz"


def _collect_episode(
    env: Any,
    *,
    seed: int,
    stage: str,
    max_steps: int,
    task: str = DEFAULT_TASK,
    opponent: str = "zombie",
    loadout: dict[str, Any] | None = None,
    duel_style: str = "basic",
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Run one scripted episode.

    Only transitions whose ``env.step`` returned successfully are appended.
    If the step raises (unknown bridge effect), the attempted transition is not
    stored, the env is left faulted, and the episode is marked with the error.
    """

    bucket = _empty_transition_arrays()
    reset_options: dict[str, Any] = {"task": task}
    if task == "duel":
        reset_options["stage"] = stage
    if task == "combat" and loadout is not None:
        reset_options["loadout"] = loadout
    obs, info = env.reset(seed=seed, options=reset_options)
    info = dict(info or {})
    episode_id = info.get("episodeId") or getattr(env, "episode_id", None)
    if not episode_id:
        raise DatasetError("reset info did not provide an episodeId")
    total_reward = 0.0
    steps = 0
    terminated = False
    truncated = False
    reason: str | None = None
    kill_confirmed = False
    success = False
    error: dict[str, str] | None = None

    empty_hand_fsm = (
        EmptyHandFSM()
        if task == "combat" and isinstance(loadout, dict) and loadout.get("weapon") == "fist"
        else None
    )
    for _ in range(max_steps):
        action = (
            empty_hand_fsm.act(obs, opponent)
            if empty_hand_fsm is not None
            else teacher_action(obs, task, duel_style=duel_style, opponent=opponent)
        )
        pre_observation = np.asarray(obs, dtype=np.float32).copy()
        try:
            next_obs, reward, terminated, truncated, step_info = env.step(action)
        except Exception as exc:  # noqa: BLE001 - record, never blind-retry
            error = {"type": type(exc).__name__, "message": str(exc)[:500]}
            terminated = False
            truncated = False
            break
        step_info = dict(step_info or {})
        bucket["observations"].append(pre_observation)
        bucket["actions"].append(action.copy())
        bucket["episodeIds"].append(episode_id)
        bucket["rewards"].append(float(reward))
        bucket["terminated"].append(bool(terminated))
        bucket["truncated"].append(bool(truncated))
        total_reward += float(reward)
        steps += 1
        obs = next_obs
        reason = step_info.get("reason")
        kill_confirmed = (
            step_info.get("killConfirmed") is True or reason == "kill"
        ) and bool(terminated)
        success = (step_info.get("success") is True or reason == "success") and bool(terminated)
        if terminated or truncated:
            break

    complete = bool(terminated or truncated)
    if not complete:
        if error is None:
            reason = "local-step-limit"
        kill_confirmed = False
        success = False

    meta = {
        "index": None,  # filled by the caller
        "seed": seed,
        "episodeId": episode_id,
        "stage": stage,
        "task": task,
        "opponent": opponent,
        "steps": steps,
        "totalReward": round(total_reward, 6),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "complete": complete,
        "reason": reason,
        "killConfirmed": bool(kill_confirmed),
        "success": bool(success),
        "error": error,
    }
    return bucket, meta


def collect_demonstrations(
    config: CollectConfig,
    *,
    env: Any | None = None,
    env_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Collect scripted teacher demonstrations from the live bridge."""

    config.validate()
    run_dir = prepare_run_dir(config.run_dir, markers=DEMO_RUN_MARKERS)
    (run_dir / "partial").mkdir(parents=True, exist_ok=True)
    created_at = iso_now()
    started = time.monotonic()
    config_doc = {
        "schema": "mc-rl-demo-collect-config-v1",
        "kind": "demonstration-collection",
        "createdAt": created_at,
        "baseUrl": config.base_url,
        "runDir": str(run_dir),
        "episodes": config.episodes,
        "maxSteps": config.max_steps,
        "seedBase": config.seed,
        "task": config.task,
        "stage": config.stage,
        "duelStyle": config.duel_style,
        "opponent": config.opponent,
        "observationSize": COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE,
        "opponent": config.opponent,
        "observationSize": COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE,
        "teacher": TEACHER_VERSION,
        "source": DEMONSTRATION_SOURCE,
        "training": False,
        "protocolVersion": PROTOCOL_VERSION,
    }
    atomic_write_json(run_dir / "config.json", config_doc)

    collected = _empty_transition_arrays()
    episodes_meta: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    health: dict[str, Any] | None = None
    error: BaseException | None = None
    error_tb = None
    env_obj = env
    fatal = False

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
        health = env_obj.check_health(strict_features=True)
        atomic_write_json(
            run_dir / "health.json",
            dict(health, capturedAt=iso_now(), endpoint=config.base_url),
        )

        for index in range(config.episodes):
            episode_seed = int(config.seed) + index
            bucket, meta = _collect_episode(
                env_obj,
                seed=episode_seed,
                stage=config.stage,
                max_steps=config.max_steps,
                task=config.task,
                opponent=config.opponent,
                loadout=config.loadout,
                duel_style=config.duel_style,
            )
            meta["index"] = index
            for key in collected:
                collected[key].extend(bucket[key])
            episodes_meta.append(meta)
            arrays = _stack_transitions(
                bucket,
                COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE,
                ACTION_NVEC_COMBAT if config.task == "combat" else ACTION_NVEC,
            )
            if arrays["observations"].shape[0] > 0:
                partial_meta = {
                    "schema": "mc-rl-demo-partial-v1",
                    "source": DEMONSTRATION_SOURCE,
                    "training": False,
                    "teacher": TEACHER_VERSION,
                    "episode": meta,
                    "task": config.task,
                    "duelStyle": config.duel_style,
                    "opponent": config.opponent,
                    "observationSize": COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE,
                    "featureNames": list(COMBAT_FEATURE_NAMES if config.task == "combat" else FEATURE_NAMES),
                    "actionNvec": list(ACTION_NVEC_COMBAT if config.task == "combat" else ACTION_NVEC),
                }
                atomic_write_npz(
                    _partial_episode_path(run_dir, index),
                    dict(arrays, meta=np.asarray(json.dumps(partial_meta))),
                )
            append_jsonl(
                run_dir / "collection.jsonl",
                {
                    "event": "episode",
                    "time": iso_now(),
                    "index": index,
                    "task": config.task,
                    "seed": episode_seed,
                    "episodeId": meta["episodeId"],
                    "steps": meta["steps"],
                    "complete": meta["complete"],
                    "reason": meta["reason"],
                    "killConfirmed": meta["killConfirmed"],
                    "success": meta["success"],
                    "attemptedFrom": index,
                    "error": meta["error"],
                },
            )
            if meta["error"] is not None:
                errors.append({"episodeIndex": index, **meta["error"]})
                # A bridge fault means this Env is permanently unusable; do not
                # retry, reset, or keep collecting with it.
                fatal = True
                break
            if not meta["complete"]:
                errors.append(
                    {
                        "episodeIndex": index,
                        "type": "IncompleteEpisode",
                        "message": meta["reason"] or "episode did not finish",
                    }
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

    observation_size = COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE
    arrays = _stack_transitions(
        collected,
        observation_size,
        ACTION_NVEC_COMBAT if config.task == "combat" else ACTION_NVEC,
    )
    total_steps = int(arrays["observations"].shape[0])
    completed_episodes = sum(1 for meta in episodes_meta if meta["complete"])
    kills_observed = sum(1 for meta in episodes_meta if meta["killConfirmed"])
    all_complete = (
        error is None
        and not fatal
        and len(episodes_meta) == config.episodes
        and completed_episodes == config.episodes
    )
    if error is not None or fatal:
        status = "failed"
    elif all_complete:
        status = "complete"
    else:
        status = "incomplete"
    complete = status == "complete"

    meta_doc: dict[str, Any] = {
        "schema": "mc-rl-demonstrations-v1",
        "source": DEMONSTRATION_SOURCE,
        "training": False,
        "teacher": TEACHER_VERSION,
        "protocolVersion": PROTOCOL_VERSION,
        "runId": uuid.uuid4().hex,
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "elapsedSeconds": round(time.monotonic() - started, 6),
        "baseUrl": config.base_url,
        "task": config.task,
        "stage": config.stage,
        "duelStyle": config.duel_style,
        "opponent": config.opponent,
        "observationSize": COMBAT_OBSERVATION_SIZE if config.task == "combat" else OBSERVATION_SIZE,
        "seedBase": int(config.seed),
        "episodesRequested": config.episodes,
        "episodesAttempted": len(episodes_meta),
        "episodesCompleted": completed_episodes,
        "episodesWithTransitions": sum(1 for meta in episodes_meta if meta["steps"] > 0),
        "totalSteps": total_steps,
        "maxStepsPerEpisode": config.max_steps,
        "complete": complete,
        "status": status,
        "kills": kills_observed if complete else 0,
        "killsObserved": kills_observed,
        "claimsKills": bool(complete and kills_observed > 0),
        "featureNames": list(COMBAT_FEATURE_NAMES if config.task == "combat" else FEATURE_NAMES),
        "actionNvec": list(ACTION_NVEC_COMBAT if config.task == "combat" else ACTION_NVEC),
        "episodes": episodes_meta,
        "errors": errors,
        "error": ({"type": type(error).__name__, "message": str(error)[:700]} if error else None),
        "note": (
            "scripted teacher demonstrations only; training=false. "
            "Incomplete episodes/runs are marked and never claimed as kills."
        ),
        "health": {
            "protocolVersion": health.get("protocolVersion") if health else None,
            "ready": health.get("ready") if health else None,
            "ownerActive": health.get("ownerActive") if health else None,
            "featureNamesVerified": bool(health is not None),
        },
    }

    # Validate the final arrays before publishing them.
    _validate_transition_arrays(arrays)
    npz_path = run_dir / "demonstrations.npz"
    atomic_write_npz(
        npz_path,
        dict(arrays, meta=np.asarray(json.dumps(meta_doc))),
    )
    atomic_write_json(run_dir / "meta.json", meta_doc)

    result = dict(meta_doc)
    result["npz"] = str(npz_path)
    result["partialDir"] = str(run_dir / "partial")
    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return result


# ---------------------------------------------------------------------------
# Offline BC
# ---------------------------------------------------------------------------
@dataclass
class BCConfig:
    dataset: Path = Path("rl/runs/demos/demonstrations.npz")
    run_dir: Path = Path("rl/runs/bc")
    epochs: int = 250
    batch_size: int = 128
    learning_rate: float = 0.001
    seed: int = 42
    clip_grad: float = 0.5
    device: str = "cpu"

    def validate(self) -> None:
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise EnvConfigError("epochs must be a positive integer")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise EnvConfigError("batch_size must be a positive integer")
        if not isinstance(self.learning_rate, (int, float)) or not np.isfinite(self.learning_rate):
            raise EnvConfigError("learning_rate must be finite")
        if self.learning_rate <= 0:
            raise EnvConfigError("learning_rate must be > 0")
        if not isinstance(self.clip_grad, (int, float)) or not np.isfinite(self.clip_grad):
            raise EnvConfigError("clip_grad must be finite")
        if self.clip_grad <= 0:
            raise EnvConfigError("clip_grad must be > 0")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise EnvConfigError("seed must be an integer")
        if self.device != "cpu":
            raise EnvConfigError("offline BC must run on CPU (device='cpu')")


@dataclass
class LoadedDataset:
    path: Path
    arrays: dict[str, np.ndarray]
    meta: dict[str, Any]


def load_dataset(path: str | Path) -> LoadedDataset:
    """Load and validate a demonstrations NPZ with pickle disabled."""

    dataset_path = Path(path).expanduser()
    if not dataset_path.is_file():
        raise DatasetError(f"dataset not found: {dataset_path}")
    try:
        arrays = read_npz(dataset_path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        raise DatasetError(f"cannot read dataset {dataset_path}: {exc}") from exc
    if "meta" not in arrays:
        raise DatasetError("dataset is missing the scalar meta array")
    meta = _meta_from_payload(arrays.pop("meta"))
    source = meta.get("source")
    if source != DEMONSTRATION_SOURCE:
        raise DatasetError(
            f"dataset source must be {DEMONSTRATION_SOURCE!r}, got {source!r}"
        )
    if meta.get("training") is not False:
        raise DatasetError("dataset meta.training must be false")
    _validate_transition_arrays(arrays)
    observations = arrays["observations"].astype(np.float32, copy=True)
    arrays["observations"] = observations
    if observations.shape[0] == 0:
        raise DatasetError("dataset has no transitions")
    ids = [str(value) for value in arrays["episodeIds"]]
    if len(set(ids)) < 2:
        raise DatasetError("episode-level split requires at least 2 distinct episodes")
    expected_names = (
        list(COMBAT_FEATURE_NAMES)
        if observations.shape[1] == COMBAT_OBSERVATION_SIZE
        else list(FEATURE_NAMES)
    )
    if meta.get("featureNames") is not None and list(meta["featureNames"]) != expected_names:
        raise DatasetError("dataset featureNames do not match the observation size")
    expected_actions = (
        list(ACTION_NVEC_COMBAT)
        if observations.shape[1] == COMBAT_OBSERVATION_SIZE
        else list(ACTION_NVEC)
    )
    if meta.get("actionNvec") is not None and list(meta["actionNvec"]) != expected_actions:
        raise DatasetError("dataset actionNvec does not match the observation task")
    return LoadedDataset(path=dataset_path, arrays=arrays, meta=meta)


def split_episodes(dataset: LoadedDataset, seed: int) -> dict[str, Any]:
    """Episode-level shuffle split with ceil(20%) holdout.

    All transitions of an episode land wholly in train or holdout; the holdout
    has at least one and strictly fewer than all episodes.
    """

    ids = [str(value) for value in dataset.arrays["episodeIds"]]
    episodes = sorted(set(ids))
    if len(episodes) < 2:
        raise DatasetError("episode-level split requires at least 2 episodes")
    rng = np.random.default_rng(int(seed))
    shuffled = list(episodes)
    rng.shuffle(shuffled)
    holdout_count = math.ceil(len(episodes) * 0.2)
    holdout_count = max(1, min(holdout_count, len(episodes) - 1))
    holdout = sorted(shuffled[:holdout_count])
    train = sorted(shuffled[holdout_count:])
    id_array = np.asarray(ids)
    holdout_mask = np.isin(id_array, np.asarray(holdout))
    train_mask = np.isin(id_array, np.asarray(train))
    if np.any(holdout_mask & train_mask) or not np.all(holdout_mask | train_mask):
        raise DatasetError("episode split leaked transitions between train and holdout")
    return {
        "method": "episode-level-shuffle",
        "holdoutFraction": 0.2,
        "episodeCount": len(episodes),
        "trainEpisodes": train,
        "holdoutEpisodes": holdout,
        "trainEpisodeCount": len(train),
        "holdoutEpisodeCount": len(holdout),
        "trainIndices": np.flatnonzero(train_mask),
        "holdoutIndices": np.flatnonzero(holdout_mask),
        "trainTransitions": int(train_mask.sum()),
        "holdoutTransitions": int(holdout_mask.sum()),
    }


class OfflineEnv(gym.Env):
    """Space declaration only.

    ``reset``/``step`` increment a counter and raise: offline BC must never
    rollout.  Tests assert both counters stay 0.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        observation_size: int = OBSERVATION_SIZE,
        action_nvec: tuple[int, ...] = ACTION_NVEC,
    ) -> None:
        super().__init__()
        self.observation_space = spaces.Box(-1.0, 1.0, (observation_size,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(
            np.asarray(action_nvec, dtype=np.int64), dtype=np.int64
        )
        self.reset_calls = 0
        self.step_calls = 0

    def reset(self, *, seed: Any = None, options: Any = None):
        self.reset_calls += 1
        raise AssertionError("OfflineEnv.reset must never be called during offline BC")

    def step(self, action: Any):
        self.step_calls += 1
        raise AssertionError("OfflineEnv.step must never be called during offline BC")

    def close(self) -> None:  # pragma: no cover - never has resources
        pass


def _configure_torch(num_threads: int = 1) -> None:
    th.set_num_threads(int(num_threads))
    try:
        th.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _policy_actor_logits(
    policy: Any,
    observations: th.Tensor,
    action_nvec: tuple[int, ...] = ACTION_NVEC,
) -> list[th.Tensor]:
    features = policy.extract_features(observations, policy.pi_features_extractor)
    latent = policy.mlp_extractor.forward_actor(features)
    logits = policy.action_net(latent)
    return list(th.split(logits, list(action_nvec), dim=1))


def _head_losses(logits: list[th.Tensor], actions: th.Tensor) -> list[th.Tensor]:
    return [
        th.nn.functional.cross_entropy(head_logits, actions[:, index])
        for index, head_logits in enumerate(logits)
    ]


def _actor_parameters(policy: Any) -> list[th.Parameter]:
    params: list[th.Parameter] = []
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            continue
        # The critic/value path is deliberately excluded: BC has no returns.
        if name.startswith("mlp_extractor.value_net") or name.startswith("value_net"):
            continue
        params.append(parameter)
    if not params:
        raise DatasetError("policy exposes no trainable actor parameters")
    return params


def _macro_recall(predictions: np.ndarray, targets: np.ndarray, n_classes: int) -> dict[str, Any]:
    per_class: list[dict[str, Any]] = []
    for klass in range(n_classes):
        support = int(np.sum(targets == klass))
        if support == 0:
            continue
        correct = int(np.sum((predictions == klass) & (targets == klass)))
        per_class.append(
            {
                "class": klass,
                "support": support,
                "recall": correct / support,
            }
        )
    recall = float(np.mean([entry["recall"] for entry in per_class])) if per_class else None
    return {"macroRecall": recall, "classes": per_class}


def _evaluate_policy(
    policy: Any,
    observations: th.Tensor,
    actions: th.Tensor,
    action_nvec: tuple[int, ...] = ACTION_NVEC,
) -> dict[str, Any]:
    policy.set_training_mode(False)
    with th.no_grad():
        logits = _policy_actor_logits(policy, observations, action_nvec)
        losses = _head_losses(logits, actions)
        loss = float(th.stack(losses).mean().item())
        predictions = np.stack(
            [head_logits.argmax(dim=1).cpu().numpy() for head_logits in logits], axis=1
        )
    targets = actions.cpu().numpy()
    per_head: list[dict[str, Any]] = []
    names = list(HEAD_NAMES) + (["use"] if len(action_nvec) > len(HEAD_NAMES) else [])
    for head in range(len(action_nvec)):
        accuracy = float(np.mean(predictions[:, head] == targets[:, head]))
        recall_block = _macro_recall(predictions[:, head], targets[:, head], int(action_nvec[head]))
        per_head.append(
            {
                "head": head,
                "name": names[head],
                "nvec": int(action_nvec[head]),
                "accuracy": accuracy,
                "macroRecall": recall_block["macroRecall"],
                "classRecall": recall_block["classes"],
                "predictedClassCounts": np.bincount(
                    predictions[:, head], minlength=int(action_nvec[head])
                ).tolist(),
                "targetClassCounts": np.bincount(
                    targets[:, head], minlength=int(action_nvec[head])
                ).tolist(),
            }
        )

    attack_predictions = predictions[:, 4]
    attack_targets = targets[:, 4]
    true_positive = int(np.sum((attack_predictions == 1) & (attack_targets == 1)))
    false_positive = int(np.sum((attack_predictions == 1) & (attack_targets == 0)))
    false_negative = int(np.sum((attack_predictions == 0) & (attack_targets == 1)))
    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) else None
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) else None
    joint_accuracy = float(np.mean(np.all(predictions == targets, axis=1)))
    return {
        "loss": loss,
        "perHead": per_head,
        "jointAccuracy": joint_accuracy,
        "attack": {
            "truePositive": true_positive,
            "falsePositive": false_positive,
            "falseNegative": false_negative,
            "precision": precision,
            "recall": recall,
        },
        "samples": int(targets.shape[0]),
        "note": (
            "overall accuracy can look high when strafe/shield are almost always 0; "
            "read the per-head rows and attack precision/recall"
        ),
    }


def _n_updates(model: PPO) -> int:
    value = getattr(model, "_n_updates", None)
    if value is None:  # pragma: no cover - future SB3 compatibility
        value = getattr(model, "n_updates", 0)
    return int(value)


def train_bc(
    config: BCConfig,
    *,
    dataset: LoadedDataset | None = None,
) -> dict[str, Any]:
    """Offline behaviour-cloning training on the PPO policy container."""

    config.validate()
    _configure_torch(1)
    run_dir = prepare_run_dir(config.run_dir, markers=BC_RUN_MARKERS)
    created_at = iso_now()
    started = time.monotonic()
    dataset = dataset or load_dataset(config.dataset)
    split = split_episodes(dataset, config.seed)
    dataset_hash = sha256_file(dataset.path)
    config_doc = {
        "schema": "mc-rl-bc-config-v1",
        "kind": "bc",
        "createdAt": created_at,
        "dataset": str(dataset.path),
        "datasetSha256": dataset_hash,
        "runDir": str(run_dir),
        "epochs": config.epochs,
        "batchSize": config.batch_size,
        "learningRate": config.learning_rate,
        "clipGrad": config.clip_grad,
        "seed": config.seed,
        "device": config.device,
        "source": dataset.meta.get("source"),
        "teacher": dataset.meta.get("teacher"),
        "datasetComplete": dataset.meta.get("complete"),
        "split": {
            "method": split["method"],
            "holdoutFraction": split["holdoutFraction"],
            "trainEpisodes": split["trainEpisodes"],
            "holdoutEpisodes": split["holdoutEpisodes"],
            "trainTransitions": split["trainTransitions"],
            "holdoutTransitions": split["holdoutTransitions"],
        },
        "note": "offline actor-only cross-entropy; PPO critic is not trained with returns",
    }
    atomic_write_json(run_dir / "config.json", config_doc)

    observations = th.as_tensor(dataset.arrays["observations"], dtype=th.float32)
    actions = th.as_tensor(dataset.arrays["actions"], dtype=th.long)
    train_indices = split["trainIndices"]
    holdout_indices = split["holdoutIndices"]
    train_obs = observations[train_indices]
    train_actions = actions[train_indices]
    holdout_obs = observations[holdout_indices]
    holdout_actions = actions[holdout_indices]

    obs_width = int(dataset.arrays["observations"].shape[1])
    action_nvec = ACTION_NVEC_COMBAT if obs_width == COMBAT_OBSERVATION_SIZE else ACTION_NVEC
    offline_env = OfflineEnv(obs_width, action_nvec)
    vec_env = DummyVecEnv([lambda: offline_env])
    evaluation_history: list[dict[str, Any]] = []
    best_state: dict[str, th.Tensor] | None = None
    best_holdout_loss: float | None = None
    best_epoch: int | None = None
    bc_updates = 0
    train_losses: list[float] = []
    status = "failed"
    error: BaseException | None = None
    error_tb = None
    model: PPO | None = None
    final_holdout: dict[str, Any] | None = None

    try:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=float(config.learning_rate),
            n_steps=128,
            batch_size=64,
            n_epochs=5,
            gamma=0.99,
            ent_coef=0.01,
            seed=int(config.seed),
            device="cpu",
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
            verbose=0,
        )
        # This is a new randomly-initialised container, not a learned RL model.
        assert _n_updates(model) == 0
        assert int(model.num_timesteps) == 0

        policy = model.policy
        actor_params = _actor_parameters(policy)
        optimizer = th.optim.Adam(actor_params, lr=float(config.learning_rate))
        rng = np.random.default_rng(int(config.seed))
        eval_epochs = {1, config.epochs}
        eval_epochs.update(range(25, config.epochs + 1, 25))

        for epoch in range(1, config.epochs + 1):
            policy.set_training_mode(True)
            permutation = np.arange(train_indices.size)
            rng.shuffle(permutation)
            epoch_losses: list[float] = []
            for start in range(0, permutation.size, config.batch_size):
                batch_indices = th.as_tensor(
                    permutation[start : start + config.batch_size], dtype=th.long
                )
                logits = _policy_actor_logits(policy, train_obs[batch_indices], action_nvec)
                loss = th.stack(_head_losses(logits, train_actions[batch_indices])).mean()
                optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(actor_params, float(config.clip_grad))
                optimizer.step()
                bc_updates += 1
                epoch_losses.append(float(loss.item()))
            train_losses.append(float(np.mean(epoch_losses)) if epoch_losses else float("nan"))

            event: dict[str, Any] = {
                "event": "epoch",
                "time": iso_now(),
                "epoch": epoch,
                "trainLoss": train_losses[-1],
                "bcUpdates": bc_updates,
            }
            if epoch in eval_epochs:
                holdout_metrics = _evaluate_policy(policy, holdout_obs, holdout_actions, action_nvec)
                event["holdoutLoss"] = holdout_metrics["loss"]
                event["holdoutJointAccuracy"] = holdout_metrics["jointAccuracy"]
                evaluation_history.append(
                    {"epoch": epoch, "trainLoss": train_losses[-1], **holdout_metrics}
                )
                if best_holdout_loss is None or holdout_metrics["loss"] < best_holdout_loss - 1e-12:
                    best_holdout_loss = holdout_metrics["loss"]
                    best_epoch = epoch
                    best_state = {
                        name: tensor.detach().clone() for name, tensor in policy.state_dict().items()
                    }
            append_jsonl(run_dir / "bc_training.jsonl", event)

        if best_state is None:
            raise DatasetError("BC never evaluated its holdout set")
        policy.load_state_dict(best_state)
        policy.set_training_mode(False)
        final_holdout = _evaluate_policy(policy, holdout_obs, holdout_actions, action_nvec)

        # These assertions are the contract: offline BC did not create a PPO
        # update, a timestep, or any environment rollout.
        assert _n_updates(model) == 0
        assert int(model.num_timesteps) == 0
        assert offline_env.reset_calls == 0
        assert offline_env.step_calls == 0

        save_model_atomic(
            model,
            run_dir / "bc_policy.zip",
            latest_path=run_dir / "latest.zip",
        )
        status = "completed"
    except BaseException as exc:  # noqa: BLE001
        error = exc
        error_tb = exc.__traceback__

    metrics: dict[str, Any] = {
        "schema": "mc-rl-bc-metrics-v1",
        "kind": "bc",
        "status": status,
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "walltimeSeconds": round(time.monotonic() - started, 6),
        "dataset": str(dataset.path),
        "datasetSha256": dataset_hash,
        "source": dataset.meta.get("source"),
        "teacher_source": dataset.meta.get("teacher"),
        "teacherSource": dataset.meta.get("teacher"),
        "datasetComplete": dataset.meta.get("complete"),
        "epochs": config.epochs,
        "batchSize": config.batch_size,
        "learningRate": float(config.learning_rate),
        "clipGrad": float(config.clip_grad),
        "seed": config.seed,
        "device": config.device,
        "bc_updates": bc_updates,
        "bcUpdates": bc_updates,
        "imitation_updated": bc_updates > 0,
        "imitationUpdated": bc_updates > 0,
        "training_updated": False,
        "trainingUpdated": False,
        "ppoTrainingUpdated": False,
        "ppo": {
            "nUpdates": _n_updates(model) if model is not None else None,
            "numTimesteps": int(model.num_timesteps) if model is not None else None,
            "trainingUpdated": False,
            "note": "PPO container was randomly initialised and never learned; only actor CE",
        },
        "offlineEnv": {
            "resetCalls": offline_env.reset_calls,
            "stepCalls": offline_env.step_calls,
            "rolledOut": False,
        },
        "split": {
            "method": split["method"],
            "holdoutFraction": split["holdoutFraction"],
            "trainEpisodeCount": split["trainEpisodeCount"],
            "holdoutEpisodeCount": split["holdoutEpisodeCount"],
            "trainEpisodes": split["trainEpisodes"],
            "holdoutEpisodes": split["holdoutEpisodes"],
            "train": split["trainEpisodes"],
            "holdout": split["holdoutEpisodes"],
            "trainTransitions": split["trainTransitions"],
            "holdoutTransitions": split["holdoutTransitions"],
        },
        "loss": {
            "trainHistory": train_losses,
            "bestHoldout": best_holdout_loss,
            "best": best_holdout_loss,
            "selectedEpoch": best_epoch,
            "evaluationHistory": [
                {
                    "epoch": entry["epoch"],
                    "trainLoss": entry["trainLoss"],
                    "holdoutLoss": entry["loss"],
                    "jointAccuracy": entry["jointAccuracy"],
                }
                for entry in evaluation_history
            ],
        },
        "evaluation": final_holdout if status == "completed" and error is None else None,
        "selectedEpoch": best_epoch,
        "model": "bc_policy.zip" if status == "completed" else None,
        "latest": "latest.zip" if status == "completed" else None,
        "error": (
            {"type": type(error).__name__, "message": str(error)[:700]} if error is not None else None
        ),
        "note": (
            "offline behaviour cloning on the actor heads; the critic was not trained on "
            "returns, no PPO update or environment rollout happened, and this is not an RL score"
        ),
    }
    atomic_write_json(run_dir / "metrics.json", metrics)
    try:
        vec_env.close()
    except BaseException:
        pass
    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return metrics


# Backwards/CLI friendly alias.
run_bc = train_bc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_collect_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.imitation collect",
        description="Collect scripted teacher demonstrations from the live mc-rl-v2 bridge",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--run-dir", default="rl/runs/demos")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--duel-style", choices=DUEL_STYLES, default="basic")
    parser.add_argument("--opponent", choices=COMBAT_OPPONENTS, default="zombie")
    parser.add_argument("--loadout", default=None, help='JSON loadout, e.g. {"weapon":"fist","shield":false,"armor":"none"}')
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="stationary")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser


def _build_bc_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.imitation train",
        description="Offline behaviour cloning on the PPO policy container",
    )
    parser.add_argument("--dataset", default="rl/runs/demos/demonstrations.npz")
    parser.add_argument("--run-dir", default="rl/runs/bc")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip-grad", type=float, default=0.5)
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    return parser


def _add_collect_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--run-dir", default="rl/runs/demos")
    parser.add_argument("--episodes", type=int, default=48)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--duel-style", choices=DUEL_STYLES, default="basic")
    parser.add_argument("--opponent", choices=COMBAT_OPPONENTS, default="zombie")
    parser.add_argument("--loadout", default=None, help='JSON loadout, e.g. {"weapon":"fist","shield":false,"armor":"none"}')
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default="stationary")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--timeout", type=float, default=15.0)


def _add_bc_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="rl/runs/demos/demonstrations.npz")
    parser.add_argument("--run-dir", default="rl/runs/bc")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip-grad", type=float, default=0.5)
    parser.add_argument("--device", default="cpu", choices=("cpu",))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.imitation",
        description="Scripted teacher collection and offline behaviour cloning",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect = subparsers.add_parser("collect")
    _add_collect_args(collect)
    train = subparsers.add_parser("train")
    _add_bc_args(train)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "collect":
            config = CollectConfig(
                base_url=args.base_url,
                run_dir=Path(args.run_dir),
                episodes=args.episodes,
                max_steps=args.max_steps,
                seed=args.seed,
                task=args.task,
                opponent=args.opponent,
                loadout=json.loads(args.loadout) if args.loadout else None,
                duel_style=args.duel_style,
                stage=args.stage,
                token_file=args.token_file,
                timeout=args.timeout,
            )
            result = collect_demonstrations(config)
            print(
                "collection status={status} episodes_completed={completed}/{requested} "
                "steps={steps} kills_observed={kills} complete={complete} npz={npz}".format(
                    status=result["status"],
                    completed=result["episodesCompleted"],
                    requested=result["episodesRequested"],
                    steps=result["totalSteps"],
                    kills=result["killsObserved"],
                    complete=result["complete"],
                    npz=result["npz"],
                )
            )
            return 0 if result["status"] == "complete" else 1
        if args.command == "train":
            config = BCConfig(
                dataset=Path(args.dataset),
                run_dir=Path(args.run_dir),
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                seed=args.seed,
                clip_grad=args.clip_grad,
                device=args.device,
            )
            metrics = train_bc(config)
            evaluation = metrics["evaluation"] or {}
            print(
                "bc status={status} bc_updates={updates} selected_epoch={epoch} "
                "holdout_loss={loss:.6f} joint_accuracy={joint:.4f} "
                "attack_precision={precision} attack_recall={recall} model={model}".format(
                    status=metrics["status"],
                    updates=metrics["bcUpdates"],
                    epoch=metrics["selectedEpoch"],
                    loss=metrics["loss"]["bestHoldout"] or 0.0,
                    joint=float(evaluation.get("jointAccuracy", 0.0)),
                    precision=evaluation.get("attack", {}).get("precision"),
                    recall=evaluation.get("attack", {}).get("recall"),
                    model=metrics["model"],
                )
            )
            return 0 if metrics["status"] == "completed" else 1
    except KeyboardInterrupt:
        print("interrupted; partial artifacts were written if the run directory was created")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"imitation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
