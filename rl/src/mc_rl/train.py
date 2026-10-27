"""PPO training for the isolated MC RL bridge.

Facts this module is careful about (spec 11.1/11.2):

* SB3's ``_n_updates`` counts outer PPO *epochs* (normally 5 per rollout),
  not mini-batch optimizer steps.  ``training_updated`` is derived strictly
  from ``final_n_updates - initial_n_updates > 0``; resuming a model without
  this run doing any optimisation reports ``training_updated=false``.
* ``policy_updated`` is only recorded once a *subsequent* ``on_rollout_start``
  observes an increased update counter, i.e. after the previous
  ``collect_rollouts`` really reached ``PPO.train()``.
* checkpoints are written every ``checkpoint_freq`` successful transitions
  inside ``on_step``.  That may happen **before** the current rollout has been
  optimised; the checkpoint therefore reflects the policy before this
  rollout's gradient epochs.  Checkpoint names are
  ``checkpoint_XXXXXXXXX.zip`` plus ``latest.zip``.
* a wall-clock stop inside ``on_step`` aborts the current, not-yet-optimised
  rollout (``collect_rollouts`` returns False and ``learn`` breaks before
  ``train()``).  That is reported as ``status=walltime_truncated``, not as a
  completed experiment.
* ``finally`` always attempts to save ``final.zip``/``latest.zip`` and
  ``metrics.json`` so a failed/limited run still leaves honest evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger, configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from .artifacts import (
    TRAIN_RUN_MARKERS,
    append_jsonl,
    atomic_write_json,
    checkpoint_filename,
    iso_now,
    prepare_run_dir,
    save_model_atomic,
)
from .env import (
    ACTION_NVEC,
    ACTION_NVEC_COMBAT,
    COMBAT_OBSERVATION_SIZE,
    COMBAT_OPPONENTS,
    DEFAULT_TASK,
    FEATURE_NAMES,
    OBSERVATION_SIZE,
    PROTOCOL_VERSION,
    TASKS,
    EnvConfigError,
    MinecraftEnv,
    validate_base_url,
)

__all__ = [
    "DEFAULT_HYPERPARAMS",
    "ResumeCompatibilityError",
    "TrainConfig",
    "run_training",
    "main",
]

DEFAULT_HYPERPARAMS: dict[str, Any] = {
    "policy": "MlpPolicy",
    "net_arch": {"pi": [64, 64], "vf": [64, 64]},
    "n_steps": 128,
    "batch_size": 64,
    "n_epochs": 5,
    "gamma": 0.99,
}
DEFAULT_STAGE = "stationary"
_ALLOWED_STAGES = ("stationary", "pursuit")
_INTEROP_THREADS_CONFIGURED = False


class ResumeCompatibilityError(RuntimeError):
    """The checkpoint's PPO hyperparameters differ from the training contract."""


@dataclass
class TrainConfig:
    base_url: str = "http://127.0.0.1:8890"
    run_dir: Path = Path("rl/runs/ppo")
    total_timesteps: int = 4096
    walltime_seconds: float = 1800.0
    checkpoint_freq: int = 256
    learning_rate: float = 0.0003
    ent_coef: float = 0.01
    stage: str = DEFAULT_STAGE
    task: str = DEFAULT_TASK
    opponent: str = "zombie"
    loadout: dict[str, Any] | None = None
    mask: bool = False
    device: str = "cpu"
    num_threads: int = 1
    seed: int = 42
    resume: Path | None = None
    critic_warmup_steps: int = 0
    critic_warmup_epochs: int = 200
    target_kl: float | None = None
    token: str | None = None
    token_file: str | None = None
    timeout: float = 15.0
    tensorboard: bool = True

    def validate(self) -> None:
        validate_base_url(self.base_url)
        if isinstance(self.total_timesteps, bool) or not isinstance(self.total_timesteps, int):
            raise EnvConfigError("total_timesteps must be an integer")
        if self.total_timesteps < 0:
            raise EnvConfigError("total_timesteps must be >= 0")
        if isinstance(self.walltime_seconds, bool) or not isinstance(
            self.walltime_seconds, (int, float)
        ):
            raise EnvConfigError("walltime_seconds must be a number")
        if not np.isfinite(self.walltime_seconds) or self.walltime_seconds < 0:
            raise EnvConfigError("walltime_seconds must be finite and >= 0")
        if (
            isinstance(self.checkpoint_freq, bool)
            or not isinstance(self.checkpoint_freq, int)
            or self.checkpoint_freq < 1
        ):
            raise EnvConfigError("checkpoint_freq must be a positive integer")
        if not isinstance(self.learning_rate, (int, float)) or not np.isfinite(self.learning_rate):
            raise EnvConfigError("learning_rate must be finite")
        if self.learning_rate <= 0:
            raise EnvConfigError("learning_rate must be > 0")
        if not isinstance(self.ent_coef, (int, float)) or not np.isfinite(self.ent_coef):
            raise EnvConfigError("ent_coef must be finite")
        if self.ent_coef < 0:
            raise EnvConfigError("ent_coef must be >= 0")
        if self.task not in TASKS:
            raise EnvConfigError(f"task must be one of {TASKS}")
        if self.task == "navigate":
            if self.stage != DEFAULT_STAGE:
                raise EnvConfigError("stage only applies to the duel task")
        elif self.task == "duel" and self.stage not in _ALLOWED_STAGES:
            raise EnvConfigError(f"stage must be one of {_ALLOWED_STAGES}")
        if self.task == "combat" and self.opponent not in (*COMBAT_OPPONENTS, "mixed"):
            raise EnvConfigError(f"combat opponent must be one of {(*COMBAT_OPPONENTS, 'mixed')}")
        if self.loadout is not None:
            if self.task != "combat":
                raise EnvConfigError("loadout is only valid for the combat task")
            if not isinstance(self.loadout, dict):
                raise EnvConfigError("loadout must be an object")
        if self.mask and self.task != "combat":
            raise EnvConfigError("mask is only valid for the combat task")
        if self.device != "cpu":
            raise EnvConfigError(
                "this project trains PPO on CPU only (device='cpu'); GPU results are not part of the contract"
            )
        if isinstance(self.num_threads, bool) or not isinstance(self.num_threads, int):
            raise EnvConfigError("num_threads must be an integer")
        if self.num_threads < 1:
            raise EnvConfigError("num_threads must be >= 1")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise EnvConfigError("seed must be an integer")
        if not 0 <= int(self.seed) <= (1 << 53) - 1:
            raise EnvConfigError("seed must be a JS-safe non-negative integer")
        if isinstance(self.critic_warmup_steps, bool) or not isinstance(self.critic_warmup_steps, int):
            raise EnvConfigError("critic_warmup_steps must be an integer")
        if self.critic_warmup_steps < 0:
            raise EnvConfigError("critic_warmup_steps must be >= 0")
        if isinstance(self.critic_warmup_epochs, bool) or not isinstance(self.critic_warmup_epochs, int):
            raise EnvConfigError("critic_warmup_epochs must be an integer")
        if self.critic_warmup_epochs < 1:
            raise EnvConfigError("critic_warmup_epochs must be >= 1")
        if self.target_kl is not None and (
            not isinstance(self.target_kl, (int, float)) or not np.isfinite(self.target_kl) or self.target_kl <= 0
        ):
            raise EnvConfigError("target_kl must be a positive finite number or None")


@dataclass
class _RecorderStats:
    terminal_episodes: int = 0
    kills: int = 0
    successes: int = 0
    deaths: int = 0
    falls: int = 0
    out_of_course: int = 0
    timeouts: int = 0
    out_of_arena: int = 0
    unconfirmed: int = 0
    incomplete_other: int = 0
    incomplete_fragments: int = 0
    total_reward: float = 0.0
    total_steps: int = 0


class BridgeEpisodeRecorder(gym.Wrapper):
    """Record bridge episodes separately from SB3 ``Monitor`` episodes.

    A terminal/truncated bridge response is a *complete bridge episode* and is
    appended to ``episodes.jsonl``.  If training stops while an episode is
    still open, ``finalize_incomplete()`` writes a clearly marked fragment
    (``complete=false``) instead of pretending it was a finished episode.
    """

    def __init__(self, env: gym.Env, path: Path) -> None:
        super().__init__(env)
        self.path = Path(path)
        self.stats = _RecorderStats()
        self._open = False
        self._episode_id: str | None = None
        self._stage = "stationary"
        self._task = DEFAULT_TASK
        self._seed: int | None = None
        self._steps = 0
        self._return = 0.0
        self._control_ticks = 0

    def reset(self, **kwargs):
        if self._open:
            if self._steps > 0:
                self._write_record(complete=False, reason="reset-before-terminal")
            else:
                self._open = False
        obs, info = self.env.reset(**kwargs)
        info = dict(info or {})
        self._open = True
        self._episode_id = info.get("episodeId") or getattr(self.env, "episode_id", None)
        self._stage = info.get("stage") or getattr(self.env, "stage", "stationary")
        self._task = info.get("task") or getattr(self.env, "task", DEFAULT_TASK)
        self._seed = info.get("seed", getattr(self.env, "episode_seed", None))
        self._steps = 0
        self._return = 0.0
        self._control_ticks = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info or {})
        self._steps += 1
        self.stats.total_steps += 1
        self._return += float(reward)
        self.stats.total_reward += float(reward)
        control = info.get("controlTicks")
        if isinstance(control, int) and not isinstance(control, bool):
            self._control_ticks += control
        if terminated or truncated:
            self._write_record(
                complete=True,
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info,
            )
        return obs, reward, terminated, truncated, info

    def _write_record(
        self,
        *,
        complete: bool,
        reason: str | None = None,
        terminated: bool = False,
        truncated: bool = False,
        info: dict[str, Any] | None = None,
    ) -> None:
        info = dict(info or {})
        reason_value = info.get("reason", reason)
        kill_confirmed = info.get("killConfirmed") is True or reason_value == "kill"
        success = info.get("success") is True or reason_value == "success"
        death = info.get("death") is True or reason_value == "death"
        fell = reason_value == "fell"
        out_of_course = reason_value == "out-of-course"
        out_of_arena = info.get("outOfArena") is True or reason_value == "out-of-arena"
        timeout = info.get("timeout") is True or reason_value == "timeout"
        unconfirmed = info.get("targetLost") is True or reason_value == "target-lost-unconfirmed"

        if complete:
            self.stats.terminal_episodes += 1
            if kill_confirmed:
                self.stats.kills += 1
            elif success:
                self.stats.successes += 1
            elif death:
                self.stats.deaths += 1
            elif fell:
                self.stats.falls += 1
            elif out_of_course:
                self.stats.out_of_course += 1
            elif out_of_arena:
                self.stats.out_of_arena += 1
            elif timeout:
                self.stats.timeouts += 1
            elif unconfirmed:
                self.stats.unconfirmed += 1
            else:
                self.stats.incomplete_other += 1
        else:
            self.stats.incomplete_fragments += 1

        record = {
            "event": "bridge_episode",
            "time": iso_now(),
            "episodeId": self._episode_id,
            "stage": self._stage,
            "task": self._task,
            "seed": self._seed,
            "steps": self._steps,
            "controlTicks": self._control_ticks,
            "totalReward": round(self._return, 6),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "complete": bool(complete),
            "fragment": not bool(complete),
            "reason": reason_value,
            "killConfirmed": bool(kill_confirmed),
            "success": bool(success),
            "death": bool(death),
            "fell": bool(fell),
            "outOfCourse": bool(out_of_course),
            "outOfArena": bool(out_of_arena),
            "timeout": bool(timeout),
            "targetLostUnconfirmed": bool(unconfirmed),
        }
        append_jsonl(self.path, record)
        self._open = False

    def finalize_incomplete(self) -> None:
        if self._open:
            if self._steps > 0:
                self._write_record(complete=False, reason="client-stopped-before-terminal")
            else:
                # DummyVecEnv auto-resets immediately after a terminal step; if
                # training ends right there, the fresh episode has no decision
                # or transition and must not be reported as a fragment.
                self._open = False


def _configure_torch(num_threads: int) -> None:
    global _INTEROP_THREADS_CONFIGURED
    th.set_num_threads(int(num_threads))
    if not _INTEROP_THREADS_CONFIGURED:
        try:
            th.set_num_interop_threads(1)
        except RuntimeError:
            # set_num_interop_threads can only be called before parallel work.
            pass
        _INTEROP_THREADS_CONFIGURED = True


def _n_updates(model: PPO) -> int:
    value = getattr(model, "_n_updates", None)
    if value is None:  # pragma: no cover - future SB3 compatibility
        value = getattr(model, "n_updates", 0)
    return int(value)


def _linear_out_features(module: th.nn.Module) -> list[int]:
    return [layer.out_features for layer in module.modules() if isinstance(layer, th.nn.Linear)]


def _validate_spaces(env: gym.Env) -> None:
    if not isinstance(env.action_space, spaces.MultiDiscrete):
        raise EnvConfigError("environment action_space must be MultiDiscrete([3,3,5,3,2,2])")
    nvec = env.action_space.nvec.tolist()
    if nvec not in (list(ACTION_NVEC), list(ACTION_NVEC_COMBAT)):
        raise EnvConfigError(
            f"environment action_space must be {list(ACTION_NVEC)} or {list(ACTION_NVEC_COMBAT)}, got {nvec}"
        )
    obs_space = env.observation_space
    allowed_shapes = ((OBSERVATION_SIZE,), (COMBAT_OBSERVATION_SIZE,))
    if not isinstance(obs_space, spaces.Box) or obs_space.shape not in allowed_shapes:
        raise EnvConfigError(
            f"environment observation_space must be Box(48,) or Box(88,), got {obs_space}"
        )
    if obs_space.dtype != np.float32:
        raise EnvConfigError(f"environment observation dtype must be float32, got {obs_space.dtype}")


def _make_logger(sb3_dir: Path, *, tensorboard: bool) -> Logger:
    sb3_dir.mkdir(parents=True, exist_ok=True)
    formats = ["csv"]
    if tensorboard:
        formats.append("tensorboard")
    return configure(str(sb3_dir), formats)


def _check_resume_hyperparams(model: PPO, *, source: str | None = None) -> None:
    problems: list[str] = []
    if int(model.n_steps) != DEFAULT_HYPERPARAMS["n_steps"]:
        problems.append(f"n_steps={model.n_steps} (expected {DEFAULT_HYPERPARAMS['n_steps']})")
    if int(model.batch_size) != DEFAULT_HYPERPARAMS["batch_size"]:
        problems.append(f"batch_size={model.batch_size} (expected {DEFAULT_HYPERPARAMS['batch_size']})")
    if int(model.n_epochs) != DEFAULT_HYPERPARAMS["n_epochs"]:
        problems.append(f"n_epochs={model.n_epochs} (expected {DEFAULT_HYPERPARAMS['n_epochs']})")
    if abs(float(model.gamma) - DEFAULT_HYPERPARAMS["gamma"]) > 1e-12:
        problems.append(f"gamma={model.gamma} (expected {DEFAULT_HYPERPARAMS['gamma']})")
    expected_arch = [64, 64]
    policy_arch = _linear_out_features(model.policy.mlp_extractor.policy_net)
    value_arch = _linear_out_features(model.policy.mlp_extractor.value_net)
    if policy_arch != expected_arch or value_arch != expected_arch:
        problems.append(
            f"net_arch pi={policy_arch} vf={value_arch} (expected pi={expected_arch} vf={expected_arch})"
        )
    if problems:
        location = f" from {source}" if source else ""
        raise ResumeCompatibilityError(
            "resume checkpoint is incompatible with the fixed PPO contract" + location + ": "
            + "; ".join(problems)
        )


def _resume_path(raw: str | os.PathLike[str]) -> Path:
    path = Path(raw).expanduser()
    if path.is_file():
        return path
    with_zip = path.with_suffix(".zip") if path.suffix != ".zip" else path
    if with_zip.is_file():
        return with_zip
    raise FileNotFoundError(f"resume model not found: {path} (or {with_zip})")


class _TrainingCallback(BaseCallback):
    """Checkpoints, wall-clock truncation and truthful update accounting."""

    def __init__(
        self,
        *,
        config: TrainConfig,
        run_dir: Path,
        started_at: float,
        events_path: Path,
        recorder: BridgeEpisodeRecorder,
    ) -> None:
        super().__init__(verbose=0)
        self.config = config
        self.run_dir = run_dir
        self.started_at = started_at
        self.events_path = events_path
        self.recorder = recorder
        self.successful_transitions = 0
        self.next_checkpoint = int(config.checkpoint_freq)
        self.checkpoints: list[str] = []
        self.policy_updated = False
        self.walltime_exceeded = False
        self._updates_at_rollout_end: int | None = None
        self.rollouts_started = 0
        self.rollouts_completed = 0
        self._elapsed_at_stop: float | None = None

    def _log(self, **record: Any) -> None:
        record.setdefault("time", iso_now())
        append_jsonl(self.events_path, record)

    def _on_training_start(self) -> None:
        self._log(
            event="training_start",
            nUpdates=_n_updates(self.model),
            numTimesteps=self.model.num_timesteps,
        )

    def _on_rollout_start(self) -> None:
        current = _n_updates(self.model)
        if self._updates_at_rollout_end is not None and current > self._updates_at_rollout_end:
            self.policy_updated = True
            self._log(
                event="policy_updated",
                nUpdates=current,
                previousRolloutEndUpdates=self._updates_at_rollout_end,
                confirmedAt="rollout_start",
            )
        self.rollouts_started += 1
        self._log(
            event="rollout_start",
            rolloutsStarted=self.rollouts_started,
            nUpdates=current,
            numTimesteps=self.model.num_timesteps,
        )

    def _on_step(self) -> bool:
        n_envs = int(getattr(self.training_env, "num_envs", 1))
        self.successful_transitions += n_envs

        while self.successful_transitions >= self.next_checkpoint:
            step = self.next_checkpoint
            name = checkpoint_filename(step)
            save_model_atomic(
                self.model,
                self.run_dir / name,
                latest_path=self.run_dir / "latest.zip",
            )
            self.checkpoints.append(name)
            self._log(
                event="checkpoint",
                step=step,
                file=name,
                nUpdates=_n_updates(self.model),
                numTimesteps=self.model.num_timesteps,
                note="saved during on_step; may precede this rollout's optimisation",
            )
            self.next_checkpoint += int(self.config.checkpoint_freq)

        elapsed = time.monotonic() - self.started_at
        if elapsed >= float(self.config.walltime_seconds):
            self.walltime_exceeded = True
            self._elapsed_at_stop = elapsed
            self._log(
                event="walltime_stop",
                elapsedSeconds=round(elapsed, 6),
                walltimeSeconds=self.config.walltime_seconds,
                successfulTransitions=self.successful_transitions,
                note="current rollout is not optimised after this stop",
            )
            return False
        return True

    def _on_rollout_end(self) -> None:
        self.rollouts_completed += 1
        # At this point SB3 has not called PPO.train() yet; the counter is
        # captured so the next rollout_start can confirm real optimisation.
        self._updates_at_rollout_end = _n_updates(self.model)
        self._log(
            event="rollout_end",
            rolloutsCompleted=self.rollouts_completed,
            nUpdates=self._updates_at_rollout_end,
            numTimesteps=self.model.num_timesteps,
            successfulTransitions=self.successful_transitions,
        )

    def _on_training_end(self) -> None:
        self._log(
            event="training_end",
            nUpdates=_n_updates(self.model),
            numTimesteps=self.model.num_timesteps,
            successfulTransitions=self.successful_transitions,
            policyUpdated=self.policy_updated,
        )


def _env_factory(config: TrainConfig) -> MinecraftEnv:
    if config.mask:
        from .mask import MaskedCombatEnv

        return MaskedCombatEnv(
        config.base_url,
        token=config.token,
        token_file=config.token_file,
        timeout=config.timeout,
        seed=config.seed,
        stage=config.stage,
        task=config.task,
        opponent=config.opponent,
        loadout=config.loadout,
    )


def _safe_error(exc: BaseException) -> dict[str, str]:
    message = str(exc)
    if len(message) > 700:
        message = message[:697] + "..."
    return {"type": type(exc).__name__, "message": message}


def _versions() -> dict[str, str]:
    import gymnasium
    import stable_baselines3

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": th.__version__,
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
    }


def _warmup_critic(
    model: PPO,
    vec_env: DummyVecEnv,
    *,
    steps: int,
    epochs: int,
    gamma: float,
    seed: int,
) -> dict[str, Any]:
    """Train only the value path on BC-policy rollouts.

    BC checkpoints carry a random critic; PPO's first advantages are then noise.
    Freeze the actor, collect a small on-policy batch with the loaded policy and
    fit the value net before any PPO update.
    """

    if steps <= 0:
        return {"steps": 0, "epochs": 0, "finalLoss": None}
    policy = model.policy
    policy.set_training_mode(True)
    value_params = list(policy.mlp_extractor.value_net.parameters()) + list(policy.value_net.parameters())
    optimizer = th.optim.Adam(value_params, lr=1e-3)
    observations: list[np.ndarray] = []
    returns: list[float] = []
    obs = vec_env.reset()
    episode_obs: list[np.ndarray] = []
    episode_rewards: list[float] = []
    collected = 0
    while collected < steps:
        pre_obs = np.asarray(obs[0], dtype=np.float32).copy()
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, _infos = vec_env.step(actions)
        episode_obs.append(pre_obs)
        episode_rewards.append(float(rewards[0]))
        collected += 1
        if bool(dones[0]):
            running = 0.0
            discounted = [0.0] * len(episode_rewards)
            for index in range(len(episode_rewards) - 1, -1, -1):
                running = episode_rewards[index] + gamma * running
                discounted[index] = running
            observations.extend(episode_obs)
            returns.extend(discounted)
            episode_obs = []
            episode_rewards = []
    # Keep the trailing partial episode with a zero bootstrap.
    if episode_rewards:
        running = 0.0
        discounted = [0.0] * len(episode_rewards)
        for index in range(len(episode_rewards) - 1, -1, -1):
            running = episode_rewards[index] + gamma * running
            discounted[index] = running
        observations.extend(episode_obs)
        returns.extend(discounted)
    if not observations:
        return {"steps": 0, "epochs": 0, "finalLoss": None}
    x = th.as_tensor(np.asarray(observations, dtype=np.float32), dtype=th.float32)
    y = th.as_tensor(np.asarray(returns, dtype=np.float32), dtype=th.float32).unsqueeze(1)
    generator = th.Generator()
    generator.manual_seed(int(seed))
    final_loss = None
    for _epoch in range(epochs):
        permutation = th.randperm(x.shape[0], generator=generator)
        for start in range(0, x.shape[0], 128):
            index = permutation[start : start + 128]
            optimizer.zero_grad()
            prediction = policy.predict_values(x[index])
            loss = th.nn.functional.mse_loss(prediction, y[index])
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().item())
    model._last_obs = None
    model._last_episode_starts = None
    return {"steps": int(len(observations)), "epochs": int(epochs), "finalLoss": final_loss}


def run_training(
    config: TrainConfig,
    *,
    env: gym.Env | None = None,
    env_factory: Callable[[], gym.Env] | None = None,
) -> dict[str, Any]:
    """Run one PPO training session and return the written metrics.

    ``env``/``env_factory`` are injection points for tests; production callers
    omit them and a :class:`MinecraftEnv` is created from ``config``.
    """

    config.validate()
    _configure_torch(config.num_threads)
    run_dir = prepare_run_dir(config.run_dir, markers=TRAIN_RUN_MARKERS)
    run_id = uuid.uuid4().hex
    created_at = iso_now()
    started_monotonic = time.monotonic()
    events_path = run_dir / "training.jsonl"
    tensorboard_dir = run_dir / "sb3"
    resume_source: Path | None = None
    if config.resume is not None:
        resume_source = _resume_path(config.resume)

    config_doc = {
        "schema": "mc-rl-train-config-v1",
        "kind": "ppo",
        "runId": run_id,
        "createdAt": created_at,
        "protocolVersion": PROTOCOL_VERSION,
        "baseUrl": config.base_url,
        "runDir": str(run_dir),
        "task": config.task,
        "stage": config.stage,
        "opponent": config.opponent,
        "loadout": config.loadout,
        "mask": config.mask,
        "seed": config.seed,
        "totalTimesteps": config.total_timesteps,
        "total_timesteps": config.total_timesteps,
        "walltimeSeconds": config.walltime_seconds,
        "walltime_seconds": config.walltime_seconds,
        "checkpointFreq": config.checkpoint_freq,
        "checkpoint_freq": config.checkpoint_freq,
        "learningRate": config.learning_rate,
        "learning_rate": config.learning_rate,
        "entCoef": config.ent_coef,
        "ent_coef": config.ent_coef,
        "device": config.device,
        "numThreads": config.num_threads,
        "num_threads": config.num_threads,
        "n_steps": DEFAULT_HYPERPARAMS["n_steps"],
        "batch_size": DEFAULT_HYPERPARAMS["batch_size"],
        "n_epochs": DEFAULT_HYPERPARAMS["n_epochs"],
        "gamma": DEFAULT_HYPERPARAMS["gamma"],
        "net_arch": DEFAULT_HYPERPARAMS["net_arch"],
        "tensorboard": config.tensorboard,
        "resume": str(resume_source) if resume_source is not None else None,
        "criticWarmupSteps": config.critic_warmup_steps,
        "criticWarmupEpochs": config.critic_warmup_epochs,
        "targetKl": config.target_kl,
        "resumeOverrides": (
            {"learningRate": config.learning_rate, "entCoef": config.ent_coef}
            if resume_source is not None
            else None
        ),
        "hyperparameters": {
            "policy": DEFAULT_HYPERPARAMS["policy"],
            "netArch": DEFAULT_HYPERPARAMS["net_arch"],
            "nSteps": DEFAULT_HYPERPARAMS["n_steps"],
            "batchSize": DEFAULT_HYPERPARAMS["batch_size"],
            "nEpochs": DEFAULT_HYPERPARAMS["n_epochs"],
            "gamma": DEFAULT_HYPERPARAMS["gamma"],
            "learningRate": config.learning_rate,
            "entCoef": config.ent_coef,
        },
        "checkpointNote": (
            "checkpoints are written every checkpointFreq successful transitions inside "
            "on_step and may precede the current rollout's PPO optimisation"
        ),
        "versions": _versions(),
    }
    atomic_write_json(run_dir / "config.json", config_doc)
    append_jsonl(
        events_path,
        {
            "event": "run_start",
            "time": created_at,
            "runId": run_id,
            "totalTimesteps": config.total_timesteps,
            "walltimeSeconds": config.walltime_seconds,
            "resume": str(resume_source) if resume_source is not None else None,
        },
    )

    env_obj: gym.Env | None = env
    vec_env: DummyVecEnv | None = None
    monitor: Monitor | None = None
    recorder: BridgeEpisodeRecorder | None = None
    callback: _TrainingCallback | None = None
    model: PPO | None = None
    health: dict[str, Any] | None = None
    error: BaseException | None = None
    error_tb = None
    learn_started = False
    resumed = False
    resume_info: dict[str, Any] | None = None
    final_model_saved = False
    finalize_errors: list[dict[str, str]] = []
    initial_updates = 0
    initial_timesteps = 0
    logger_closed = False

    try:
        if env_obj is None:
            env_obj = (env_factory or (lambda: _env_factory(config)))()
        _validate_spaces(env_obj)
        if hasattr(env_obj, "check_health"):
            health = env_obj.check_health()  # type: ignore[attr-defined]
            atomic_write_json(
                run_dir / "health.json",
                dict(health, capturedAt=iso_now(), endpoint=config.base_url),
            )
        else:
            # Keep the artifact present for injected/fake environments, but be
            # explicit that no bridge health was actually captured.
            health = {
                "captured": False,
                "protocolVersion": None,
                "ready": None,
                "fullReady": None,
                "ownerActive": None,
                "reason": "environment does not expose check_health",
            }
            atomic_write_json(
                run_dir / "health.json",
                dict(health, capturedAt=iso_now(), endpoint=config.base_url),
            )

        recorder = BridgeEpisodeRecorder(env_obj, run_dir / "episodes.jsonl")
        monitor = Monitor(recorder, filename=str(run_dir / "monitor.csv"))
        vec_env = DummyVecEnv([lambda: monitor])
        vec_env.seed(config.seed)

        policy_kwargs = {"net_arch": DEFAULT_HYPERPARAMS["net_arch"]}
        if resume_source is not None:
            model = PPO.load(
                str(resume_source),
                env=vec_env,
                device="cpu",
            )
            # Capture loaded counters before compatibility checks so a rejected
            # resume reports a zero delta instead of counting old learning.
            initial_updates = _n_updates(model)
            initial_timesteps = int(model.num_timesteps)
            _check_resume_hyperparams(model, source=str(resume_source))
            model.learning_rate = float(config.learning_rate)
            model._setup_lr_schedule()
            model.ent_coef = float(config.ent_coef)
            model.target_kl = config.target_kl
            # Bind the checkpoint to a *new* environment: SB3 would otherwise
            # reuse the saved _last_obs and never reset this env.
            model._last_obs = None
            model._last_episode_starts = None
            resumed = True
            resume_info = {
                "source": str(resume_source),
                "initialNUpdates": initial_updates,
                "initialNumTimesteps": initial_timesteps,
                "learningRateOverride": float(config.learning_rate),
                "entCoefOverride": float(config.ent_coef),
                "compatible": True,
            }
            append_jsonl(
                events_path,
                {
                    "event": "resume_loaded",
                    "time": iso_now(),
                    "source": str(resume_source),
                    "initialNUpdates": initial_updates,
                    "initialNumTimesteps": initial_timesteps,
                    "learningRate": float(config.learning_rate),
                    "entCoef": float(config.ent_coef),
                },
            )
        else:
            model = PPO(
                DEFAULT_HYPERPARAMS["policy"],
                vec_env,
                learning_rate=config.learning_rate,
                n_steps=DEFAULT_HYPERPARAMS["n_steps"],
                batch_size=DEFAULT_HYPERPARAMS["batch_size"],
                n_epochs=DEFAULT_HYPERPARAMS["n_epochs"],
                gamma=DEFAULT_HYPERPARAMS["gamma"],
                ent_coef=config.ent_coef,
                target_kl=config.target_kl,
                seed=config.seed,
                device="cpu",
                policy_kwargs=policy_kwargs,
                verbose=0,
            )
            initial_updates = _n_updates(model)
            initial_timesteps = int(model.num_timesteps)

        model.set_logger(_make_logger(tensorboard_dir, tensorboard=config.tensorboard))
        callback = _TrainingCallback(
            config=config,
            run_dir=run_dir,
            started_at=started_monotonic,
            events_path=events_path,
            recorder=recorder,
        )
        warmup = _warmup_critic(
            model,
            vec_env,
            steps=int(config.critic_warmup_steps),
            epochs=int(config.critic_warmup_epochs),
            gamma=float(DEFAULT_HYPERPARAMS["gamma"]),
            seed=int(config.seed),
        )
        append_jsonl(
            events_path,
            {"event": "critic_warmup", "time": iso_now(), **warmup},
        )
        learn_started = True
        model.learn(
            total_timesteps=int(config.total_timesteps),
            callback=callback,
            tb_log_name="PPO",
            reset_num_timesteps=not resumed,
            progress_bar=False,
        )
    except BaseException as exc:  # noqa: BLE001 - finally must persist honest metrics
        error = exc
        error_tb = exc.__traceback__

    finished_monotonic = time.monotonic()
    final_updates = _n_updates(model) if model is not None else initial_updates
    final_timesteps = int(model.num_timesteps) if model is not None else initial_timesteps

    # Final artifacts are written even for failures/truncation.  A checkpoint
    # is only saved after the model exists and learning was actually started.
    try:
        if recorder is not None:
            recorder.finalize_incomplete()
        if model is not None and learn_started:
            save_model_atomic(
                model,
                run_dir / "final.zip",
                latest_path=run_dir / "latest.zip",
            )
            final_model_saved = True
    except BaseException as exc:  # noqa: BLE001
        finalize_errors.append(_safe_error(exc))

    if model is not None:
        try:
            model.logger.close()
            logger_closed = True
        except BaseException:
            pass

    recorder_stats = recorder.stats if recorder is not None else _RecorderStats()
    monitor_episodes = 0
    if monitor is not None:
        try:
            monitor_episodes = len(monitor.episode_returns)
        except BaseException:
            monitor_episodes = 0

    if error is None and finalize_errors:
        status = "failed"
    elif error is not None:
        status = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed"
    elif callback is not None and callback.walltime_exceeded:
        status = "walltime_truncated"
    else:
        status = "completed"

    n_updates_this_run = final_updates - initial_updates
    training_updated = n_updates_this_run > 0
    policy_updated = bool(callback.policy_updated) if callback is not None else False
    successful_transitions = callback.successful_transitions if callback is not None else 0

    metrics: dict[str, Any] = {
        "schema": "mc-rl-train-metrics-v1",
        "kind": "ppo",
        "runId": run_id,
        "status": status,
        "createdAt": created_at,
        "finishedAt": iso_now(),
        "walltimeSeconds": round(finished_monotonic - started_monotonic, 6),
        "walltimeLimitSeconds": config.walltime_seconds,
        "task": config.task,
        "stage": config.stage,
        "opponent": config.opponent,
        "loadout": config.loadout,
        "mask": config.mask,
        "seed": config.seed,
        "device": config.device,
        "numThreads": config.num_threads,
        "totalTimestepsRequested": config.total_timesteps,
        "initialNumTimesteps": initial_timesteps,
        "finalNumTimesteps": final_timesteps,
        "numTimestepsThisRun": final_timesteps - initial_timesteps,
        "timestepsRoundedUpByRollout": (final_timesteps - initial_timesteps)
        > config.total_timesteps,
        "initialNUpdates": initial_updates,
        "initial_n_updates": initial_updates,
        "finalNUpdates": final_updates,
        "final_n_updates": final_updates,
        "nUpdatesThisRun": n_updates_this_run,
        "n_updates_this_run": n_updates_this_run,
        "numUpdatesThisRun": n_updates_this_run,
        "trainingUpdated": bool(training_updated),
        "training_updated": bool(training_updated),
        "policyUpdated": policy_updated,
        "policy_updated": policy_updated,
        "policyUpdatedNote": (
            "true only after a later rollout_start observed a higher SB3 n_updates counter"
        ),
        "successfulTransitions": successful_transitions,
        "successful_transitions": successful_transitions,
        "episodes": {
            "monitorEpisodes": monitor_episodes,
            "bridgeEpisodes": recorder_stats.terminal_episodes,
            "incompleteFragments": recorder_stats.incomplete_fragments,
            "kills": recorder_stats.kills,
            "successes": recorder_stats.successes,
            "deaths": recorder_stats.deaths,
            "falls": recorder_stats.falls,
            "outOfCourse": recorder_stats.out_of_course,
            "timeouts": recorder_stats.timeouts,
            "outOfArena": recorder_stats.out_of_arena,
            "unconfirmed": recorder_stats.unconfirmed,
            "incompleteOther": recorder_stats.incomplete_other,
            "totalReward": round(recorder_stats.total_reward, 6),
            "totalSteps": recorder_stats.total_steps,
        },
        "checkpoints": list(callback.checkpoints) if callback is not None else [],
        "checkpointFreq": config.checkpoint_freq,
        "latestCheckpoint": "latest.zip" if (run_dir / "latest.zip").is_file() else None,
        "finalModel": "final.zip" if final_model_saved else None,
        "monitorCsv": "monitor.csv",
        "episodesJsonl": "episodes.jsonl",
        "trainingJsonl": "training.jsonl",
        "sb3ProgressCsv": "sb3/progress.csv",
        "tensorboardDir": "sb3" if config.tensorboard else None,
        "health": (
            {
                "captured": bool(health is not None and health.get("captured", True)),
                "protocolVersion": health.get("protocolVersion") if health else None,
                "ready": health.get("ready") if health else None,
                "fullReady": health.get("fullReady") if health else None,
                "ownerActive": health.get("ownerActive") if health else None,
                "observationSize": health.get("observationSize") if health else None,
                "actionNvec": health.get("actionNvec") if health else None,
                "actionTicks": health.get("actionTicks") if health else None,
                "actionTickMode": health.get("actionTickMode") if health else None,
                "isolated": health.get("isolated") if health else None,
                "featureCount": len(health.get("featureNames", [])) if health else 0,
            }
            if health is not None
            else {"captured": False}
        ),
        "resume": resume_info,
        "resumed": resumed,
        "finalizeErrors": finalize_errors,
        "error": _safe_error(error) if error is not None else None,
        "hyperparameters": config_doc["hyperparameters"],
        "n_steps": DEFAULT_HYPERPARAMS["n_steps"],
        "batch_size": DEFAULT_HYPERPARAMS["batch_size"],
        "n_epochs": DEFAULT_HYPERPARAMS["n_epochs"],
        "gamma": DEFAULT_HYPERPARAMS["gamma"],
        "runDir": str(run_dir),
        "protocolVersion": PROTOCOL_VERSION,
        "note": (
            "nUpdates counts SB3 PPO epochs (normally 5 per rollout), not mini-batch steps; "
            "checkpoints may precede the current rollout's optimisation"
        ),
    }
    try:
        atomic_write_json(run_dir / "metrics.json", metrics)
    except BaseException as exc:  # noqa: BLE001
        finalize_errors.append(_safe_error(exc))
        metrics["finalizeErrors"] = finalize_errors
    try:
        append_jsonl(
            events_path,
            {
                "event": "run_end",
                "time": metrics["finishedAt"],
                "status": status,
                "initialNUpdates": initial_updates,
                "finalNUpdates": final_updates,
                "nUpdatesThisRun": n_updates_this_run,
                "trainingUpdated": bool(training_updated),
                "policyUpdated": policy_updated,
                "successfulTransitions": successful_transitions,
                "errorType": type(error).__name__ if error is not None else None,
            },
        )
    except BaseException:
        pass

    # Release the bridge owner; closing the VecEnv closes Monitor/env.
    try:
        if vec_env is not None:
            vec_env.close()
        elif env_obj is not None:
            env_obj.close()
    except BaseException:
        pass

    if error is not None:
        raise error.with_traceback(error_tb)  # type: ignore[arg-type]
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m mc_rl.train",
        description="PPO training against the isolated mc-rl-v2 bridge (task-oriented)",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8890")
    parser.add_argument("--run-dir", default="rl/runs/ppo")
    parser.add_argument("--total-timesteps", type=int, default=4096)
    parser.add_argument("--walltime-seconds", type=float, default=1800.0)
    parser.add_argument("--checkpoint-freq", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--task", choices=TASKS, default=DEFAULT_TASK)
    parser.add_argument("--stage", choices=_ALLOWED_STAGES, default=DEFAULT_STAGE)
    parser.add_argument("--opponent", choices=(*COMBAT_OPPONENTS, "mixed"), default="zombie")
    parser.add_argument("--loadout", default=None, help='JSON loadout for combat')
    parser.add_argument("--mask", action="store_true", help="apply combat action masking")
    parser.add_argument("--device", default="cpu", choices=("cpu",))
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="checkpoint .zip to resume from")
    parser.add_argument("--critic-warmup-steps", type=int, default=0)
    parser.add_argument("--critic-warmup-epochs", type=int, default=200)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--token-file", default=None, help="bridge token file (value is never printed)")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument(
        "--no-tensorboard",
        action="store_false",
        dest="tensorboard",
        help="write CSV progress but no TensorBoard events",
    )
    parser.set_defaults(tensorboard=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = TrainConfig(
        base_url=args.base_url,
        run_dir=Path(args.run_dir),
        total_timesteps=args.total_timesteps,
        walltime_seconds=args.walltime_seconds,
        checkpoint_freq=args.checkpoint_freq,
        learning_rate=args.learning_rate,
        ent_coef=args.ent_coef,
        task=args.task,
        stage=args.stage,
        opponent=args.opponent,
        loadout=json.loads(args.loadout) if args.loadout else None,
        mask=args.mask,
        device=args.device,
        num_threads=args.num_threads,
        seed=args.seed,
        resume=Path(args.resume) if args.resume else None,
        critic_warmup_steps=args.critic_warmup_steps,
        critic_warmup_epochs=args.critic_warmup_epochs,
        target_kl=args.target_kl,
        token_file=args.token_file,
        timeout=args.timeout,
        tensorboard=args.tensorboard,
    )
    try:
        metrics = run_training(config)
    except KeyboardInterrupt:
        print("training interrupted; metrics were written if the run directory was created")
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI reports honest failure
        print(f"training failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        "training status={status} transitions={transitions} n_updates={updates} "
        "(initial={initial}, this_run={delta}, training_updated={updated}, "
        "policy_updated={policy}) checkpoints={checkpoints} run_dir={run_dir}".format(
            status=metrics["status"],
            transitions=metrics["successfulTransitions"],
            updates=metrics["finalNUpdates"],
            initial=metrics["initialNUpdates"],
            delta=metrics["nUpdatesThisRun"],
            updated=metrics["trainingUpdated"],
            policy=metrics["policyUpdated"],
            checkpoints=len(metrics["checkpoints"]),
            run_dir=metrics["runDir"],
        )
    )
    return 0 if metrics["status"] in ("completed", "walltime_truncated") else 1


if __name__ == "__main__":
    raise SystemExit(main())
