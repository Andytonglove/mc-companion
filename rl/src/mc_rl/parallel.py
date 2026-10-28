"""Parallel vector environments for independent bridge instances."""
from __future__ import annotations

from functools import partial
from pathlib import Path

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .env import MinecraftEnv, _validate_combat_loadout
from .mask import MaskedCombatEnv


def make_env(
    base_url: str,
    task: str,
    opponent: str,
    loadout: dict,
    mask: bool,
    monitor_path: str,
):
    cls = MaskedCombatEnv if mask else MinecraftEnv
    env = cls(
        base_url, task=task, opponent=opponent,
        loadout=_validate_combat_loadout(loadout),
    )
    return Monitor(env, filename=monitor_path)


def make_vec_env(
    base_urls: list[str],
    *,
    task: str,
    opponent: str,
    loadout: dict,
    mask: bool,
    run_dir: Path,
):
    run_dir.mkdir(parents=True, exist_ok=True)
    factories = [
        partial(
            make_env, url, task, opponent, loadout, mask,
            str(run_dir / f'monitor-{index}.csv'),
        )
        for index, url in enumerate(base_urls)
    ]
    if len(factories) == 1:
        return DummyVecEnv(factories)
    # spawn works on macOS and keeps each bridge client in its own process.
    return SubprocVecEnv(factories, start_method='spawn')
