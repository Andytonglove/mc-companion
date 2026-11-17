"""Gated curriculum specification for NvN combat.

The curriculum changes one difficulty dimension at a time and only promotes
when the current stage clears its evaluation gate.  Stages are declarative so
the runner, tests, and docs share one source of truth.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable


@dataclass(frozen=True)
class Stage:
    name: str
    a_size: int
    b_size: int
    b_hp: int = 20
    a_hp: int = 20
    steps: int = 2048
    lr: float = 3e-5
    eval_episodes: int = 20
    min_win_rate: float = 0.8
    max_retries: int = 2
    b_behavior: str = "standard"  # reserved for bridge behavior curriculum
    note: str = ""

    def ppo_args(self, init: str, out: str, steps: int | None = None,
                 eval_episodes: int | None = None) -> list[str]:
        args = [
            "--recurrent", "--nvn",
            "--a-size", str(self.a_size),
            "--b-size", str(self.b_size),
            "--b-hp", str(self.b_hp),
            "--max-entities", "7",
            "--init", init,
            "--steps", str(steps or self.steps),
            "--lr", str(self.lr),
            "--out", out,
            "--eval-episodes", str(eval_episodes or self.eval_episodes),
        ]
        return args


def should_promote(wins: int, episodes: int, min_win_rate: float) -> bool:
    if episodes <= 0:
        return False
    return wins / episodes >= min_win_rate


def stage_by_name(name: str, stages: Iterable[Stage]) -> Stage:
    for stage in stages:
        if stage.name == name:
            return stage
    raise KeyError(f"unknown stage: {name}")


# Order matters: easy scenarios first, then 1v2 HP ladder.
DEFAULT_1V2_STAGES: tuple[Stage, ...] = (
    Stage("1v1", a_size=1, b_size=1, b_hp=20, eval_episodes=20, min_win_rate=0.80,
          note="warm-up: single enemy, full HP"),
    Stage("2v2", a_size=2, b_size=2, b_hp=20, eval_episodes=20, min_win_rate=0.80,
          note="add ally; coordination"),
    Stage("1v2_b8", a_size=1, b_size=2, b_hp=8, eval_episodes=20, min_win_rate=0.90,
          note="1v2 easiest HP"),
    Stage("1v2_b10", a_size=1, b_size=2, b_hp=10, eval_episodes=20, min_win_rate=0.80,
          note="1v2 HP step"),
    Stage("1v2_b11", a_size=1, b_size=2, b_hp=11, eval_episodes=20, min_win_rate=0.60,
          note="1v2 hard bridge"),
    Stage("1v2_b12", a_size=1, b_size=2, b_hp=12, eval_episodes=50, min_win_rate=0.40,
          note="target: current 1v2 gate"),
    Stage("2v3_b12", a_size=2, b_size=3, b_hp=12, eval_episodes=20, min_win_rate=0.80,
          note="optional: larger team"),
)


def stage_table(stages: Iterable[Stage] = DEFAULT_1V2_STAGES) -> str:
    rows = ["| stage | team | B HP | eval | gate |", "|---|---|---:|---:|---:|"]
    for s in stages:
        rows.append(f"| {s.name} | {s.a_size}v{s.b_size} | {s.b_hp} | {s.eval_episodes} | {s.min_win_rate:.0%} |")
    return "\n".join(rows)
