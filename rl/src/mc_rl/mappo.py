"""Minimal MAPPO components for the NvN dual-learner env."""
from __future__ import annotations
import torch
from torch import nn

TEAM_STATS = 5


class CentralizedCritic(nn.Module):
    """V(o1, o2, team_stats): training-only centralized critic."""

    def __init__(self, obs_dim: int = 717, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim * 2 + TEAM_STATS, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, o1, o2, team_stats):
        return self.net(torch.cat([o1, o2, team_stats], dim=-1))


def team_stats_from_info(info: dict) -> list[float]:
    hp = info.get("teamHPTotal", {}) or {}
    dead = info.get("dead", {}) or {}
    a_hp = float(hp.get("A", 0.0)); b_hp = float(hp.get("B", 0.0))
    a_alive = sum(1 for key, value in dead.items() if str(key).startswith("A") and not value)
    b_alive = sum(1 for key, value in dead.items() if str(key).startswith("B") and not value)
    step = float(info.get("step", 0)); max_steps = float(info.get("maxSteps", 240) or 240)
    return [a_hp / 80.0, b_hp / 80.0, a_alive / 2.0, b_alive / 2.0, min(1.0, step / max_steps)]
