"""Opponent profiles and PFSP sampling for NvN training.

PFSP weight: (1 - win_rate + eps)^alpha, normalized over the pool.
A profile is a full reset configuration (team sizes, HP, B behavior/gear,
spawn distance), so the same class works for scripted and future learned
opponents.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import numpy as np


@dataclass(frozen=True)
class OpponentProfile:
    name: str
    a_size: int
    b_size: int
    b_hp: int
    b_behavior: str
    b_gear: str
    distance: float
    note: str = ""

    def options(self) -> dict:
        opts = {
            "sizes": {"A": self.a_size, "B": self.b_size},
            "bBehavior": self.b_behavior,
            "bGear": self.b_gear,
            "distance": self.distance,
        }
        if self.b_hp < 20:
            opts["healths"] = {f"B{i}": self.b_hp for i in range(1, self.b_size + 1)}
        return opts


# Standard pool: keep the distribution the general model already knows, add
# only teacher-valid hard profiles.  aggressive/iron/2.8 is excluded because
# the scripted teacher is 0/10 on it (invalid, not a training target).
STANDARD_POOL: tuple[OpponentProfile, ...] = (
    OpponentProfile("standard_1v2", 1, 2, 12, "standard", "default", 3.5,
                    "current 1v2 distribution"),
    OpponentProfile("hard_none_1v2", 1, 2, 12, "aggressive", "none", 3.5,
                    "aggressive but unarmored; teacher 10/10"),
    OpponentProfile("hard_leather_1v2", 1, 2, 12, "aggressive", "leather", 3.2,
                    "aggressive + leather; teacher 10/10"),
    OpponentProfile("standard_2v2", 2, 2, 20, "standard", "default", 3.5,
                    "ally + two enemies"),
)


class PFSPPool:
    def __init__(self, profiles=STANDARD_POOL, alpha: float = 1.0, eps: float = 0.05,
                 floor: float = 0.0):
        self.profiles = tuple(profiles)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.floor = float(floor)
        if not 0.0 <= self.floor < 1.0:
            raise ValueError("floor must be in [0, 1)")
        self.wins = {p.name: 0 for p in self.profiles}
        self.games = {p.name: 0 for p in self.profiles}

    def win_rate(self, name: str) -> float:
        n = self.games[name]
        return self.wins[name] / n if n else 0.0

    def probabilities(self) -> np.ndarray:
        w = np.array([(1.0 - self.win_rate(p.name) + self.eps) ** self.alpha for p in self.profiles], dtype=np.float64)
        w = np.maximum(w, 1e-6)
        p = w / w.sum()
        # Probability floor prevents a single weak profile from consuming the
        # whole batch and collapsing the policy.
        if self.floor > 0:
            p = np.maximum(p, self.floor)
            p = p / p.sum()
        return p

    def sample(self, rng: np.random.Generator) -> OpponentProfile:
        p = self.probabilities()
        idx = int(rng.choice(len(self.profiles), p=p))
        return self.profiles[idx]

    def update(self, profile: OpponentProfile, learner_won: bool) -> None:
        self.games[profile.name] += 1
        if learner_won:
            self.wins[profile.name] += 1

    def state(self) -> dict:
        return {"alpha": self.alpha, "eps": self.eps, "floor": self.floor,
                "profiles": [asdict(p) for p in self.profiles],
                "wins": self.wins, "games": self.games,
                "win_rate": {p.name: self.win_rate(p.name) for p in self.profiles},
                "probability": {p.name: float(q) for p, q in zip(self.profiles, self.probabilities())}}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.state(), f, indent=2)
