"""MAPPO / independent CTDE components for the NvN multi-learner env."""
from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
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


def sequence_chunks(dones: Sequence[bool], seq_len: int = 16) -> list[list[int]]:
    """Split rollout indices into contiguous chunks that never cross episode ends.

    Used by recurrent PPO so each minibatch unrolls the LSTM forward through
    time (BPTT) from the chunk's initial hidden state instead of shuffling
    isolated transitions with stale detached hidden states.
    """
    n = len(dones)
    if n == 0:
        return []
    length = max(1, int(seq_len))
    chunks: list[list[int]] = []
    current: list[int] = []
    for idx in range(n):
        current.append(idx)
        if bool(dones[idx]) or len(current) >= length:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def build_multi_env_chunks(
    dones_per_env: Sequence[Sequence[bool]],
    seq_len: int = 16,
) -> list[list[int]]:
    """Build flattened contiguous chunks across ``M`` parallel environments.

    Flattens environment ``e`` at offset ``sum(len(dones_per_env[:e]))`` so
    no chunk ever crosses either an environment boundary or an episode end.
    """
    chunks: list[list[int]] = []
    offset = 0
    for dones in dones_per_env:
        for ch in sequence_chunks(dones, seq_len=seq_len):
            chunks.append([offset + i for i in ch])
        offset += len(dones)
    return chunks


def symmetric_agent_rewards(
    team_reward: float,
    dealt: dict[str, float] | None,
    taken: dict[str, float] | None,
    agents: Sequence[str] = ("A1", "A2"),
    *,
    won: bool = False,
    lost: bool = False,
    timeout: bool = False,
    draw_penalty: float = 0.0,
    alpha: float = 0.5,
    taken_coef: float = 0.6,
) -> list[float]:
    """Symmetric, non-leaking per-agent reward mixing team and individual credit.

    Replaces the asymmetric residual ``r2 = team_r - r1`` which accidentally
    credited A2 with A1's unattributed damage and step penalties.
    """
    dealt_map = dealt or {}
    taken_map = taken or {}
    shaped_team = float(team_reward)
    if timeout and not won and not lost:
        shaped_team -= float(draw_penalty)
    w = float(np.clip(alpha, 0.0, 1.0))
    tc = float(taken_coef)
    out: list[float] = []
    for agent in agents:
        indiv = float(dealt_map.get(agent, 0.0)) - tc * float(taken_map.get(agent, 0.0))
        out.append((1.0 - w) * shaped_team + w * indiv)
    return out


class OpponentPool:
    """Historical snapshot + scripted opponent pool with EMA-PFSP sampling.

    Pinned entries (such as the initial BC anchor and ``scripted:standard``)
    are never evicted when the pool reaches ``max_size``.  Win rates are
    tracked with an exponential moving average so PFSP reacts rapidly when
    performance against any opponent (including scripted bots) begins to dip.
    """

    def __init__(self, max_size: int = 12, ema_alpha: float = 0.15):
        self.max_size = max(2, int(max_size))
        self.ema_alpha = float(np.clip(ema_alpha, 0.01, 1.0))
        self._entries: list[dict] = []

    def __len__(self) -> int:
        return len(self._entries)

    def _evict_if_full(self) -> None:
        while len(self._entries) >= self.max_size:
            evict_idx = next(
                (i for i, e in enumerate(self._entries) if not e.get("pinned", False)),
                None,
            )
            if evict_idx is None:
                # Fallback: keep index 0, evict index 1 if everything is pinned.
                evict_idx = 1 if len(self._entries) > 1 else 0
            del self._entries[evict_idx]

    def add(
        self,
        a1_state: dict,
        a2_state: dict | None = None,
        *,
        label: str = "",
        pinned: bool | None = None,
        min_prob: float = 0.0,
    ) -> int:
        snap1 = {k: v.detach().cpu().clone() for k, v in a1_state.items()}
        snap2 = snap1 if a2_state is None else {k: v.detach().cpu().clone() for k, v in a2_state.items()}
        is_pinned = (len(self._entries) == 0) if pinned is None else bool(pinned)
        self._evict_if_full()
        self._entries.append({
            "kind": "policy",
            "a1": snap1,
            "a2": snap2,
            "behavior": None,
            "label": label,
            "pinned": is_pinned,
            "min_prob": float(max(0.0, min_prob)),
            "games": 0,
            "wins": 0.0,
            "ema_wr": 0.5,
        })
        return len(self._entries) - 1

    def add_scripted(
        self,
        behavior: str = "standard",
        *,
        label: str = "",
        pinned: bool = True,
        min_prob: float = 0.15,
    ) -> int:
        self._evict_if_full()
        self._entries.append({
            "kind": "scripted",
            "a1": None,
            "a2": None,
            "behavior": str(behavior),
            "label": label or f"scripted:{behavior}",
            "pinned": bool(pinned),
            "min_prob": float(max(0.0, min_prob)),
            "games": 0,
            "wins": 0.0,
            "ema_wr": 0.5,
        })
        return len(self._entries) - 1

    def pfsp_weights(self) -> np.ndarray:
        if not self._entries:
            return np.asarray([], dtype=np.float64)
        raw = np.asarray(
            [(1.0 - float(e["ema_wr"])) ** 2 + 0.1 for e in self._entries],
            dtype=np.float64,
        )
        probs = raw / raw.sum()
        floors = np.asarray([float(e.get("min_prob", 0.0)) for e in self._entries], dtype=np.float64)
        floor_sum = float(floors.sum())
        if floor_sum > 0.0:
            if floor_sum >= 1.0:
                probs = floors / floor_sum
            else:
                # Enforce per-entry minimum floor while preserving PFSP priority above the floor.
                remaining = 1.0 - floor_sum
                probs = floors + remaining * probs
        return probs / probs.sum()

    def sample_entry(self, rng: np.random.Generator | None = None) -> tuple[int, dict]:
        if not self._entries:
            raise RuntimeError("OpponentPool is empty")
        probs = self.pfsp_weights()
        idx = int(rng.choice(len(self._entries), p=probs)) if rng is not None else int(np.random.choice(len(self._entries), p=probs))
        entry = self._entries[idx]
        if entry["kind"] == "policy":
            return idx, {
                "kind": "policy",
                "label": entry["label"],
                "a1": copy.deepcopy(entry["a1"]),
                "a2": copy.deepcopy(entry["a2"]),
            }
        return idx, {
            "kind": "scripted",
            "label": entry["label"],
            "behavior": entry["behavior"],
        }

    def sample(self, rng: np.random.Generator | None = None) -> tuple[int, dict, dict]:
        """Backward-compatible sampler over policy entries."""
        idx, entry = self.sample_entry(rng)
        if entry["kind"] != "policy":
            policy_indices = [i for i, e in enumerate(self._entries) if e["kind"] == "policy"]
            if not policy_indices:
                raise RuntimeError("OpponentPool has no policy entries")
            probs = self.pfsp_weights()[policy_indices]
            probs = probs / probs.sum()
            pick = int(rng.choice(len(policy_indices), p=probs)) if rng is not None else int(np.random.choice(len(policy_indices), p=probs))
            idx = policy_indices[pick]
            e = self._entries[idx]
            return idx, copy.deepcopy(e["a1"]), copy.deepcopy(e["a2"])
        return idx, entry["a1"], entry["a2"]

    def record_result(self, idx: int, *, won: bool, draw: bool = False) -> None:
        if 0 <= idx < len(self._entries):
            outcome = 1.0 if won else (0.5 if draw else 0.0)
            entry = self._entries[idx]
            entry["games"] += 1
            entry["wins"] += outcome
            if entry["games"] == 1:
                entry["ema_wr"] = 0.5 * 0.5 + 0.5 * outcome
            else:
                entry["ema_wr"] = (1.0 - self.ema_alpha) * entry["ema_wr"] + self.ema_alpha * outcome

    def stats(self) -> list[dict]:
        probs = self.pfsp_weights()
        return [
            {
                "label": e["label"],
                "kind": e["kind"],
                "games": e["games"],
                "ema_wr": round(float(e["ema_wr"]), 3),
                "prob": round(float(probs[i]), 3),
            }
            for i, e in enumerate(self._entries)
        ]


def dual_gate_passes(
    std_wr: float,
    anchor_wr: float,
    *,
    std_min: float = 0.70,
    anchor_min: float = 0.50,
) -> bool:
    """True when a candidate passes both scripted-standard and anchor gates."""
    return float(std_wr) >= float(std_min) and float(anchor_wr) >= float(anchor_min)


def compute_gae(
    rewards: Sequence[float] | np.ndarray,
    values: Sequence[float] | np.ndarray,
    dones: Sequence[bool] | np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation (GAE-lambda) for one trajectory stream."""
    rew = np.asarray(rewards, dtype=np.float32)
    val = np.asarray(values, dtype=np.float32)
    adv = np.zeros_like(rew, dtype=np.float32)
    last = 0.0
    for t in reversed(range(len(rew))):
        next_value = 0.0 if dones[t] else (float(val[t + 1]) if t + 1 < len(val) else 0.0)
        nonterminal = 0.0 if dones[t] else 1.0
        delta = float(rew[t]) + gamma * next_value - float(val[t])
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + val[: len(adv)]
