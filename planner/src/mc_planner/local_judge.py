"""Offline judge implementations: dry-run and a deterministic keyword rule.

Neither implementation can execute an action; they only choose a label among
Node-bound candidates (always including ``other``).  The rule judge is useful
for offline gate experiments and tests, never as a calibrated probability
model - ``calibrated`` is always ``False``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .arbiter.candidates import OTHER, CandidateSet

_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("follow", ("跟随", "跟着", "follow")),
    ("go_to_host", ("过来", "靠近", "come here")),
    ("inventory", ("背包", "库存", "inventory", "有什么")),
    ("give_item", ("给我", "交给", "give me")),
    ("drop_item", ("扔掉", "丢弃", "drop")),
    ("craft_item", ("合成", "制作", "craft", "做一把", "做一个")),
    ("place_block", ("放工作台", "放置工作台", "place")),
    ("attack_mob", ("攻击", "打", "杀", "attack", "kill")),
    ("equip_item", ("装备", "穿上", "equip", "wear")),
    ("mine_blocks", ("挖", "采矿", "mine", "dig")),
    ("build_shelter", ("建", "盖", "小屋", "房子", "build", "hut")),
    ("collect_blocks", ("采集", "收集", "collect", "gather")),
    ("pickup_items", ("拾取", "pickup")),
)


@dataclass
class LocalJudgeVerdict:
    choice: str
    confidence: float
    probabilities: dict[str, float]
    source: str
    calibrated: bool
    reason: str = ""

    def score(self) -> float:
        return self.confidence


class DryRunJudge:
    """No network, no auto: the spec's safe default when nothing is configured."""

    source = "dry_run"

    def decide(self, candidates: CandidateSet, state_text: str = "") -> LocalJudgeVerdict:
        return LocalJudgeVerdict(
            choice=OTHER,
            confidence=0.0,
            probabilities={"other": 1.0},
            source=self.source,
            calibrated=False,
            reason="judge is not configured (dry run); escalating to L3",
        )


class LocalJudge:
    """Keyword heuristic over the candidate labels and the state text."""

    source = "rule"

    def decide(self, candidates: CandidateSet, state_text: str = "") -> LocalJudgeVerdict:
        labels = candidates.labels
        text = (state_text or "").lower()
        best_label = OTHER
        best_score = 0
        for candidate in candidates.candidates:
            if candidate.skill_id == OTHER:
                continue
            score = 0
            haystack = f"{candidate.skill_id} {candidate.title} {candidate.criteria()}".lower()
            for skill_id, words in _KEYWORDS:
                if skill_id != candidate.skill_id:
                    continue
                for word in words:
                    if word.lower() in text:
                        score += 2
                    if word.lower() in haystack:
                        score += 1
            if score > best_score:
                best_score = score
                best_label = candidate.label
        if best_score == 0:
            return LocalJudgeVerdict(
                choice=OTHER,
                confidence=0.0,
                probabilities={"other": 1.0},
                source=self.source,
                calibrated=False,
                reason="no rule matched; escalate to L3",
            )
        confidence = min(0.9, 0.55 + 0.1 * best_score)
        others = [label for label in labels if label != best_label]
        remaining = max(0.0, 1.0 - confidence)
        probabilities = {best_label: confidence}
        if others:
            share = remaining / len(others)
            for label in others:
                probabilities[label] = share
        return LocalJudgeVerdict(
            choice=best_label,
            confidence=confidence,
            probabilities=probabilities,
            source=self.source,
            calibrated=False,
            reason=f"keyword rule matched {best_score} marker(s)",
        )


__all__ = ["LocalJudgeVerdict", "DryRunJudge", "LocalJudge"]
