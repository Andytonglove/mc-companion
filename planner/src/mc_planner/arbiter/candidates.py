"""Node-bound candidates for the optional judge.

Candidates always come from the executor with real bound parameters; the judge
may only choose one (or ``other``), never edit params, invent a skill or assign
priority.  ``other`` is always appended even when the bridge sends candidates
without it, matching spec 9.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

OTHER = "other"


@dataclass(frozen=True)
class Candidate:
    label: str
    skill_id: str
    params: Mapping[str, Any] = field(default_factory=dict)
    title: str = ""
    risk: str = "normal"
    source: str = "node"
    reasons: tuple[str, ...] = ()

    @property
    def high_risk(self) -> bool:
        return self.risk == "high"

    def criteria(self) -> str:
        if self.skill_id == OTHER:
            return "不适用（没有已绑定的动作能完成请求）"
        pieces = [self.skill_id]
        if self.params:
            rendered = ", ".join(f"{key}={value}" for key, value in sorted(self.params.items()))
            pieces.append(rendered)
        if self.title:
            pieces.insert(0, self.title)
        return " / ".join(pieces)

    def to_state(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "skillId": self.skill_id,
            "params": dict(self.params),
            "title": self.title,
            "risk": self.risk,
        }


@dataclass
class CandidateSet:
    candidates: list[Candidate] = field(default_factory=list)
    diagnoses: list[dict[str, Any]] = field(default_factory=list)
    source: str = "node"

    def __post_init__(self) -> None:
        self._ensure_other()

    def _ensure_other(self) -> None:
        if not any(candidate.skill_id == OTHER for candidate in self.candidates):
            self.candidates.append(
                Candidate(
                    label=OTHER,
                    skill_id=OTHER,
                    params={},
                    title="以上都不适用",
                    source="synthetic",
                )
            )

    @property
    def labels(self) -> list[str]:
        return [candidate.label for candidate in self.candidates]

    @property
    def choices(self) -> list[str]:
        return self.labels

    def get(self, label: str) -> Candidate | None:
        for candidate in self.candidates:
            if candidate.label == label:
                return candidate
        return None

    def criteria_map(self) -> dict[str, str]:
        return {candidate.label: candidate.criteria() for candidate in self.candidates}

    def summary(self) -> str:
        lines = []
        for candidate in self.candidates:
            lines.append(f"- {candidate.label}: {candidate.criteria()}")
        return "\n".join(lines)


def _candidate_from_wire(item: Mapping[str, Any], index: int) -> Candidate:
    skill_id = item.get("skillId") or item.get("skill_id") or item.get("id")
    if not isinstance(skill_id, str) or not skill_id:
        skill_id = f"unknown_{index}"
    params = item.get("params")
    if not isinstance(params, Mapping):
        bindings = item.get("bindings")
        params = bindings if isinstance(bindings, Mapping) else {}
    title = item.get("title") if isinstance(item.get("title"), str) else ""
    risk = item.get("risk") if item.get("risk") in ("normal", "high") else "normal"
    reasons = item.get("reasons")
    if not isinstance(reasons, list):
        reasons = []
    source = item.get("source") if isinstance(item.get("source"), str) else "node"
    label = item.get("label") if isinstance(item.get("label"), str) else skill_id
    return Candidate(
        label=label,
        skill_id=skill_id,
        params=dict(params),
        title=title,
        risk=risk,
        source=source,
        reasons=tuple(str(reason) for reason in reasons),
    )


def parse_candidates(payload: Any, *, high_risk_skills: Iterable[str] = ()) -> CandidateSet:
    """Parse ``GET|POST /candidates`` responses tolerantly.

    The executor currently returns ``{candidates: [...], diagnoses: [...]}``.
    A bare array is accepted as well.  Duplicate labels get a stable suffix so
    a judge distribution can still address them uniquely.
    """
    high_risk = {skill.strip() for skill in high_risk_skills if isinstance(skill, str)}
    raw_items: Sequence[Any] = []
    diagnoses: list[dict[str, Any]] = []
    if isinstance(payload, Mapping):
        for key in ("candidates", "items", "bound", "actions"):
            value = payload.get(key)
            if isinstance(value, list):
                raw_items = value
                break
        raw_diag = payload.get("diagnoses")
        if isinstance(raw_diag, list):
            diagnoses = [dict(item) for item in raw_diag if isinstance(item, Mapping)]
    elif isinstance(payload, list):
        raw_items = payload
    candidates: list[Candidate] = []
    used: dict[str, int] = {}
    for index, item in enumerate(raw_items):
        if not isinstance(item, Mapping):
            continue
        candidate = _candidate_from_wire(item, index)
        if candidate.skill_id in high_risk:
            candidate = Candidate(
                label=candidate.label,
                skill_id=candidate.skill_id,
                params=candidate.params,
                title=candidate.title,
                risk="high",
                source=candidate.source,
                reasons=candidate.reasons,
            )
        count = used.get(candidate.label, 0)
        used[candidate.label] = count + 1
        if count:
            candidate = Candidate(
                label=f"{candidate.label}#{count + 1}",
                skill_id=candidate.skill_id,
                params=candidate.params,
                title=candidate.title,
                risk=candidate.risk,
                source=candidate.source,
                reasons=candidate.reasons,
            )
        candidates.append(candidate)
    return CandidateSet(candidates=candidates, diagnoses=diagnoses)


__all__ = ["Candidate", "CandidateSet", "parse_candidates", "OTHER"]
