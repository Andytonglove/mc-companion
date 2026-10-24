"""Single structured gate verdicts.

Gate results are deliberately three-valued: ``PASS``, ``FAIL`` and
``NOT EVIDENCED``.  Missing evidence must never be reported as a pass, which is
the distinction spec 9.2 draws between "offline gates exist" and "the quality
bar was met".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from ..protocol import is_number

PASS = "PASS"
FAIL = "FAIL"
NOT_EVIDENCED = "NOT EVIDENCED"

_OPERATORS = {
    ">=": lambda value, threshold: value >= threshold,
    "<=": lambda value, threshold: value <= threshold,
    "==": lambda value, threshold: value == threshold,
    ">": lambda value, threshold: value > threshold,
    "<": lambda value, threshold: value < threshold,
}
_OP_TEXT = {
    ">=": ">=",
    "<=": "<=",
    "==": "==",
    ">": ">",
    "<": "<",
}


@dataclass(frozen=True)
class GateVerdict:
    name: str
    status: str
    value: Any = None
    threshold: Any = None
    comparison: str | None = None
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.status == PASS

    @property
    def evidenced(self) -> bool:
        return self.status != NOT_EVIDENCED

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "value": self.value,
            "threshold": self.threshold,
            "comparison": self.comparison,
            "detail": self.detail,
        }


def not_evidenced(name: str, detail: str = "no evidence collected") -> GateVerdict:
    return GateVerdict(name=name, status=NOT_EVIDENCED, detail=detail)


def verdict(
    name: str,
    *,
    value: Any,
    threshold: Any,
    op: str = ">=",
    detail: str = "",
) -> GateVerdict:
    """Compare ``value`` against ``threshold``; missing values are not evidence."""
    if op not in _OPERATORS:
        raise ValueError(f"unsupported gate operator: {op}")
    if not is_number(value) or not is_number(threshold):
        return not_evidenced(name, detail or "metric is missing or non-finite")
    passed = _OPERATORS[op](value, threshold)
    return GateVerdict(
        name=name,
        status=PASS if passed else FAIL,
        value=value,
        threshold=threshold,
        comparison=f"{_OP_TEXT[op]} {threshold}",
        detail=detail,
    )


def at_least(name: str, value: Any, threshold: float, detail: str = "") -> GateVerdict:
    return verdict(name, value=value, threshold=threshold, op=">=", detail=detail)


def at_most(name: str, value: Any, threshold: float, detail: str = "") -> GateVerdict:
    return verdict(name, value=value, threshold=threshold, op="<=", detail=detail)


def equals(name: str, value: Any, threshold: Any, detail: str = "") -> GateVerdict:
    return verdict(name, value=value, threshold=threshold, op="==", detail=detail)


def nearest_rank_p95(values: Sequence[float] | None) -> float | None:
    """Nearest-rank 95th percentile; slow samples are never dropped."""
    if not values:
        return None
    samples = sorted(float(value) for value in values if is_number(value))
    if not samples:
        return None
    rank = max(1, math.ceil(0.95 * len(samples)))
    return samples[rank - 1]


@dataclass
class GateReport:
    verdicts: list[GateVerdict] = field(default_factory=list)

    def add(self, item: GateVerdict) -> None:
        self.verdicts.append(item)

    @property
    def failed(self) -> list[GateVerdict]:
        return [item for item in self.verdicts if item.status == FAIL]

    @property
    def missing(self) -> list[GateVerdict]:
        return [item for item in self.verdicts if item.status == NOT_EVIDENCED]

    @property
    def passed(self) -> bool:
        """True only when every gate has evidence and passes."""
        return bool(self.verdicts) and all(item.status == PASS for item in self.verdicts)

    @property
    def status(self) -> str:
        if not self.verdicts:
            return NOT_EVIDENCED
        if any(item.status == FAIL for item in self.verdicts):
            return FAIL
        if any(item.status == NOT_EVIDENCED for item in self.verdicts):
            return NOT_EVIDENCED
        return PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "verdicts": [item.to_dict() for item in self.verdicts],
        }

    def summary(self) -> str:
        """Plain-text summary that never upgrades NOT EVIDENCED to a pass."""
        lines = [f"P3 gates: {self.status} (passed={self.passed})"]
        for item in self.verdicts:
            lines.append(f"- {item.name}: {item.status} {item.detail}".rstrip())
        return "\n".join(lines)


__all__ = [
    "PASS",
    "FAIL",
    "NOT_EVIDENCED",
    "GateVerdict",
    "GateReport",
    "verdict",
    "at_least",
    "at_most",
    "equals",
    "not_evidenced",
    "nearest_rank_p95",
]
