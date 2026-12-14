"""Judge backends: a deterministic rule model and the open-source so1 model.

Both answer the same question shape: given a state and labelled criteria, return
a score per criterion.  The server normalises scores into the ``v1/systemone``
distribution, so a backend cannot violate the envelope.
"""

from __future__ import annotations

import threading
from typing import Any, Mapping

# Keyword groups reused from the planner's deterministic judge; they only power
# the test/fallback backend, never the calibrated model.
_KEYWORD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("follow", ("跟随", "跟着", "follow")),
    ("go_to_host", ("过来", "靠近", "come here")),
    ("inventory", ("背包", "库存", "inventory", "有什么")),
    ("give_item", ("给我", "交给", "give me")),
    ("drop_item", ("扔掉", "丢弃", "drop")),
    ("craft_item", ("合成", "制作", "craft", "做成")),
    ("place_block", ("放工作台", "放置工作台", "place")),
    ("attack_mob", ("攻击", "打", "杀", "kill")),
    ("equip_item", ("装备", "穿上", "equip")),
    ("mine_blocks", ("挖", "采矿", "mine", "dig")),
    ("build_shelter", ("建", "盖", "小屋", "房子", "build")),
    ("collect_blocks", ("采集", "收集", "collect")),
    ("pickup_items", ("拾取", "pickup")),
    ("other", ("不适用", "other", "不相关")),
)


def _group_for(text: str) -> str | None:
    lowered = text.lower()
    for name, words in _KEYWORD_GROUPS:
        if any(word.lower() in lowered for word in words):
            return name
    return None


class RuleBackend:
    """Deterministic keyword scorer: useful for tests and as a safe fallback."""

    name = "rule"

    def decide(self, state: str, instructions: str, criteria: Mapping[str, str]) -> dict[str, float]:
        context = f"{state}\n{instructions}".lower()
        scores: dict[str, float] = {}
        for label, description in criteria.items():
            group = _group_for(description) or _group_for(label)
            if group is None:
                scores[label] = 0.1
                continue
            words = dict(_KEYWORD_GROUPS)[group]
            hits = sum(1 for word in words if word.lower() in context)
            scores[label] = 1.0 + hits
        return scores

    def usage(self, state: str, instructions: str) -> dict[str, Any]:
        chars = len(state) + len(instructions)
        return {"prompt_tokens": max(1, chars // 4), "completion_tokens": 0}


def _resolve_torch_device(requested: str | None) -> str | None:
    if not requested:
        return None
    if requested.strip().lower() != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class So1Backend:
    """open-alternative-jev: typed decisions read from next-token logits.

    The model is loaded lazily so the server can start (and serve health) before
    a checkpoint is resident.  Raw probabilities are returned; temperature
    scaling is the caller's job (spec 9.1), so the server never pretends to be
    calibrated.
    """

    def __init__(self, model: str, *, device: str | None = None, mode: str = "separate") -> None:
        self.model = model
        self.device = _resolve_torch_device(device)
        self.mode = mode
        self._decider: Any = None
        self._choice_cls: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"so1:{self.model}"

    def _load(self) -> Any:
        with self._lock:
            if self._decider is None:
                from so1 import Choice, Decider  # type: ignore

                kwargs: dict[str, Any] = {"backend": "hf", "mode": self.mode}
                if self.device:
                    # so1's HF backend forwards this to ``from_pretrained``;
                    # ``device`` itself would land in the model constructor.
                    kwargs["device_map"] = self.device
                self._choice_cls = Choice
                self._decider = Decider.from_pretrained(self.model, **kwargs)
            return self._decider

    def decide(self, state: str, instructions: str, criteria: Mapping[str, str]) -> dict[str, float]:
        labels = list(criteria)
        if len(labels) < 2:
            return {labels[0]: 1.0}
        decider = self._load()
        options = [f"{index + 1}. {criteria[label]}" for index, label in enumerate(labels)]
        question = instructions or "Pick the label that best matches the situation."
        with self._lock:
            decisions = decider.decide(
                state=state, questions=[self._choice_cls(question, options)]
            )
        probabilities = list(getattr(decisions[0], "probabilities", []) or [])
        if len(probabilities) != len(labels):
            return {label: 1.0 for label in labels}
        scores = {}
        for position, label in enumerate(labels):
            value = float(probabilities[position])
            scores[label] = value if value >= 0 else 0.0
        return scores

    def usage(self, state: str, instructions: str) -> dict[str, Any]:
        chars = len(state) + len(instructions)
        return {"prompt_tokens": max(1, chars // 4), "completion_tokens": 0}


def make_backend(kind: str, *, model: str, device: str | None = None, mode: str = "separate") -> Any:
    if kind == "rule":
        return RuleBackend()
    if kind == "so1":
        return So1Backend(model, device=device, mode=mode)
    raise ValueError(f"unknown backend: {kind}")
