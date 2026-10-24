"""Allow-listed parameter normalisation.

This is intentionally *not* a repair pass.  Section 8.3 of the specification
only permits two transformations before the Python pre-check and the Node
validator run:

1. strip a leading ``minecraft:`` namespace from a ``block`` parameter, and
2. turn integer strings into integers for ``count``/``radius``/``distance``/
   ``durationMs``/``seconds``/``range``.

Items, tools and weapons are never coerced: a model that emits ``"tool": 123``
must be rejected rather than silently fixed.  Unknown parameter names are kept
so that the schema check can reject them.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

_INT_KEYS = frozenset(
    {"count", "radius", "distance", "durationMs", "seconds", "range"}
)
_INT_RE = re.compile(r"^[+-]?\d+$")
_NAMESPACE = "minecraft:"


def normalize_block(value: Any) -> Any:
    """Strip a single ``minecraft:`` prefix from a bare block name.

    Namespaced non-vanilla ids (``mod:block``) are left untouched; the schema
    layer only accepts bare ids, so they are rejected later instead of being
    rewritten into something the executor never registered.
    """
    if isinstance(value, str) and value.startswith(_NAMESPACE):
        return value[len(_NAMESPACE) :]
    return value


def normalize_int_string(value: Any) -> Any:
    """Convert an integer string to ``int`` (``"12"`` -> ``12``); else no-op."""
    if isinstance(value, str) and _INT_RE.match(value):
        return int(value, 10)
    return value


def normalize_params(params: Mapping[str, Any] | Any) -> Any:
    """Return a normalised deep copy of a step's parameters.

    The input must be a mapping; anything else is returned unchanged so the
    caller's validator can produce the actual error.  Nested objects are copied
    verbatim (only top-level fields are normalised, mirroring the Node side,
    which normalises the bound parameter object).
    """
    if not isinstance(params, Mapping):
        return params
    out: dict[str, Any] = {}
    for key, value in params.items():
        if key == "block":
            out[key] = normalize_block(value)
        elif key in _INT_KEYS:
            out[key] = normalize_int_string(value)
        elif isinstance(value, Mapping):
            out[key] = {str(k): v for k, v in value.items()}
        elif isinstance(value, list):
            out[key] = list(value)
        else:
            out[key] = value
    return out


def normalize_step(step: Mapping[str, Any] | Any) -> Any:
    """Normalise one plan step (``skillId`` + ``params``) without fixing types."""
    if not isinstance(step, Mapping):
        return step
    out = dict(step)
    params = out.get("params")
    if params is not None:
        out["params"] = normalize_params(params)
    return out


__all__ = [
    "normalize_block",
    "normalize_int_string",
    "normalize_params",
    "normalize_step",
]
