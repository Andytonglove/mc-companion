"""Coordinator internals for the mc-companion planner.

``service``      the Coordinator loop (connect, claim, plan, monitor, feedback)
``checkpoint``   version-1 checkpoint with a same-process writer lock
``plans``        plan payload/phase/receipt helpers
``budget``       rolling budget ledger, prices and the shared limiter
``judge``        optional judge adapters and escalation policy
``candidates``   Node-bound candidate parsing (the judge never edits params)
``gate``         single structured gate verdict primitives
``gates``        the offline P3 gate suite (NOT EVIDENCED by default)
``state_summary`` ~2000-token observation summary for prompts
``runner``       one-command planning workflow (judge -> L3 -> coverage)
``replay``       deterministic stub/replay planners for tests and offline runs
"""

from __future__ import annotations

__all__ = [
    "service",
    "checkpoint",
    "plans",
    "budget",
    "judge",
    "candidates",
    "gate",
    "gates",
    "state_summary",
    "runner",
    "replay",
]
