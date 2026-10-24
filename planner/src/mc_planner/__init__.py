"""mc_planner - reliable Python coordinator for the mc-companion Minecraft bot.

The package is deliberately split around one rule: the model proposes, the
Node executor disposes.  Nothing in here executes a body action directly; the
only side channels are the loopback HTTP bridge (``bridge.client``) and the
OpenAI-compatible model HTTP API (``model_client``).

Modules
-------
``protocol``      wire types, stable identities, skill catalogue, validation
``normalize``     the small, allow-listed parameter normalisation
``goals``         finite original-goal templates, coverage and post-done proof
``planner``       LLM prompt construction and strict plan parsing
``model_client``  OpenAI-compatible transport with the retry/deadline policy
``dialogue``      read-only local replies and 180-char chat
``local_judge``   offline rule judge / dry-run judge
``jev_client``    typed judge transport (choice/score/noul envelope)
``verify_model``  real model smoke check with no game actions
``bridge``        loopback bridge HTTP client
``arbiter``       coordinator internals: checkpoint, budget, plans, judge,
                  candidates, gates, state summary, runner, replay
``daemon``        ``python -B -m mc_planner.daemon`` entry point
"""

from __future__ import annotations

__all__ = ["__version__", "SCHEMA_VERSION"]

__version__ = "0.1.0"

#: Bridge protocol version carried by every plan/status message.
SCHEMA_VERSION = "1"
