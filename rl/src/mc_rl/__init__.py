"""Isolated reinforcement-learning package for mc-companion.

The public surface is intentionally small:

* :class:`mc_rl.env.MinecraftEnv` -- Gymnasium client for the Node bridge.
* :mod:`mc_rl.artifacts` -- atomic run-directory and artifact IO.
* :mod:`mc_rl.train` -- PPO training CLI.
* :mod:`mc_rl.imitation` -- scripted teacher collection and offline BC CLI.
* :mod:`mc_rl.evaluate` -- independent evaluation CLI.
* :mod:`mc_rl.smoke` -- diagnostics-only smoke CLI.

Nothing in this package starts, stops, or reconfigures the Minecraft server.
``MinecraftEnv.close()`` best-effort releases the bridge HTTP owner; it never
stops the Java server or the Node process.
"""

from __future__ import annotations

__all__ = [
    "ACTION_NVEC",
    "FEATURE_NAMES",
    "OBSERVATION_SIZE",
    "PROTOCOL_VERSION",
    "MinecraftEnv",
]

from .env import ACTION_NVEC, FEATURE_NAMES, OBSERVATION_SIZE, PROTOCOL_VERSION, MinecraftEnv

__version__ = "0.1.0"
