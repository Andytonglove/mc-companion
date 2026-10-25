"""Local typed-decision judge server (open-source JEV alternative).

Exposes the ``v1/systemone`` envelope documented in the reproduction spec
(section 9.1) so ``planner/src/mc_planner/jev_client.py`` can talk to a
self-hosted backend without any client change.
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
