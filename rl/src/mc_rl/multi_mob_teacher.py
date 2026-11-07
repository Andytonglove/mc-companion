"""Rule teacher for 1vK: choose lowest-health target, approach, attack, retarget."""
from __future__ import annotations
import numpy as np

def teacher_action(env):
    """Return 10-head action: [target_index_1based, 9 action heads]."""
    targets = list(getattr(env, 'last_targets', []) or [])
    # MultiMobEnv records info.targets from the bridge; fallback to client entities.
    if not targets:
        targets = [{'index': i, 'health': 20} for i in range(len(env.client.entities))]
    alive = [t for t in targets if float(t.get('health', 0)) > 0]
    if not alive:
        return np.asarray([0,0,0,3,1,0,0,0,0,0],dtype=np.int64)
    t = min(alive, key=lambda x: (float(x.get('health', 20)), x.get('index', 0)))
    idx = int(t.get('index', 0)) + 1
    # Bridge always lookAt()s the selected target; yawHead=3 keeps that aim.
    ent = None
    for e in env.client.entities:
        if e.get('id') == t.get('entityId'):
            ent = e; break
    if ent is None:
        zs = [e for e in env.client.entities if 'zombie' in str(e.get('name','')).lower()]
        ent = min(zs, key=lambda e: e.get('distance', 99)) if zs else None
    dist = float(ent.get('distance', 6.0)) if ent else 6.0
    a = [0,0,3,1,0,0,0,0,0]
    a[0] = 1 if dist > 2.4 else 0
    a[4] = 1 if dist <= 3.2 else 0
    return np.asarray([idx]+a,dtype=np.int64)
