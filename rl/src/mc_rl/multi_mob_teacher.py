"""Rule teacher for 1vK: choose lowest-health target, approach, attack, retarget.

The action's first element is a **slot index into the current entity list**
(1-based, 0 = no target), matching ``MultiMobEnv``.  Target ids from the bridge
are mapped back to slots, so the teacher stays correct even if the arena has
allies or other combat entities.
"""
from __future__ import annotations
import numpy as np

def teacher_action(env):
    """Return 10-head action: [target_slot_1based, 9 action heads]."""
    targets = list(getattr(env, 'last_targets', []) or [])
    entities = list(getattr(getattr(env, 'client', None), 'entities', []) or [])
    alive = [t for t in targets if float(t.get('health', 0)) > 0]
    if not alive:
        return np.asarray([0,0,0,3,1,0,0,0,0,0],dtype=np.int64)
    t = min(alive, key=lambda x: (float(x.get('health', 20)), x.get('index', 0)))
    entity_id = t.get('entityId')
    slot = 0
    for i, e in enumerate(entities):
        if entity_id is not None and e.get('id') == entity_id:
            slot = i + 1
            break
    if slot == 0:
        # Fallback: pick the nearest alive zombie slot.
        best = None
        for i, e in enumerate(entities):
            name = str(e.get('name', '')).lower()
            if 'zombie' not in name:
                continue
            dist = float(e.get('distance', 99.0))
            if best is None or dist < best[0]:
                best = (dist, i + 1, e)
        if best is None:
            return np.asarray([0,0,0,3,1,0,0,0,0,0],dtype=np.int64)
        _, slot, ent = best
    else:
        ent = next((e for e in entities if e.get('id') == entity_id), None)
    dist = float(ent.get('distance', 6.0)) if ent else 6.0
    a = [0,0,3,1,0,0,0,0,0]
    a[0] = 1 if dist > 2.4 else 0
    a[4] = 1 if dist <= 3.2 else 0
    return np.asarray([slot]+a,dtype=np.int64)
