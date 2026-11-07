"""Multi-entity observation contract for mc-rl-v3 (single action head + target slots)."""
from __future__ import annotations
import numpy as np

K_ENTITIES = 4
SLOT_FEATURES = [
    "present", "isPlayer", "isAlly",
    "typeZombie", "typeSkeleton", "typeCreeper", "typeOther",
    "distance", "dx", "dz", "dy",
    "vx", "vz", "vy", "height", "health",
]
SLOT_SIZE = len(SLOT_FEATURES)
SELF_FEATURES = ["health", "x", "z", "yaw_error", "attack_cooldown", "on_ground"]
SELF_SIZE = len(SELF_FEATURES)
TEAM_FEATURES = ["enemies", "allies", "target_present"]
TEAM_SIZE = len(TEAM_FEATURES)
MULTI_OBS_SIZE = SELF_SIZE + K_ENTITIES * SLOT_SIZE + TEAM_SIZE

def _clip(x): return float(np.clip(x, -1.0, 1.0))
def _type_flags(name: str):
    n=str(name).lower()
    return [1.0 if 'zombie' in n else 0.0, 1.0 if 'skeleton' in n else 0.0,
            1.0 if 'creeper' in n else 0.0, 1.0 if not any(k in n for k in ('zombie','skeleton','creeper')) else 0.0]

def slot_features(entity: dict, is_ally: bool = False) -> np.ndarray:
    d=float(entity.get('distance',16.0)); dx=float(entity.get('dx',0)); dz=float(entity.get('dz',0)); dy=float(entity.get('dy',0))
    h=entity.get('health'); known=1.0 if h is not None else 0.0
    return np.asarray([
        1.0, 1.0 if entity.get('isPlayer') else 0.0, 1.0 if is_ally else 0.0,
        *_type_flags(entity.get('name','')),
        _clip(d/16.0), _clip(dx/16.0), _clip(dz/16.0), _clip(dy/4.0),
        _clip(float(entity.get('vx',0))/0.6), _clip(float(entity.get('vz',0))/0.6), _clip(float(entity.get('vy',0))/0.6),
        _clip(float(entity.get('height',1.8))/3.0), _clip((float(h)/20.0) if h is not None else 0.0),
    ],dtype=np.float32)

def build_multi_obs(obs40, entities, *, max_entities=K_ENTITIES, self_pos=None, allies=()):
    o=np.asarray(obs40,dtype=np.float32)
    self_block=np.asarray([_clip(float(o[0]) if len(o)>0 else 0.0),_clip(float(o[5]) if len(o)>5 else 0.0),
                           _clip(float(o[6]) if len(o)>6 else 0.0),_clip(float(o[3]) if len(o)>3 else 0.0),
                           _clip(float(o[12]) if len(o)>12 else 0.0),_clip(float(o[8]) if len(o)>8 else 0.0)],dtype=np.float32)
    ents=list(entities or [])[:max_entities]
    slots=np.zeros((max_entities,SLOT_SIZE),dtype=np.float32)
    for i,e in enumerate(ents):
        slots[i]=slot_features(e,is_ally=e.get('name') in set(allies))
    team=np.asarray([len(ents),len(allies),1.0 if ents else 0.0],dtype=np.float32)
    return np.concatenate([self_block,slots.reshape(-1),team]).astype(np.float32)

def target_mask(entities, *, max_entities=K_ENTITIES):
    m=np.zeros(max_entities+1,dtype=np.int8);m[0]=1
    for i,e in enumerate(list(entities or [])[:max_entities]):m[i+1]=1
    return m


# Single shared action policy + explicit target selection head.
TARGET_NVEC = K_ENTITIES + 1
MULTI_ACTION_NVEC = (TARGET_NVEC, *__import__('mc_rl.env', fromlist=['ACTION_NVEC_COMBAT']).ACTION_NVEC_COMBAT)

def split_multi_action(action):
    a = list(np.asarray(action).reshape(-1).astype(int))
    return int(a[0]), np.asarray(a[1:], dtype=np.int64)


class EntityTracker:
    """Per-entity health/damage/kill tracking for multi-target rewards."""
    def __init__(self):
        self.last = {}
        self.seen = set()
    def update(self, entities):
        current = {}
        damages = {}
        kills = []
        for e in list(entities or []):
            eid = e.get('id')
            if eid is None:
                continue
            current[eid] = e
            h = e.get('health')
            prev_e = self.last.get(eid)
            prev = prev_e.get('health') if isinstance(prev_e, dict) else prev_e
            if isinstance(h, (int, float)) and isinstance(prev, (int, float)):
                d = max(0.0, float(prev) - float(h))
                if d > 0:
                    damages[eid] = d
            if eid in self.seen and h is not None and float(h) <= 0:
                kills.append(eid)
            self.seen.add(eid)
        gone = [eid for eid in self.seen if eid not in current and eid in self.last]
        self.last = current
        return damages, kills, gone
