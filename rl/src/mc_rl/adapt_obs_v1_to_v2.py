"""Warm-start a 717-d obs-v2 pointer from a 577-d v1 checkpoint.

Only the first entity projection changes shape (81 -> 101). The extra 20
columns (equipment 12 + special 8) are zero-initialized, so the adapted
policy is exactly the old policy while those blocks are zero.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import torch

from mc_rl.entity_pointer import RecurrentEntityPointerPolicy


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    ckpt = torch.load(a.init, map_location="cpu")
    state = dict(ckpt.get("state_dict", ckpt))
    key = "encoder.entity_proj.0.weight"
    if key not in state:
        raise SystemExit(f"missing {key}")
    w = state[key]
    if w.shape[1] == 101:
        print("already v2")
    elif w.shape[1] == 81:
        pad = torch.zeros(w.shape[0], 20, dtype=w.dtype)
        state[key] = torch.cat([w, pad], dim=1)
    else:
        raise SystemExit(f"unexpected input width {w.shape[1]}")
    model = RecurrentEntityPointerPolicy(hidden=int(ckpt.get("hidden", 128)), heads=4, obs_v2=True)
    model.load_state_dict(state)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": int(ckpt.get("hidden", 128)),
                "obs_v2": True}, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
