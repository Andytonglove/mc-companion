#!/usr/bin/env python3
"""Live TCP inference server for Shared-Role-v1 (RecurrentEntityPointerPolicy).

Accepts newline-delimited JSON requests from ``tools/nvn-live-arena.mjs``:
  - ``{"cmd": "reset", "bots": ["ArenaA1", ...]}``
  - ``{"cmd": "act", "bots": {"ArenaA1": {"raw": [...40], "entities": [...], "selfYaw": 0.0}}, "chaseGuard": true}``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl" / "src"))

import numpy as np
import torch
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy
from mc_rl.nvn_target_env import build_nvn_obs


def load_policy(path: str) -> tuple[RecurrentEntityPointerPolicy, dict]:
    ck = torch.load(path, map_location="cpu")
    sg = int(ck.get("spatial_grid", 0))
    sc = int(ck.get("spatial_channels", 9)) if sg > 0 else 0
    model = RecurrentEntityPointerPolicy(
        hidden=int(ck.get("hidden", 128)),
        heads=4,
        obs_v2=bool(ck.get("obs_v2", True)),
        identity_size=int(ck.get("identity_size", 0)),
        a2_adapter=bool(ck.get("a2_adapter", False)),
        num_roles=int(ck.get("num_roles", 0)),
        self_equip_size=int(ck.get("self_equip_size", 0)),
        role_film=bool(ck.get("role_film", False)),
        spatial_grid=sg,
        spatial_channels=sc if sg > 0 else 9,
        spatial_nav_skip=bool(ck.get("spatial_nav_skip", False)),
    ).eval()
    model.load_state_dict(ck.get("state_dict", ck), strict=False)
    return model, ck


def nearest_living_enemy_dist(entities: list[dict]) -> float | None:
    dists = [
        float(e.get("distance", 99.0))
        for e in (entities or [])
        if bool(e.get("present", True)) and not bool(e.get("isAlly", False))
    ]
    return min(dists) if dists else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default=str(ROOT / "artifacts/nvn-solo-kite-v3/policy.pt"))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8940)
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--far-dist", type=float, default=4.5)
    args = p.parse_args()

    model, meta = load_policy(args.policy)
    obs_v2 = bool(meta.get("obs_v2", True))
    ego_centric = bool(meta.get("ego_centric", True))
    self_equip_size = int(meta.get("self_equip_size", 0))
    spatial_grid = int(meta.get("spatial_grid", 0))
    use_self_equip = self_equip_size > 0
    hiddens: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(
        f"LIVE POLICY READY {args.host}:{args.port} "
        f"policy={args.policy} obs_v2={obs_v2} ego={ego_centric} num_roles={model.num_roles} "
        f"self_equip={self_equip_size} spatial_grid={spatial_grid} "
        f"spatial_nav_skip={bool(meta.get('spatial_nav_skip', False))}",
        flush=True,
    )

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                rf = conn.makefile("r", encoding="utf-8")
                wf = conn.makefile("w", encoding="utf-8")
                for line in rf:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        req = json.loads(line)
                        cmd = req.get("cmd")
                        if cmd == "ping":
                            resp = {"ok": True}
                        elif cmd == "reset":
                            bots = req.get("bots")
                            if bots:
                                for b in bots:
                                    hiddens[b] = model.zero_hidden(1)
                            else:
                                hiddens.clear()
                            resp = {"ok": True}
                        elif cmd == "act":
                            bots_req = req.get("bots") or {}
                            chase_guard = bool(req.get("chaseGuard", True))
                            actions_out = {}
                            roles_out = {}
                            with torch.no_grad():
                                for key, payload in bots_req.items():
                                    raw = np.asarray(payload.get("raw", [0.0] * 40), dtype=np.float32)
                                    ents = payload.get("entities") or []
                                    yaw = float(payload.get("selfYaw", 0.0))
                                    se = payload.get("selfEquip") if use_self_equip else None
                                    if use_self_equip and se is None:
                                        se = [1.0, 0.6, 0.0, 1.0]
                                    obs = build_nvn_obs(
                                        raw, ents, self_yaw=yaw,
                                        obs_v2=obs_v2, ego_centric=ego_centric,
                                        self_equip=se,
                                        self_equip_size=self_equip_size if use_self_equip else None,
                                        terrain_grid=payload.get("terrainGrid") if spatial_grid > 0 else None,
                                        spatial_grid=spatial_grid,
                                    )
                                    h_in = hiddens.get(key)
                                    if h_in is None:
                                        h_in = model.zero_hidden(1)
                                    act, _, _, h_next = model.act(
                                        obs, max_entities=7, hidden=h_in,
                                        deterministic=args.deterministic,
                                    )
                                    hiddens[key] = h_next
                                    act_list = [int(x) for x in act.tolist()]
                                    # Drop shield when chasing a distant enemy (> far_dist)
                                    # so the bot sprints at full speed instead of 0.2x shield-walk.
                                    if chase_guard and act_list[4] == 1:
                                        d_min = nearest_living_enemy_dist(ents)
                                        if d_min is not None and d_min > args.far_dist:
                                            act_list[4] = 0
                                            act_list[6] = 1  # sprint to close distance
                                    actions_out[key] = act_list
                                    if model.last_role_probs is not None:
                                        roles_out[key] = [
                                            round(float(x), 3)
                                            for x in model.last_role_probs.reshape(-1).tolist()
                                        ]
                            resp = {"ok": True, "actions": actions_out, "roles": roles_out}
                        else:
                            resp = {"ok": False, "error": f"unknown cmd: {cmd}"}
                    except Exception as exc:
                        resp = {"ok": False, "error": str(exc)}
                    wf.write(json.dumps(resp) + "\n")
                    wf.flush()
    except KeyboardInterrupt:
        return 0
    finally:
        srv.close()


if __name__ == "__main__":
    raise SystemExit(main())
