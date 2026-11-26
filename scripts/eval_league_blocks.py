#!/usr/bin/env python3
"""Evaluate independent league policies in 5-game blocks, restarting the bridge."""
from __future__ import annotations
import argparse, json, os, socket, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A1 = str(ROOT / "rl/runs/nvn-general-pointer/obs-v2/ctde-kl-1k/a1.pt")
A2 = str(ROOT / "rl/runs/nvn-general-pointer/obs-v2/ctde-kl-1k/a2.pt")
B = str(ROOT / "artifacts/nvn-b1/b1-adapter.pt")
PYTHON = str(ROOT / "rl/.venv/bin/python")


def wait_port(port, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a1", default=A1)
    p.add_argument("--a2", default=A2)
    p.add_argument("--b", default=B)
    p.add_argument("--blocks", type=int, default=2)
    p.add_argument("--episodes-per-block", type=int, default=5)
    p.add_argument("--seed", type=int, default=995000)
    p.add_argument("--ego-centric", action="store_true")
    p.add_argument("--out", default="rl/runs/nvn-general-pointer/obs-v2/ctde-kl-1k/blocks.json")
    a = p.parse_args()
    out_path = ROOT / a.out
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(out_dir / "server.log", "w")
    server = subprocess.Popen(["node", "tools/start-rl-server.mjs"], cwd=ROOT,
                              env={**os.environ, "MC_RL_SERVER_DIR": ".server-rl2"},
                              stdout=server_log, stderr=subprocess.STDOUT)
    try:
        if not wait_port(25568, 90):
            raise SystemExit("server did not start")
        total = {"wins": 0, "losses": 0, "draws": 0}; blocks = []
        for block in range(a.blocks):
            bridge_log = open(out_dir / f"bridge-block-{block}.log", "w")
            bridge = subprocess.Popen(["node", "tools/nvn-bridge.mjs"], cwd=ROOT, env={
                **os.environ, "NVN_SERVER_PORT": "25568", "NVN_RCON_PORT": "25577",
                "NVN_RCON_PASSWORD_PATH": ".server-rl2/server.properties", "NVN_TCP_PORT": "8930",
                "NVN_ARENA_ID": "4", "NVN_ARENA_X": "4000",
            }, stdout=bridge_log, stderr=subprocess.STDOUT)
            try:
                if not wait_port(8930, 60):
                    raise SystemExit(f"bridge did not start for block {block}")
                time.sleep(3)
                block_out = out_dir / f"block-{block}.json"
                cmd = [PYTHON, "-B", "-m", "mc_rl.eval_league_independent",
                       "--a1", a.a1, "--a2", a.a2, "--b", a.b, "--port", "8930",
                       "--episodes", str(a.episodes_per_block),
                       "--seed", str(a.seed + block * a.episodes_per_block),
                       "--out", str(block_out)]
                if a.ego_centric:
                    cmd.append("--ego-centric")
                subprocess.run(cmd, cwd=ROOT / "rl", check=True)
                r = json.loads(block_out.read_text()); blocks.append(r)
                for k in total: total[k] += r[k]
            finally:
                bridge.terminate()
                bridge.wait(timeout=10)
                bridge_log.close()
        result = {"blocks": blocks, "total": total}
        out_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
    finally:
        server.terminate(); server.wait(timeout=10)
        server_log.close()


if __name__ == "__main__":
    main()
