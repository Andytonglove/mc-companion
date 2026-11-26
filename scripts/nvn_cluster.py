#!/usr/bin/env python3
"""Launch N isolated Minecraft RL shards (.server-rl2..5) + N nvn-bridge.mjs instances.

Prints ``CLUSTER READY <ports>`` once every server, RCON, and bridge TCP port
is accepting connections, then stays alive until SIGINT/SIGTERM and cleanly
terminates all child processes.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARDS = [
    {"dir": ".server-rl2", "mc_port": 25568, "rcon_port": 25577, "tcp_port": 8930, "arena_id": 4, "arena_x": 4000},
    {"dir": ".server-rl3", "mc_port": 25578, "rcon_port": 25587, "tcp_port": 8931, "arena_id": 4, "arena_x": 4000},
    {"dir": ".server-rl4", "mc_port": 25588, "rcon_port": 25597, "tcp_port": 8932, "arena_id": 4, "arena_x": 4000},
    {"dir": ".server-rl5", "mc_port": 25598, "rcon_port": 25607, "tcp_port": 8933, "arena_id": 4, "arena_x": 4000},
]


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_ports(ports: list[int], timeout: float = 120.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if all(port_open(p) for p in ports):
            return True
        time.sleep(0.5)
    return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=4, choices=[1, 2, 3, 4])
    p.add_argument("--log-dir", default="rl/runs/nvn-ego/cluster-logs")
    a = p.parse_args()

    selected = SHARDS[: a.shards]
    log_dir = ROOT / a.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    procs: list[subprocess.Popen] = []
    files = []

    def shutdown(*_args):
        for proc in reversed(procs):
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.time() + 10.0
        for proc in reversed(procs):
            rem = max(0.2, deadline - time.time())
            try:
                proc.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
        for f in files:
            try:
                f.close()
            except OSError:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        # 1. Start all Minecraft servers in parallel
        for i, sh in enumerate(selected):
            lf = open(log_dir / f"server-{i}.log", "w")
            files.append(lf)
            env = {**os.environ, "MC_RL_SERVER_DIR": sh["dir"]}
            proc = subprocess.Popen(
                ["node", "tools/start-rl-server.mjs"],
                cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
            )
            procs.append(proc)

        mc_and_rcon = [p for sh in selected for p in (sh["mc_port"], sh["rcon_port"])]
        if not wait_ports(mc_and_rcon, timeout=120.0):
            print("CLUSTER ERROR: servers did not open ports in time", flush=True)
            shutdown()

        # 2. Start all nvn-bridge instances in parallel
        for i, sh in enumerate(selected):
            lf = open(log_dir / f"bridge-{i}.log", "w")
            files.append(lf)
            env = {
                **os.environ,
                "NVN_SERVER_PORT": str(sh["mc_port"]),
                "NVN_RCON_PORT": str(sh["rcon_port"]),
                "NVN_RCON_PASSWORD_PATH": f"{sh['dir']}/server.properties",
                "NVN_TCP_PORT": str(sh["tcp_port"]),
                "NVN_ARENA_ID": str(sh["arena_id"]),
                "NVN_ARENA_X": str(sh["arena_x"]),
            }
            proc = subprocess.Popen(
                ["node", "tools/nvn-bridge.mjs"],
                cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
            )
            procs.append(proc)

        tcp_ports = [sh["tcp_port"] for sh in selected]
        if not wait_ports(tcp_ports, timeout=90.0):
            print("CLUSTER ERROR: bridges did not open ports in time", flush=True)
            shutdown()

        print(f"CLUSTER READY {','.join(map(str, tcp_ports))}", flush=True)
        while True:
            for proc in procs:
                if proc.poll() is not None:
                    print(f"CLUSTER CHILD EXITED pid={proc.pid} code={proc.returncode}", flush=True)
                    shutdown()
            time.sleep(2.0)
    finally:
        shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
