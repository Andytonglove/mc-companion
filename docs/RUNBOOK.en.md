# mc-companion Runbook

> **Language / 语言**: [简体中文](RUNBOOK.md) · **English**

This runbook explains how to install, configure, and run `mc-companion` from scratch: the **full 5-service bilingual companion stack**, **multi-version Minecraft (`1.21.6` – `26.1`)**, **3-service combat-only mode**, **local spectator arena**, **4-shard isolated RL cluster**, **full-repo regression**, and **troubleshooting**.

> Commands target macOS / Linux (`zsh` / `bash`). **Windows (PowerShell) equivalents**:
> - Environment variables: replace `KEY=val cmd` with `$env:KEY="val"; cmd`;
> - Python venv binary: replace `.venv/bin/python` with `.venv\Scripts\python.exe`;
> - Omit `caffeinate -i` (macOS sleep inhibitor) on Linux / Windows.

---

## 1. Prerequisites & Installation

| Component | Requirement | Purpose |
|---|---|---|
| **Java** | **21** (`1.21.x`) or **25** (`26.1`) | Official Minecraft Java dedicated server |
| **Node.js** | ≥ 22 | `executor/` and `tools/` |
| **Python** | 3.11 | Isolated `.venv` for `planner/`, `judge/`, and `rl/` |
| **Minecraft Client** | Java Edition **`1.21.6` – `26.1`** | Local client matching the server version (not Bedrock) |

Install dependencies once:

```bash
# 1) Node Executor
cd executor && npm ci --cache ./.npm-cache && npm run typecheck && npm run build && cd ..

# 2) Python Planner (multi-step planning, Memory v3, and EN/ZH dialogue)
cd planner && python3.11 -m venv .venv \
  && .venv/bin/pip install --require-hashes -r requirements-dev.lock.txt \
  && .venv/bin/pip install --no-deps -e . \
  && cp -n .env.example .env && cd ..

# 3) Python Judge (optional local JEV intent & System-1 router)
uv venv judge/.venv --python 3.11 \
  && uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest

# 4) Python RL (real-time melee policy inference & training)
cd rl && python3.11 -m venv .venv \
  && .venv/bin/pip install -r requirements-resolved-cpu.txt \
  && .venv/bin/pip install --no-build-isolation --no-deps -e . && cd ..
```

> Configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `planner/.env` for online LLM planning and dialogue. Without an API key, the system falls back gracefully to deterministic rules + 19 skills + RL combat.

---

## 2. Port & Isolation Layout

All services bind to loopback `127.0.0.1` only. Companion survival and RL training use completely separate worlds, ports, and RCON passwords:

| Service | Host & Port | Notes |
|---|---|---|
| ① Dedicated Survival Server | `127.0.0.1:25566` (RCON `25575`) | `.server/` (or `MC_SERVER_DIR`), bot username `Companion` |
| ② NvN Real-Time Policy Server | `127.0.0.1:8940` | `scripts/nvn_live_policy_server.py` (default `Solo-Kite-v3`) |
| ③ Local JEV Router (optional) | `127.0.0.1:8792` | `judge/` (`v1/systemone`, Apple Silicon MPS ~82ms) |
| ④ Node Executor HTTP Bridge | `127.0.0.1:8766` | Single-body scheduler & bridge |
| ⑤ Python Planner Daemon | Polls `:8766` | `mc_planner.daemon` with lockfile guard |
| 4-Shard RL Cluster | MC `25568/25578/25588/25598`<br>Bridge TCP `8930..8933` | `.server-rl2..5/`, isolated from survival |

---

## 3. Multi-Version Server Setup & Bilingual Configuration

### 1. Initialize a Dedicated Server (`1.21.6` default, or `1.21.11` / `26.1`)

```bash
# Default 1.21.6 into .server/ (requires accepting Minecraft EULA)
node tools/setup-server.mjs --accept-eula
node tools/setup-server.mjs --check

# Optional: side-by-side newer version without touching .server/
MC_SERVER_DIR=.server-1.21.11 node tools/setup-server.mjs --version 1.21.11 --accept-eula
# Or Minecraft 26.1 (requires Java 25)
MC_SERVER_DIR=.server-26.1 node tools/setup-server.mjs --version 26.1 --accept-eula
```

### 2. Bilingual Runtime (`MC_LANG`)

- `MC_LANG=auto` (**default**): Automatically matches the host player's latest chat language (`en` on English messages, `zh` on Chinese messages).
- `MC_LANG=en` / `MC_LANG=zh`: Pins all bot chat replies, fast-path confirmations, failure messages, and proactive speech to English or Chinese.

### 3. Launch the Full 5-Service Companion Stack

```bash
# Terminal 1: Start dedicated server (reads .marker automatically to select Java 21 or Java 25)
node tools/start-server.mjs
# (or: MC_SERVER_DIR=.server-1.21.11 node tools/start-server.mjs)

# Terminal 2: Start Solo-Kite-v3 real-time combat policy server (:8940)
node tools/start-nvn-policy.mjs

# Terminal 3: Start local JEV router (:8792; use --device cpu without GPU, or --backend rule)
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# Terminal 4: Start Node Executor (MC_VERSION="" auto-negotiates with any 1.21.6–26.1 server)
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION="" MC_LANG=auto MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=YourUsername FOLLOW_HOST_PRESENCE=true BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
MC_INTENT_JUDGE_TIMEOUT_MS=1500 MC_INTENT_JUDGE_ALL=false \
node tools/start-executor.mjs

# Terminal 5: Start Python Planner daemon (cross-platform launcher)
JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow MC_SYSTEM1_MODE=active \
MC_AUTONOMY=lively MC_PROACTIVE=1 MC_LANG=auto \
node tools/start-planner.mjs --checkpoint planner/runs/coordinator.json

# Terminal 6 (optional): Push-to-Talk voice input + zero-latency local TTS
HOST_PLAYER=YourUsername node tools/start-voice.mjs
```

> `FOLLOW_HOST_PRESENCE=true` (enabled by default whenever `HOST_PLAYER` is set) keeps Companion on standby while you are offline and logs it in automatically when you join.

### 3.5 Windows (PowerShell) Setup & Launch Guide

All launchers (`tools/start-*.mjs`) and Python daemons support Windows 10/11 natively:
- **Java discovery**: scans `JAVA_HOME`, `Program Files` vendors (Adoptium / Oracle / Microsoft / Zulu / Corretto JDK 21 & 25), and `Path`.
- **Virtualenvs & UTF-8**: launchers automatically resolve `.venv\Scripts\python.exe` and enable `PYTHONUTF8=1`.
- **Voice PTT + TTS**: installing `planner[voice]` on Windows automatically selects `faster-whisper` (CUDA `float16` on NVIDIA GPUs, `int8` on CPU) and built-in zero-latency Windows `SAPI5` speech synthesis (`--hotkey alt_r` or `--hotkey f8`).

```powershell
# 1) Install prerequisites (via winget)
winget install EclipseAdoptium.Temurin.21.JDK OpenJS.NodeJS.LTS astral-sh.uv

# 2) Install project dependencies (from repo root in PowerShell)
cd executor; npm ci --cache ./.npm-cache; npm run typecheck; npm run build; cd ..

uv venv planner\.venv --python 3.11
uv pip install --python planner\.venv\Scripts\python.exe -e "planner[test]"
# Optional Push-to-Talk voice stack (auto-selects faster-whisper on Windows):
uv pip install --python planner\.venv\Scripts\python.exe -e "planner[voice]"
if (!(Test-Path planner\.env)) { Copy-Item planner\.env.example planner\.env }

uv venv rl\.venv --python 3.11
uv pip install --python rl\.venv\Scripts\python.exe -r rl\requirements-resolved-cpu.txt
uv pip install --python rl\.venv\Scripts\python.exe --no-build-isolation --no-deps -e rl

# Optional local JEV router (--device auto selects CUDA or CPU)
uv venv judge\.venv --python 3.11
uv pip install --python judge\.venv\Scripts\python.exe -e "judge[so1]" pytest

# 3) Setup server and launch each service in its own PowerShell tab
node tools/setup-server.mjs --accept-eula

# Tab 1: Dedicated Minecraft server
node tools/start-server.mjs

# Tab 2: Solo-Kite-v3 real-time combat policy server
node tools/start-nvn-policy.mjs

# Tab 3 (optional): Local JEV router
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device auto --port 8792

# Tab 4: Node Executor
$env:HOST_PLAYER="YourUsername"; $env:MC_LANG="auto"; $env:MC_NVN_POLICY_PORT="8940"
$env:MC_INTENT_JUDGE_URL="http://127.0.0.1:8792"; $env:MC_INTENT_JUDGE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
node tools/start-executor.mjs

# Tab 5: Python Proactive Planner
$env:JEV_BASE_URL="http://127.0.0.1:8792"; $env:JEV_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
$env:JEV_ENDPOINT="v1/systemone"; $env:MC_SYSTEM1_MODE="active"; $env:MC_LANG="auto"
node tools/start-planner.mjs

# Tab 6 (optional): Push-to-Talk voice daemon
$env:HOST_PLAYER="YourUsername"; node tools/start-voice.mjs
```

### 4. Combat-Only Minimal Stack (3 Services)

Start only **Terminal 1 + Terminal 2 + simplified Terminal 4**:

```bash
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION="" MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=YourUsername BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 \
node tools/start-executor.mjs
```

### 5. Health Check & Join

```bash
curl -s http://127.0.0.1:8766/health        # Check state & faults
curl -s http://127.0.0.1:8766/skills?all=1  # Verify 19 skills ready
curl -s http://127.0.0.1:8766/observation   # Live position, HP, inventory, light & resources
```

Join `127.0.0.1:25566` with a Minecraft Java client matching the server version (username must match `HOST_PLAYER`) and chat in English or Chinese:
- **Fast path**: `follow me`, `come here`, `chop 4 wood`, `mine 8 iron ore`, `stop`, `stay`
- **Multi-step**: `mine 8 cobblestone and craft a stone sword`, `smelt raw iron`, `take me home`
- **Memory & Q&A**: `remember this is our home`, `short-term goal: craft iron armor`, `what do you have?`, `where did I just die?`

---

## 4. Local Spectator Arena

Watch `Solo-Kite-v2` live in an isolated arena server (`127.0.0.1:25568`):

```bash
node tools/setup-shards.mjs
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs
node tools/start-nvn-policy.mjs
node tools/nvn-live-arena.mjs
```

Chat commands inside the arena: `!1v1`, `!2v2`, `!3v3`, `!4v4`, `!fight <blue> <red-list>`, `!gear bare|sword|iron_noshield|default|iron|diamond`, `!chase on|off`, `!role`, `!rolepvp`, `!stop`.

---

## 5. 4-Shard RL Cluster & 50-Seed Evaluation

```bash
# 1) Launch 4 isolated RL shards (wait for CLUSTER READY 8930,8931,8932,8933)
caffeinate -i python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/cluster-logs

# 2) Run a 50-seed benchmark suite (--preset: scale | gear | solo_pack | terrain_sustain)
rl/.venv/bin/python -u scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-solo-kite-v2/policy.pt \
  --preset terrain_sustain --episodes 50 \
  --out-dir rl/runs/nvn-ego/eval-terrain-sustain-50
```

---

## 6. Regression Suite & Asset Verification

```bash
node scripts/verify-all.mjs            # Optional: --only executor or --skip-slow
(cd artifacts/nvn-solo-kite-v3 && shasum -a 256 -c SHA256SUMS)
```

---

## 7. Troubleshooting

- **`start-server` reports `spawn ... ENOENT`**: Pass an absolute path to `MC_JAVA`, or place the required JDK on `PATH` / `.tools/jdk21` / `.tools/jdk25`.
- **Plan returns `409 Conflict`**: `sessionId`, `intentRevision`, or `expiresAt` moved forward (new host command or bot respawn). Expected anti-staleness protection — re-issue the command.
- **LLM returns `401` / `429`**: Check credentials and model name in `planner/.env`; `429` backs off automatically using `Retry-After`.
- **Stopping clusters/training**: Always use `Ctrl+C` (`SIGINT`) so isolated Java servers shut down cleanly without leaving orphan processes.
