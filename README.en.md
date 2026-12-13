# mc-companion

> **Language / 语言**: [简体中文](README.md) · **English**

An autonomous bilingual (**English / Chinese**, auto-matching your chat language) AI survival companion for real **Minecraft Java (`1.21.6` – `26.1`)**: **stays by your side without micromanagement, understands player activity and world context, mines and self-supplies from backpack + chest inventory gaps, remembers home/chests/deaths/goals across sessions, chats naturally, and kites mobs at 10Hz with an RL melee policy before seamlessly resuming its prior task**.

---

## System Architecture (v2 · Proactive Co-op Companion)

Built on a **5-service layered architecture** + **dual-system co-op cognition (System 1 local fast intuition + System 2 cloud LLM reasoning)**, with every physical action funneled through a single-body priority scheduler (`P0 Reflex > P1 Player > P2 Arbiter > P3 Plan > P4 Proactive`):

![mc-companion v2 5-service dual-system co-op architecture](docs/assets/architecture.en.png)

| Layer | Latency / Cost | Responsibilities | Examples |
| --- | :---: | --- | --- |
| **Rules, Presence & Reflexes** | `0ms` / Free | Emergency stop, exact fast commands, idle follow & safe terrain escape, drowning/lava safety, cave lighting, auto-sleep with host, self-defense & guard host | `stop`, `follow me`, `chop 4 wood`, idle follow / head-turn / sneak-wave reply |
| **Local JEV Fast Thinking (System 1)** | `~60–160ms` / Free | Fuzzy chat intent routing + high-frequency situational intuition (grounded param binding, zero cloud cost) | `come over here` → `go_to_host`; drop pickup, inventory-gap exposed ore mining, dark-spot torches |
| **Online LLM Slow Thinking (System 2)** | `1–3s` / API | Multi-step planning, shared co-op blackboard & Companion Memory v3 (home/chests/furnaces/deaths/goals), real `/craft-check` shortage checks, natural EN/ZH chat & proposals | `craft an iron pickaxe`, `mine 8 iron and smelt it`, `where did I just die?`, `what's missing for iron armor?` |
| **Melee RL Policy** | `~10ms` / Free | 10Hz melee micro, outnumbered kiting, terrain/pit navigation & mid-fight eating | Self-defense, guard host, mob clearing |

- **Single-Body & Priority Guardrails**: Any safety reflex (`P0`) or host command (`P1`) preempts background presence/proactive actions (`P4`) immediately; emergency stop words bypass all models.
- **Configurable Multi-Version Minecraft (`1.21.6` – `26.1`)**: Dynamically binds `minecraft-data` / `prismarine-block` to `MC_VERSION` or the server's negotiated version on spawn (including `1.21.11` / `26.1` copper tools & copper chests, plus automatic `incorrect_for_*` digging-speed repair across versions).
- **Bilingual Auto-Language (`MC_LANG=auto|zh|en`)**: Understands and replies naturally in both English and Chinese; defaults to `auto`, switching automatically to match the host player's chat language.
- **Word-Action Consistency & Memory v3**: Persists home anchors, chest snapshots, furnace smelting commitments (async smelt + auto-collect), bot & host death coordinates, dual-horizon goals, and standing orders in SQLite (`world.db`). Blocked actions never emit fake action promises.

---

## Live Demos

### 1. Natural Language Co-op Gameplay
Inside a real dedicated Minecraft Java server, the player chats naturally while Companion routes, plans, executes, and reports back in real time:

https://github.com/user-attachments/assets/e753bfb1-1c5a-482d-a379-8f9cc1cad064

### 2. Real-Time Survival RL Melee
When encountering hostile mobs in real survival, Executor streams observations to the 10Hz RL combat policy for strafing, spacing, and sword kiting:

https://github.com/user-attachments/assets/a79cfc34-fa0f-423c-af45-fa0d5eb8361f

### 3. Single-Weight Emergent Role Division: Tank + DPS
Two bots load the **exact same single policy checkpoint** with zero hand-coded role labels and spontaneously split into a frontline shield tank and flanking DPS:

https://github.com/user-attachments/assets/a512c0e9-5b14-4f98-b850-25a639f05d5d

<details>
<summary>More Arena Demos (1vN Outnumbered Kiting / 2v2 / 4v4 Team Combat)</summary>

#### `Kite-v1` Solo vs Zombie + Skeleton (Outnumbered Cooldown Kiting)

https://github.com/user-attachments/assets/e132a061-5f04-405e-b4c2-51624ebe229f

#### `Kite-v1` Duo vs Zombie + Skeleton

https://github.com/user-attachments/assets/37524925-d25c-4a46-a617-b48c33f58008

#### `Kite-v1` 2v2 Match (Blue RL vs Red Scripted Bots)

https://github.com/user-attachments/assets/a6eddb77-0517-4dcf-94e0-6f2132cfda7b

#### `Kite-v1` 4v4 Team Fight (Blue RL vs Red Scripted Bots)

https://github.com/user-attachments/assets/c7809aa1-a837-4a13-bfa3-87b56c82325b

</details>

---

## Key Results

### 1. End-to-End Survival Companion Loop
- **19 Public Skills**: Follow, navigate/travel, surface mining with bounded safe scaffolding (`dy 2..7`), drop pickup, multi-step crafting, shelter building, async smelting, chest inspect/deposit/withdraw, cave torches, bed sleep, supply sharing, hunting, and RL combat.
- **Full-Repo Regression**: `node scripts/verify-all.mjs` runs Node Executor, Python Planner, Local Judge, cross-language HTTP bridge, RL, and tooling suites together.

### 2. Real-Time Melee RL Benchmarks (`Solo-Kite-v3` · 2,400 Episodes, 6×50-Seed Independent Eval)

The default frozen combat checkpoint [`artifacts/nvn-solo-kite-v3/`](artifacts/nvn-solo-kite-v3/) (Phase 5 `SpatialNavSkip` L/R-equivariant hazard-terrain expert) evaluated across 6 fixed 50-seed suites (2,400 episodes total, `--random-sides`, zero scripted fallback):

| Eval Suite (400 episodes each) | Record (W/L/D) | Win Rate | Highlights (vs `Solo-Kite-v2`) |
|---|---:|---:|---|
| **Hazard Terrain (`off`, pure neural)** | 352 / 46 / 2 | **88.00%** | **+16.50pp**; cliff `fall_drop` 27.25%→**9.75%** (-64%), water 6.81%→**0.59%** (-91%) |
| **Hazard Terrain (`live`, with Action Shield)** | 336 / 50 / 14 | **84.00%** | **+5.25pp**; cliff `fall_drop` 12.50%→**3.00%** (-76%), shield blocks -56.5% |
| **Micro-Terrain / Pits / Low-HP Eating** | 346 / 54 / 0 | **86.50%** | **+17.75pp**; open & cave 1v2 **96–100%**, actively eats steak at low HP |
| **1vN Undergeared Mob Packs** | 335 / 24 / 41 | **83.75%** | **+10.75pp**; **95.71%** across 350 armed matches, four 50/50 sweeps |
| **Full-Gear Anti-Forgetting (`gear`)** | 400 / 0 / 0 | **100.00%** | **400/400 undefeated sweep**; **0.0%** phantom shield-raise across all 6 unshielded suites |
| **Multi-Agent Scale (`scale`, 2v2–4v4)** | 392 / 8 / 0 | **98.00%** | **+2.50pp**; four 50/50 sweeps (`3v3_std`, `4v4_std`, `3v3_player_2mob`, `2v2_iron`) |

---

## Quick Start

### Prerequisites
- **Java 21** (for Minecraft `1.21.x`, e.g. `1.21.6` / `1.21.11`) or **Java 25** (for Minecraft `26.1`), **Node.js 22+**, **Python 3.11+**
- For first-time server setup, dependency installation, and `planner/.env` configuration, see [`docs/RUNBOOK.en.md`](docs/RUNBOOK.en.md).

### Launch the Full 5-Service Companion Stack

```bash
# 1) Start the dedicated Minecraft server (:25566; default 1.21.6, or pass MC_SERVER_DIR for 1.21.11 / 26.1)
node tools/start-server.mjs

# 2) Start the Solo-Kite-v3 real-time combat policy server (:8940)
node tools/start-nvn-policy.mjs

# 3) Start the local JEV intent & System-1 router (:8792, optional)
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# 4) Start Node Executor (:8766; MC_VERSION="" auto-negotiates, MC_LANG=auto|en|zh)
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION="" MC_LANG=auto MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=YourUsername FOLLOW_HOST_PRESENCE=true BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
node tools/start-executor.mjs

# 5) Start Python Planner (System 1 JEV + System 2 Proactive Brain + Memory v3 + auto EN/ZH dialogue)
cd planner && JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow MC_SYSTEM1_MODE=active \
MC_AUTONOMY=lively MC_PROACTIVE=1 MC_LANG=auto \
.venv/bin/python -u -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/coordinator.json
```

> **Testing RL combat only?** Start just **① Server + ② Policy Server + ④ Executor** (without `MC_INTENT_JUDGE_*`) and join `127.0.0.1:25566`.

### In-Game Chat Examples (English or Chinese)
- **Fast Commands**: `follow me`, `come here`, `chop 4 wood`, `mine 8 iron ore`, `stop`, `stay` (or `跟我来` / `过来` / `砍4个木头` / `停`)
- **Multi-Step Tasks**: `mine 8 cobblestone and craft a stone sword`, `smelt the raw iron`, `take me home`
- **Memory & Read-Only Q&A (never interrupts active work)**: `remember this is our home`, `short-term goal: craft iron armor`, `what do you have?`, `where did I just die?`

### Full Regression Suite

```bash
node scripts/verify-all.mjs
```

---

## Documentation & Deep Dives

| Document | Description |
|---|---|
| **[Runbook (RUNBOOK.en.md)](docs/RUNBOOK.en.md)** | Full setup, multi-version MC (`1.21.6`–`26.1`), bilingual `MC_LANG`, port isolation, 4-shard RL cluster, local spectator arena & troubleshooting |
| **[Companion System Technical Report (ZH)](docs/reports/COMPANION_SYSTEM_TECHNICAL_REPORT.md)** | 5-service layering, single-body scheduler, task resume, local JEV routing, `/craft-check` anti-hallucination & safety boundaries |
| **[NvN Melee RL Technical Report (ZH)](docs/reports/NVN_RL_TECHNICAL_REPORT.md)** | Entity-Pointer + 2.5D terrain CNN + physical masks, domain randomization & shaping, postmortems & full 1,600-episode data |
| **[Interactive Visual Showcase](docs/mc-companion-showcase.html)** | Open directly in a browser for interactive architecture and RL walkthroughs |
| **[Frozen Model Asset (`Solo-Kite-v3`)](artifacts/nvn-solo-kite-v3/README.md)** | Phase 5 policy checkpoint, `SHA256SUMS`, and 6×50-seed (2,400-game) evaluation JSONs |
| **[Documentation Index (`docs/README.en.md`)](docs/README.en.md)** | Top-level repository layout and script guide |
