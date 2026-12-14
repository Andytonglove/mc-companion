# mc-companion 运行手册（Runbook）

> **语言 / Language**: **简体中文** · [English](RUNBOOK.en.md)

本手册说明如何从零安装、配置并运行 `mc-companion`：包括 **完整 5 服务双语陪玩链路**、**多版本 Minecraft（`1.21.6` – `26.1`）**、**3 服务纯战斗测试模式**、**本地旁观斗兽场**、**4 路隔离 RL 训练/评估集群**、**全仓回归测试**与**常见排障**。

> 命令默认按 macOS / Linux（zsh / bash）编写。**Windows（PowerShell）等价写法**：
> - 环境变量由 `KEY=val cmd` 改为 `$env:KEY="val"; cmd`；
> - Python 虚拟环境路径由 `.venv/bin/python` 改为 `.venv\Scripts\python.exe`；
> - `caffeinate -i` 为 macOS 防休眠命令，Windows / Linux 直接去掉前缀运行即可。

---

## 一、环境前置与依赖安装

| 组件 | 要求 | 用途 |
|---|---|---|
| **Java** | **21**（`1.21.x`）或 **25**（`26.1`） | Minecraft Java 官方服务端 |
| **Node.js** | ≥ 22 | `executor/` 与 `tools/` |
| **Python** | 3.11 | `planner/`、`judge/`、`rl/` 各自独立 `.venv` |
| **Minecraft 客户端** | Java Edition **`1.21.6` – `26.1`** | 玩家连接本机服务端（非 Bedrock） |

首次运行前依次初始化依赖（已完成可跳过）：

```bash
# 1) Node Executor
cd executor && npm ci --cache ./.npm-cache && npm run typecheck && npm run build && cd ..

# 2) Python Planner（负责多步规划与中文对话）
cd planner && python3.11 -m venv .venv \
  && .venv/bin/pip install --require-hashes -r requirements-dev.lock.txt \
  && .venv/bin/pip install --no-deps -e . \
  && cp -n .env.example .env && cd ..

# 3) Python Judge（可选，本地 JEV 意图路由）
uv venv judge/.venv --python 3.11 \
  && uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest

# 4) Python RL（实时战斗策略推理与训练）
cd rl && python3.11 -m venv .venv \
  && .venv/bin/pip install -r requirements-resolved-cpu.txt \
  && .venv/bin/pip install --no-build-isolation --no-deps -e . && cd ..
```

> 若需要在线 LLM 规划与对话，请在 `planner/.env` 中填入 OpenAI 兼容接口的 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL`；若不配置，系统会自动降级为纯确定性规则 + 19 技能 + RL 战斗模式。

---

## 二、端口与隔离约定

正式陪玩与 RL 训练使用完全隔离的世界、账号、端口与 RCON 密码，全部默认仅绑定 `127.0.0.1` loopback：

| 服务 / 用途 | 地址与端口 | 说明 |
|---|---|---|
| ① 正式陪玩 Minecraft 服 | `127.0.0.1:25566`（RCON `25575`） | `.server/`，Bot 账号 `Companion` |
| ② Phase 5 NvN 实时策略服务 | `127.0.0.1:8940` | `scripts/nvn_live_policy_server.py`，默认加载 `Solo-Kite-v3` |
| ③ 本地 JEV 意图路由（可选） | `127.0.0.1:8792` | `judge/`（`v1/systemone`，Apple Silicon MPS ~82ms） |
| ④ Node Executor HTTP 桥 | `127.0.0.1:8766` | 唯一身体控制器，Node 与 Python Planner 必须一致 |
| ⑤ Python Planner 守护进程 | 轮询 `:8766` | `mc_planner.daemon`，带文件锁防双开 |
| 4 路并行 RL 集群（训练/评估） | MC `25568/25578/25588/25598`<br>Bridge TCP `8930..8933` | `.server-rl2..5/`，与正式服完全隔离 |

---

## 三、启动正式陪玩服务

### 1. 首次初始化正式服务端（默认 `1.21.6`，支持 `--version 1.21.11` / `26.1`）

```bash
# 默认 1.21.6 下载并初始化 .server/（需同意 Minecraft EULA）
node tools/setup-server.mjs --accept-eula
node tools/setup-server.mjs --check

# 可选：在独立目录安装其他版本（不覆盖 .server/）
MC_SERVER_DIR=.server-1.21.11 node tools/setup-server.mjs --version 1.21.11 --accept-eula
MC_SERVER_DIR=.server-26.1 node tools/setup-server.mjs --version 26.1 --accept-eula   # 需 Java 25
```

> **中/英双语切换**：Executor 与 Planner 均支持 `MC_LANG=auto|zh|en`（默认 `auto`，自动跟随玩家最近一句聊天的语言回复；传 `MC_LANG=en` 或 `MC_LANG=zh` 可固定语种）。

### 2. 完整 5 服务陪玩栈（按顺序在独立终端启动）

```bash
# 终端 1：启动正式 1.21.6 服务端（若系统默认 java 即为 Java 21，可直接 node tools/start-server.mjs）
# 注意：使用 MC_JAVA 时请传绝对路径（start-server.mjs 会在 .server/ 目录下拉起进程）
MC_JAVA="$PWD/.tools/jdk21/Contents/Home/bin/java" node tools/start-server.mjs

# 终端 2：启动 Solo-Kite-v3 实时战斗策略服务（:8940，确认打印 self_equip=12 spatial_grid=11 spatial_nav_skip=True）
node tools/start-nvn-policy.mjs

# 终端 3：启动本地 JEV 意图路由服务（:8792；无 GPU 可改为 --device cpu，或用 --backend rule）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# 终端 4：启动 Node Executor（将 你的游戏ID 替换为你的 MC 用户名）
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
MC_INTENT_JUDGE_TIMEOUT_MS=1500 MC_INTENT_JUDGE_ALL=false \
node tools/start-executor.mjs

# 终端 5：启动 Python Planner 守护进程（跨平台启动器，自动加载 planner/.venv 与 UTF-8）
# 可选环境变量：MC_SYSTEM1_MODE=active|shadow|off（建议 active），MC_AUTONOMY=lively|balanced|obedient，MC_PROACTIVE=1|0
JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow MC_SYSTEM1_MODE=active \
MC_AUTONOMY=lively MC_PROACTIVE=1 MC_LANG=auto \
node tools/start-planner.mjs --checkpoint planner/runs/coordinator.json

# 终端 6（可选）：启动按键说话（PTT）语音输入 + 本地低延迟 TTS 播报
# 首次使用需先安装语音可选依赖：uv pip install --python planner/.venv/bin/python -e "planner[voice]"
HOST_PLAYER=你的游戏ID node tools/start-voice.mjs
```

### 2.5 Windows（PowerShell）安装与启动指南

所有启动脚本（`tools/start-*.mjs`）与 Python 模块均已原生适配 Windows 10/11：
- **Java 自动发现**：自动扫描 `JAVA_HOME`、`Program Files`（Adoptium / Oracle / Microsoft / Zulu / Corretto JDK 21 & 25）与 `Path`；
- **Python 虚拟环境**：启动器自动解析 `.venv\Scripts\python.exe` 并强制启用 `PYTHONUTF8=1`；
- **本地语音（PTT + TTS）**：Windows 上安装 `planner[voice]` 会自动选用 `faster-whisper`（有 NVIDIA 显卡自动走 CUDA `float16`，无独显自动走 CPU `int8`）与零延迟原生 Windows `SAPI5` 语音播报（按住右 `Alt` 说话，松开发送并自动在 MC 聊天框显示 `<玩家 🎤> 文本`）。

```powershell
# 1) 安装基础工具（如尚未安装，可用 winget）
winget install EclipseAdoptium.Temurin.21.JDK OpenJS.NodeJS.LTS astral-sh.uv

# 2) 初始化各模块依赖（在仓库根目录 PowerShell 中运行）
cd executor; npm ci --cache ./.npm-cache; npm run typecheck; npm run build; cd ..

uv venv planner\.venv --python 3.11
uv pip install --python planner\.venv\Scripts\python.exe -e "planner[test]"
# 如需语音输入（自动装 faster-whisper + sounddevice + pynput）：
uv pip install --python planner\.venv\Scripts\python.exe -e "planner[voice]"
if (!(Test-Path planner\.env)) { Copy-Item planner\.env.example planner\.env }

uv venv rl\.venv --python 3.11
uv pip install --python rl\.venv\Scripts\python.exe -r rl\requirements-resolved-cpu.txt
uv pip install --python rl\.venv\Scripts\python.exe --no-build-isolation --no-deps -e rl

# 可选：本地 JEV 意图路由（--device auto 自动选 CUDA 或 CPU）
uv venv judge\.venv --python 3.11
uv pip install --python judge\.venv\Scripts\python.exe -e "judge[so1]" pytest

# 3) 初始化服务端并按顺序在独立 PowerShell 窗口启动
node tools/setup-server.mjs --accept-eula

# 窗口 1：Minecraft 服务端
node tools/start-server.mjs

# 窗口 2：Solo-Kite-v3 战斗策略服务
node tools/start-nvn-policy.mjs

# 窗口 3（可选）：本地 JEV 路由（自动检测 CUDA/CPU；无模型可用 --backend rule）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device auto --port 8792

# 窗口 4：Node Executor（将 YourUsername 改为你的游戏 ID）
$env:HOST_PLAYER="YourUsername"; $env:MC_LANG="auto"; $env:MC_NVN_POLICY_PORT="8940"
$env:MC_INTENT_JUDGE_URL="http://127.0.0.1:8792"; $env:MC_INTENT_JUDGE_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
node tools/start-executor.mjs

# 窗口 5：Python Proactive Planner
$env:JEV_BASE_URL="http://127.0.0.1:8792"; $env:JEV_MODEL="Qwen/Qwen2.5-0.5B-Instruct"
$env:JEV_ENDPOINT="v1/systemone"; $env:MC_SYSTEM1_MODE="active"; $env:MC_LANG="auto"
node tools/start-planner.mjs

# 窗口 6（可选）：按键说话（默认按住右 Alt，若与游戏冲突可改 --hotkey f8）
$env:HOST_PLAYER="YourUsername"; node tools/start-voice.mjs
```

> 离线一键验证新版双人协作全链路（场景 B 开荒过夜 + 场景 A 下矿探洞 + 世界记忆 + Trace 回放）：
> `node scripts/eval-companion.mjs`；回放实服决策记录：`node scripts/trace-replay.mjs`。

### 3. 仅测试 RL 战斗 / 护主（3 服务最小启动）

如果只需要实服体验 `Solo-Kite-v2` 的打怪、风筝、地形走位与战中吃肉，仅启动 **终端 1 + 终端 2 + 简化版终端 4** 即可：

```bash
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 \
node tools/start-executor.mjs
```

> 如需对比历史权重，启动终端 2 时指定环境变量即可：`MC_NVN_POLICY_PATH=artifacts/nvn-equip-kite-v1/policy.pt node tools/start-nvn-policy.mjs`。若不传 `MC_NVN_POLICY_PORT` 或策略服务离线，Executor 会毫秒级自动回退 `mineflayer-pvp`。

### 4. 启动后健康检查与进服

```bash
curl -s http://127.0.0.1:8766/health        # 检查 state 与 faults
curl -s http://127.0.0.1:8766/skills?all=1  # 确认 19 项技能就绪
curl -s http://127.0.0.1:8766/observation   # 查看实时位置/血量/背包/光照与露面资源观测
```

使用 Minecraft Java **1.21.6** 客户端连接 `127.0.0.1:25566`（离线模式，ID 与 `HOST_PLAYER` 严格一致），直接在公屏输入中文指令即可：
- 快通道：`跟我来`、`过来`、`砍4个木头`、`停`、`站住`
- 多步规划：`采集一些牛肉给我`、`帮我挖8个圆石然后做把石剑`、`帮我清理附近的僵尸`
- 状态与配方问答（不打断当前干活）：`你背包里有什么？`、`做石剑还缺什么材料？`、`先做什么比较好？`

---

## 四、交互式 1.21.6 本地旁观斗兽场

可在隔离测试服中以旁观视角实时观看 `Solo-Kite-v2` 的 1vN / NvN 实战表现：

```bash
# 首次需初始化隔离分片服（生成 .server-rl2..5）
node tools/setup-shards.mjs

# 终端 1：启动隔离测试服（:25568）
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs

# 终端 2：启动 Solo-Kite-v2 实时推理服务（:8940）
node tools/start-nvn-policy.mjs

# 终端 3：启动旁观斗兽场
node tools/nvn-live-arena.mjs
```

客户端连接 `127.0.0.1:25568` 自动进入旁观视角，聊天框指令支持：`!1v1`、`!2v2`、`!3v3`、`!4v4`、`!fight <青方人数> <红方列表>`、`!gear bare|sword|iron_noshield|default|iron|diamond`、`!chase on|off`、`!role`、`!rolepvp`、`!stop`。

---

## 五、4 路隔离 RL 集群与 50-Seed 离线评估

```bash
# 1) 启动 4 路隔离训练/评估集群（等待输出 CLUSTER READY 8930,8931,8932,8933）
caffeinate -i python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/cluster-logs

# 2) 运行固定 50-seed 评估套件（--preset 支持 scale / gear / solo_pack / terrain_sustain）
rl/.venv/bin/python -u scripts/eval_nvn_scale_suite.py \
  --policy artifacts/nvn-solo-kite-v2/policy.pt \
  --preset terrain_sustain --episodes 50 \
  --out-dir rl/runs/nvn-ego/eval-terrain-sustain-50
```

---

## 六、回归测试与冻结资产校验

```bash
# 一键全仓回归（13 个套件，结果写入 validation/verification-summary.json）
node scripts/verify-all.mjs            # 可选：--only executor 或 --skip-slow

# 校验最新冻结模型与六套 2,400 局评估摘要 SHA-256
(cd artifacts/nvn-solo-kite-v3 && shasum -a 256 -c SHA256SUMS)
```

---

## 七、常见排障

- **`start-server` 报 `spawn ... ENOENT`**：`MC_JAVA` 传了相对路径；请改为绝对路径或将 Java 21 加入全局 `PATH`。
- **计划返回 `409 Conflict`**：说明 `sessionId` / `intentRevision` 或 `expiresAt` 已过期（主人发了新指令或 Bot 重生），属正常防陈旧保护，重新发指令即可。
- **LLM 返回 `401` / `429`**：检查 `planner/.env` 中的 Key 与模型名；`429` 会按 `Retry-After` 自动退避。
- **停止训练或集群**：请用 `Ctrl+C`（`SIGINT`）优雅退出，以便自动清理隔离服务端进程并安全落盘权重，避免 `kill -9` 遗留孤儿 Java 进程。
