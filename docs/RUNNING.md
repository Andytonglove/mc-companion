# 运行手册

本文件给出 `mc-companion` 的安装、端口隔离、5 服务陪玩链路、Phase 4 实时 NvN 战斗与旁观斗兽场、隔离 RL 训练集群及回归验收命令。Windows 等价命令参考 [`../AGENT_REPRODUCTION_SPEC.md`](../AGENT_REPRODUCTION_SPEC.md) 第 13 节；本机为 macOS（zsh/bash），命令按 POSIX 编写。

---

## 0. 环境前置

| 组件 | 版本 | 说明 |
|---|---|---|
| Node | ≥ 22（本机 26.x） | `executor/` 与 `tools/` |
| Python | 3.11 | `planner/`、`judge/`、`rl/` 各自独立 `.venv` |
| Java | **21** | Minecraft 1.21.6 官方服务端；可用 `MC_JAVA` 显式指定 |
| Minecraft | Java 1.21.6 | 官方服务端 JAR（非 Bedrock） |

JDK 21 未配置在全局 PATH 时，通过 `MC_JAVA` 显式传给 `tools/start-server.mjs`（例如 `.tools/jdk21/Contents/Home/bin/java`）。自动 Java 探测仅作兜底，**必须确认 major = 21**。

---

## 1. 端口与隔离约定

| 用途 | 地址 / 端口 | 说明 |
|---|---|---|
| 正式陪玩 Minecraft | `127.0.0.1:25566` | 单主人、Bot 账号 `Companion`（`.server/`） |
| 正式服 RCON | `127.0.0.1:25575` | 仅测试/场景搭建；LLM 不可调用 |
| Executor HTTP 桥 | `127.0.0.1:8766` | Node 与 Python Planner 必须一致 |
| 本地 JEV（`mc-judge`） | `127.0.0.1:8792`（或 `8791`） | `v1/systemone` logits 意图路由 / 候选仲裁 |
| Phase 4 NvN 实时策略服务 | `127.0.0.1:8940` | `scripts/nvn_live_policy_server.py` TCP 推理 |
| 单服 RL（`mc-rl-v2`） | `127.0.0.1:25567` / RCON `25576` / HTTP `8890` | `.server-rl/`，独立世界/密码，白名单 `RLFighter` |
| 4 路并行 NvN RL 集群 | MC `25568/25578/25588/25598`，RCON `25577..25607`，Bridge TCP `8930..8933` | `.server-rl2..5/`，训练与 50-seed 评估共用 |
| TensorBoard（可选） | `127.0.0.1:6006` | 本机训练可视化 |

> 注意：`executor/src/config.ts` 代码默认值为 `MC_PORT=55916`、`BRIDGE_PORT=8765`、`HOST_PLAYER=Player`；`25566`/`8766` 是本项目实服配置，Node 与 Python 需显式保持一致。

---

## 2. 完整 5 服务陪玩链路（推荐启动顺序）

首次部署前需依次初始化三个独立环境（已初始化可跳过安装步骤）：

```bash
# Executor (Node/TS)
cd executor && npm ci --cache ./.npm-cache && npm run typecheck && npm run build && cd ..

# Planner (Python 3.11)
cd planner && python3.11 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements-dev.lock.txt && .venv/bin/pip install --no-deps -e . && cp -n .env.example .env && cd ..

# Judge (Python 3.11, 可选本地 JEV)
uv venv judge/.venv --python 3.11 && uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest

# RL (Python 3.11, CPU)
cd rl && python3.11 -m venv .venv && .venv/bin/pip install -r requirements-resolved-cpu.txt && .venv/bin/pip install --no-build-isolation --no-deps -e . && cd ..
```

正式陪玩 5 件套按以下顺序在独立终端启动：

```bash
# 2.1 准备并启动正式 1.21.6 服务端（首次需用户确认并接受 Minecraft EULA）
node tools/setup-server.mjs --accept-eula
node tools/setup-server.mjs --check
MC_JAVA=.tools/jdk21/Contents/Home/bin/java node tools/start-server.mjs

# 2.2 启动 Phase 4 NvN 单权重实时推理服务（默认加载 artifacts/nvn-equip-kite-v1/policy.pt -> 127.0.0.1:8940）
node tools/start-nvn-policy.mjs

# 2.3 启动本地自托管 JEV 意图路由服务（推荐 Qwen2.5-0.5B on mps ~82ms，32GB 内存也可换 3B）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792

# 2.4 启动 Node Executor（带自动重连 supervisor；接入 JEV 混合路由 + Phase 4 NvN 战斗）
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
MC_NVN_POLICY_PORT=8940 MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 \
MC_INTENT_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_INTENT_JUDGE_THRESHOLD=0.45 \
MC_INTENT_JUDGE_TIMEOUT_MS=1500 MC_INTENT_JUDGE_ALL=false \
node tools/start-executor.mjs

# 2.5 启动 Python Planner 守护进程（读取 planner/.env）
# 注意：在 planner/ 目录下启动时请显式传 --checkpoint runs/coordinator.json，避免生成嵌套的 planner/planner/runs/
cd planner && JEV_BASE_URL=http://127.0.0.1:8792 JEV_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
JEV_ENDPOINT=v1/systemone MC_JUDGE_MODE=shadow \
.venv/bin/python -u -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/coordinator.json
```

> 也可直接不启动 supervisor 跑编译产物：`cd executor && ... npm run run:built`。
> 若不启用 Phase 4 NvN 推理，不传 `MC_NVN_POLICY_PORT` 即可保持原有 `mineflayer-pvp` 行为；若推理服务离线或超时，`executor` 会毫秒级自动回退。

启动后核对（HTTP 202 只表示“已接收”，不是动作完成）：

```bash
curl -s http://127.0.0.1:8766/health        # 检查 state/faults，不只看 ok
curl -s http://127.0.0.1:8766/skills?all=1  # 13 项技能目录 + diagnoses
curl -s http://127.0.0.1:8766/observation
```

游戏内玩家以 `1.21.6` 客户端连接 `127.0.0.1:25566`，游戏 ID 需与 `HOST_PLAYER` 完全一致（Bot 无需 OP）。

### 无在线 LLM 或使用本机 DSH 配置（可选）

- **纯确定性模式**：不配置 `planner/.env` 中的 `LLM_BASE_URL`/`LLM_MODEL` 即禁用 L3 规划器，仅运行规则与 13 技能；`--stub` / `--plans-file` 仅用于离线测试。
- **DSH 凭据启动**（旧格式 DSH 配置，详见 `KNOWN_GAPS.md` §4.5）：
  ```bash
  node tools/start-planner-dsh.mjs --check
  node tools/start-planner-dsh.mjs --provider <name> --model <model> --base-url http://127.0.0.1:8766
  ```
- **同一 checkpoint 文件不能同时启动两个 daemon**（内置文件锁校验）。

---

## 3. 自托管 JEV / `judge/` 独立用法（`v1/systemone`）

`judge/` 提供本地 `v1/systemone` logits 分类接口（基于 `open-alternative-jev`），不执行游戏动作、不生成自由文本：

```bash
# 命令行选项：--backend so1|rule（rule 为无模型测试回退）、--model、--device mps|cpu|cuda、--port、--warmup
node tools/start-judge.mjs --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8792 --warmup
```

在 `executor` 侧，设置 `MC_INTENT_JUDGE_URL` 后，主人聊天会先经过 7 路意图分类（`stop/follow/come/collect/query/control/chat`），低置信度或超时自动回退正则路由；急停词（`停` 等）永远 0ms 同步处理。

在 `planner` 侧，`--judge` 支持 `shadow`（默认，仅记录分歧）与 `auto`（需 `MC_JUDGE_ALLOW_AUTO=1` + 校准参数且过离线 gates）。

---

## 4. Phase 4 NvN 实战策略与本地旁观斗兽场

### 4.1 单独测试 NvN 实时策略服务

```bash
# 默认加载 artifacts/nvn-equip-kite-v1/policy.pt（721-d），也可通过 MC_NVN_POLICY_PATH 切换 Shared-Role-v1
MC_NVN_POLICY_PATH=artifacts/nvn-equip-kite-v1/policy.pt node tools/start-nvn-policy.mjs
# 或直接调用 Python 服务：
rl/.venv/bin/python -B scripts/nvn_live_policy_server.py --policy artifacts/nvn-equip-kite-v1/policy.pt --port 8940
```

### 4.2 启动本地 1.21.6 交互式旁观斗兽场

```bash
# 终端 1：启动隔离测试服（127.0.0.1:25568）
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs

# 终端 2：启动 NvN 实时推理服务（8940）
node tools/start-nvn-policy.mjs

# 终端 3：启动 8 机器人旁观斗兽场
node tools/nvn-live-arena.mjs
```

Minecraft Java 1.21.6 客户端连接 `127.0.0.1:25568` 自动切旁观视角，聊天框指令支持 `!1v1`、`!2v2`、`!3v3`、`!4v4`、`!fight <青方人数> <红方列表>`、`!gear bare|sword|iron_noshield|default|iron|diamond`、`!chase on|off`、`!role`、`!rolepvp`、`!stop`。

---

## 5. 隔离 RL 训练与 50-Seed 评估链路

### 5.1 NvN 4 路并行分片集群（Phase 1–3）

```bash
# 拉起 4 台隔离服务端 (.server-rl2..5) + 4 个 nvn-bridge.mjs (TCP 8930..8933)
caffeinate -i python3 scripts/nvn_cluster.py --shards 4 --log-dir rl/runs/nvn-ego/cluster-logs
# 等待输出 CLUSTER READY 8930,8931,8932,8933
```

训练与 50-seed 评估脚本：
- 单权重动态角色训练：`rl/.venv/bin/python -B -m mc_rl.train_shared_nvn ...`（完整复现命令见 [`reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md`](reports/NVN_PHASE3_SHARED_ROLE_AND_EQUIP_REPORT_2026-11-27.md)）
- 50-seed 规模 / 非对称 / 全装备套件评估：
  ```bash
  rl/.venv/bin/python -B scripts/eval_nvn_scale_suite.py \
    --policy artifacts/nvn-equip-kite-v1/policy.pt \
    --preset gear --episodes 50 --out-dir rl/runs/nvn-ego/eval-gear-50
  ```

### 5.2 任务化单智能体 RL（`mc-rl-v2`：`duel` / `navigate` / `combat`）

```bash
# 1. 启动隔离训练服（25567/25576）
node tools/setup-rl-server.mjs
node tools/start-rl-server.mjs

# 2. 启动训练桥（必须运行编译产物 dist/src/rl/server.js，固定 8890，token 写 rl/runs/bridge-token.txt）
npm --prefix executor run build
node executor/dist/src/rl/server.js

# 3. 诊断与训练（详见 docs/RL_TASKS.md）
cd rl
.venv/bin/python -B -m mc_rl.smoke --base-url http://127.0.0.1:8890 --policy scripted --task navigate --steps 64 --run-dir runs/smoke-nav
.venv/bin/python -B -m mc_rl.imitation collect --base-url http://127.0.0.1:8890 --task navigate --run-dir runs/demos-nav --episodes 40 --max-steps 80 --seed 3000
.venv/bin/python -B -m mc_rl.imitation train --dataset runs/demos-nav/demonstrations.npz --run-dir runs/bc-nav --epochs 200 --batch-size 64 --learning-rate 0.001 --seed 42
.venv/bin/python -B -m mc_rl.evaluate --task navigate --model runs/bc-nav/bc_policy.zip --run-dir runs/eval-bc-nav --episodes 5 --seed 42
```

训练/评估客户端与 HTTP 桥是**独占**的：同时仅允许一个 client 持有 owner（第二个返回 409）。

---

## 6. 回归测试与实服验收

### 单元测试与跨语言回归

```bash
# 1) 一键全仓回归（executor / planner / judge / cross-language / rl / tools，结果写 validation/verification-summary.json）
node scripts/verify-all.mjs            # 可加 --only executor 或 --skip-slow

# 2) 分模块运行
cd executor && npm test
cd planner && .venv/bin/python -B -m pytest tests -q -p no:cacheprovider
cd judge && .venv/bin/python -B -m pytest tests -q -p no:cacheprovider
cd rl && MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
rl/.venv/bin/python -B -m pytest rl/tests/test_nvn_p0_fixes.py -v
node --test tools/*.test.mjs

# 3) 冻结资产 SHA256 校验
(cd artifacts/nvn-shared-role-v1 && shasum -a 256 -c SHA256SUMS)
(cd artifacts/nvn-equip-kite-v1 && shasum -a 256 -c SHA256SUMS)
(cd artifacts/nvn-ctde-tactical-v1 && shasum -a 256 -c SHA256SUMS)
```

### 跨语言 HTTP 链（手动两终端运行方式，已封装进 `scripts/verify-cross-language.mjs`）

```bash
cd executor && npm run build && mkdir -p ../planner/runs
node dist/test/fixtures/coordinatorServer.js "$PWD/../planner/runs/http-ready.json"
# 另一终端：
cd planner && MC_INTEGRATION_READY="$PWD/runs/http-ready.json" .venv/bin/python -B -m pytest tests/test_http_chain.py -q -p no:cacheprovider
```

### 实服验收（需要运行中的 1.21.6 服务端）

```bash
node scripts/live-acceptance.mjs               # bot-only 12 场景，写 validation/live-skill-acceptance.json
node tools/verify-advanced-live.mjs            # 只读 + 独立计划；--allow-mutations 才发 cancel/fault
node tools/verify-rl-live.mjs --allow-rcon-kill # 隔离 RL 协议 15 项（需 25567/8890）
```

> 隔离技能验收时如要避免确定性战斗被 P0 自卫反射抢占，可在**测试终端**设置 `MC_DISABLE_REFLEX=1`（测试专用开关，生产勿开）。

---

## 7. 停止与故障处理

- 正式游戏急停由主人发送（推进 `intentRevision`）；必要时取消已知 `taskId`/`planId` 并查询唯一终态。
- 遇 `STOP_TIMEOUT` 时先核查原生操作与插件是否 idle，不要用循环调 `POST /fault/clear` 掩盖问题；Phase 4 已在重生与主人发新指令时增加安全条件下的故障自愈尝试（仅当底层动作确实 settle 且 body idle 才返回 200，否则 409 + `reasons`）。
- 计划返回 409（`sessionId`/`intentRevision` 或 `expiresAt` 失效）说明已过时，应重新规划而非重试旧身份。
- LLM 返回 401 检查 `planner/.env`；429 按 `Retry-After` 与剩余 deadline 退避，共享同一请求预算。
- RL 训练中断请发 SIGINT（Ctrl+C）让 Python `finally` 安全保存并释放 bridge，不要在写入 `.zip`/`.pt` 时 `kill -9`。
