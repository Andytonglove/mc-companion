# 运行手册

本文件给出从零构建后的实际运行顺序。Windows 的等价命令见
`AGENT_REPRODUCTION_SPEC.md` 第 13 节；本机为 macOS（zsh/bash），命令按 POSIX 写。

## 0. 前置

| 组件 | 版本 | 说明 |
|---|---|---|
| Node | ≥ 22（本机 26.x） | executor 与 tools |
| Python | 3.11 | planner 与 rl 各自独立 venv |
| Java | **21** | Minecraft 1.21.6 服务端；`MC_JAVA` 可显式指定 |
| Minecraft | Java 1.21.6 | 服务端 JAR（官方），不是 Bedrock |

JDK 21 未安装时可用显式路径，例如本机 `.tools/jdk21/Contents/Home/bin/java`，
通过 `MC_JAVA` 传给 `tools/start-server.mjs`。自动 Java 探测只做兜底，**必须人工
确认 major = 21**，不要用 17/18 启动 1.21.6。

## 1. 端口与隔离

| 用途 | 端口 | 说明 |
|---|---|---|
| 正式 Minecraft | 127.0.0.1:25566 | 单主人，Bot 账号 `Companion` |
| 正式 RCON | 127.0.0.1:25575 | 仅测试场景管理；LLM 不可调用 |
| 正式 HTTP 桥 | 127.0.0.1:8766 | Node 与 Python 必须一致 |
| RL Minecraft | 127.0.0.1:25567 | 独立世界，白名单 `RLFighter` |
| RL RCON | 127.0.0.1:25576 | 独立密码 |
| RL HTTP | 127.0.0.1:8890 | token + 单客户端所有权 |
| TensorBoard | 127.0.0.1:6006 | 可选 |

代码默认值仍是 `MC_PORT=55916`、`BRIDGE_PORT=8765`；25566/8766 是本项目实服的显式
配置。两端（Node/Python）、模板与测试必须同时设置。

## 2. 正式陪玩链路

```bash
# 2.1 准备服务端（首次；下载官方 JAR、校验 SHA1/大小、随机 RCON 密码）
node tools/setup-server.mjs --accept-eula      # 接受 Minecraft EULA 是使用者行为
node tools/setup-server.mjs --check

# 2.2 启动 Java 服务端（独立终端）
MC_JAVA=/path/to/jdk21/bin/java node tools/start-server.mjs

# 2.3 Node executor（独立终端）
cd executor
npm ci --cache ./.npm-cache
npm run typecheck && npm run build
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
npm run run:built

# 2.3.1 可选：顶层意图判定（typed judge，v1/systemone）
# 起一个 judge 服务（示例：3B 模型，端口 8792；轻量可用默认 0.5B）
node tools/start-judge.mjs --backend so1 --model Qwen/Qwen2.5-3B-Instruct --device mps --port 8792
# executor 加上这几个变量后，主人每句话先问 judge（7 路：stop/follow/come/collect/
# query/control/chat），置信度不足、超时或服务不可用时自动回退到正则路由；
# “停”字始终在 Node 同步处理，永不等待模型。
MC_INTENT_JUDGE_URL=http://127.0.0.1:8792 MC_INTENT_JUDGE_THRESHOLD=0.45 \
MC_INTENT_JUDGE_TIMEOUT_MS=1500

# 2.3.2 可选：带自动重连的 supervisor
# 进程退出（掉线/服务端重启）后按 5s→60s 退避自动重启；Ctrl-C 会同时停掉子进程
MC_HOST=127.0.0.1 MC_PORT=25566 MC_VERSION=1.21.6 MC_USERNAME=Companion MC_AUTH=offline \
HOST_PLAYER=你的游戏ID BRIDGE_HOST=127.0.0.1 BRIDGE_PORT=8766 FORWARD_CHAT=true \
node tools/start-executor.mjs

# 2.4 Python 规划器（独立终端）
cd planner
python3.11 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements-dev.lock.txt
.venv/bin/pip install --no-deps -e .
cp .env.example .env          # 只在本机填写 LLM 端点和 key
.venv/bin/python -B -m mc_planner.daemon --base-url http://127.0.0.1:8766
```

启动后核对（HTTP 202 只表示"已接收"，不是执行成功）：

```bash
curl -s http://127.0.0.1:8766/health        # 检查 state/faults，不只看 ok
curl -s http://127.0.0.1:8766/skills?all=1  # 13 项目录 + diagnoses
curl -s http://127.0.0.1:8766/observation
```

主机玩家用 Minecraft Java 1.21.6 连 `127.0.0.1:25566`，游戏 ID 必须与 `HOST_PLAYER`
完全一致。Bot 不需要 OP。

### 无模型时

只做确定性技能与规则：不配置 `LLM_BASE_URL`/`LLM_MODEL` 即禁用 L3；
`--stub` / `--plans-file` 仅用于测试，结果必须标为 stub，不得当作真实 LLM 能力。

### 使用本机 DSH 配置（可选）

```bash
node tools/start-planner-dsh.mjs --check
node tools/start-planner-dsh.mjs --verify --provider <name> --model <model>   # 可能产生真实 API 费用
node tools/start-planner-dsh.mjs --provider <name> --model <model> --base-url http://127.0.0.1:8766
```

同一 checkpoint 不能同时启动两个 daemon。

## 3. 隔离 RL 链路

```bash
# 3.1 训练服（独立世界/账号/密码；复制 JAR，不共享世界）
node tools/setup-rl-server.mjs
node tools/start-rl-server.mjs

# 3.2 训练桥：必须运行编译产物（src 直跑会导致 ROOT 解析错误）
npm --prefix executor run build
node executor/dist/src/rl/server.js        # 固定 25567/25576/8890，token 文件 rl/runs/bridge-token.txt；协议 mc-rl-v2（48 维观测 / 8 头动作 / duel+navigate）

# 3.3 Python 依赖（CPU，独立 venv）
cd rl
python3.11 -m venv .venv
.venv/bin/pip install setuptools wheel
.venv/bin/pip install -r requirements-resolved-cpu.txt
.venv/bin/pip install --no-build-isolation --no-deps -e .
.venv/bin/python -m pip check

# 3.4 诊断（脚本策略，明确不是学习成绩）
# task 选择 duel（打斗，默认）或 navigate（寻路/跳跃）；v2 观测 48 维、8 头动作
.venv/bin/python -B -m mc_rl.smoke --base-url http://127.0.0.1:8890 --policy scripted \
  --task navigate --steps 64 --run-dir runs/smoke-nav-new

# 3.5 示范 → BC → PPO 微调 → 独立评估（每条命令退出码 0 才继续）

# 3.5.1 寻路（v2 新任务；本轮实测 5/5 success 的完整链路见 docs/RL_TASKS.md）
.venv/bin/python -B -m mc_rl.imitation collect --base-url http://127.0.0.1:8890 \
  --task navigate --run-dir runs/demos-nav --episodes 40 --max-steps 80 --seed 3000
.venv/bin/python -B -m mc_rl.imitation train --dataset runs/demos-nav/demonstrations.npz \
  --run-dir runs/bc-nav --epochs 200 --batch-size 64 --learning-rate 0.001 --seed 42
.venv/bin/python -B -m mc_rl.evaluate --task navigate --model runs/bc-nav/bc_policy.zip \
  --run-dir runs/eval-bc-nav --episodes 5 --seed 42
node ../tools/start-rl-training.mjs --task navigate --resume runs/bc-nav/bc_policy.zip \
  --run-dir runs/ppo-nav --total-timesteps 2048 --walltime-seconds 1200 \
  --checkpoint-freq 256 --device cpu --num-threads 1
.venv/bin/python -B -m mc_rl.evaluate --task navigate --model runs/ppo-nav/final.zip \
  --run-dir runs/eval-ppo-nav --episodes 5 --seed 42

# 3.5.2 打斗（v1 链路保留；v2 未重训，质量结论仍是旧数字，见 docs/KNOWN_GAPS.md §4.3）
.venv/bin/python -B -m mc_rl.imitation collect --base-url http://127.0.0.1:8890 \
  --task duel --stage stationary --run-dir runs/demos-duel --episodes 48 --max-steps 80 --seed 2000
.venv/bin/python -B -m mc_rl.imitation train --dataset runs/demos-duel/demonstrations.npz \
  --run-dir runs/bc-duel --epochs 250 --batch-size 128 --learning-rate 0.001 --seed 42
.venv/bin/python -B -m mc_rl.evaluate --task duel --stage stationary \
  --model runs/bc-duel/bc_policy.zip --run-dir runs/eval-bc-duel --episodes 5

# 3.5.4 带安全层评估（打斗最终交付口径；安全层=教师朝向+非攻击步举盾）
.venv/bin/python -B -m mc_rl.guard --model runs/dagger-duel-v10-1500/round-1/bc/bc_policy.zip \
  --episodes 50 --seed 700 --stage pursuit --run-dir runs/eval-guard-700

# 3.5.3 BC 误差累积时用 DAgger 纠偏（learner 跑、教师标注、聚合重训）
.venv/bin/python -B -m mc_rl.dagger --base-url http://127.0.0.1:8890 \
  --dataset runs/demos-duel/demonstrations.npz \
  --model runs/bc-duel/bc_policy.zip --run-dir runs/dagger-duel \
  --task duel --stage stationary --rounds 2 --episodes-per-round 30 --max-steps 40
```

训练/评估与桥是**独占**的：同一时刻只能有一个 Gym 客户端持有 owner，第二个客户端
会得到 409。客户端崩溃后 owner 不会自动过期；确认身体已停后重启训练桥。
`navigate` 出现掉落（y<79）后，重置会先显式重生再检查 readiness——这是 v2 修复的
路径，旧桥遇到死亡会直接 503。

## 5. 自托管 judge（可选，v1/systemone）

planner 的 `--judge` 需要一个 typed-decision 服务；本仓库自带一个开源自托管实现
（`judge/`，基于 [open-alternative-jev](https://github.com/ikermoel/open-alternative-jev)），
它读取选项位置的 logits，返回真实概率而不是生成文本。

```bash
# 一次性安装（macOS/Linux）
uv venv judge/.venv --python 3.11
uv pip install --python judge/.venv/bin/python -e "judge[so1]" pytest

# 启动（小模型起步；32GB 统一内存可换 4B）
node tools/start-judge.mjs --model Qwen/Qwen2.5-0.5B-Instruct --device mps --port 8791 --warmup

# 让 planner 使用它（shadow：只记录，不决定动作）
cd planner
MC_JUDGE_PROTOCOL=typed MC_JUDGE_BASE_URL=http://127.0.0.1:8791 \
MC_JUDGE_MODEL=Qwen/Qwen2.5-0.5B-Instruct MC_JUDGE_ENDPOINT=v1/systemone \
MC_JUDGE_MODE=shadow MC_JUDGE_ALLOW_AUTO=0 \
.venv/bin/python -B -m mc_planner.daemon --base-url http://127.0.0.1:8766 \
  --env-file .env --checkpoint runs/live-coordinator.json --judge
```

规则：`shadow` 只记录 judge 与最终执行的差异；`auto` 需要 `MC_JUDGE_ALLOW_AUTO=1` 加校准
（`MC_JUDGE_CALIBRATION_TEMPERATURE/THRESHOLD`）并通过规格 §9.2 的离线 gates，默认关闭。
`--backend rule` 是无模型的确定性回退（测试用）。

## 4. 回归与验收

```bash
# Node（含 TypeScript 构建、调度/技能/协议/RL 契约测试）
cd executor && npm test

# planner
cd planner && .venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# rl（使用 fake bridge，不代表游戏战绩）
cd rl && MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v

# 工具
node tools/setup-rl-server.test.mjs
node tools/start-planner-dsh.test.mjs
```

跨语言真实 HTTP（内存游戏夹具：真实 TS 桥 + 真实 Python 协调器，动作为内存、模型为
mock HTTP）：

```bash
# 终端 A
cd executor && npm run build && mkdir -p ../planner/runs
node dist/test/fixtures/coordinatorServer.js "$PWD/../planner/runs/http-ready.json"

# 终端 B
cd planner
MC_INTEGRATION_READY="$PWD/runs/http-ready.json" .venv/bin/python -B -m pytest tests/test_http_chain.py -q -p no:cacheprovider
```

一键回归（Node/planner/RL/tools 全部套件，结果写 `validation/verification-summary.json`）：

```bash
node scripts/verify-all.mjs            # 全部；--only executor / --skip-slow 可裁剪
```

实服验收（需要活着的 1.21.6 世界与主人账号）：

```bash
node tools/verify-advanced-live.mjs            # 只读 + 独立计划；--allow-mutations 才发 cancel/fault
node tools/verify-rl-live.mjs                  # RL 协议；--allow-rcon-kill 才执行致死测试
```

bot-only 技能验收（无需主人，RCON 场景搭建 + 独立计划，证据写
`validation/live-skill-acceptance.json`）：

```bash
# executor 已在本机 8766 运行；.server 已 setup 并启动
node scripts/live-acceptance.mjs               # 12 场景：合成/放置/装备/采矿/采集/战斗/建屋
node scripts/live-acceptance.mjs --skip-combat --skip-build
node scripts/live-acceptance.mjs --only-build  # 只重跑小屋
```

隔离技能验收需要让确定性战斗计划不被优先级 0 的自卫反射抢占，可在**测试终端**设置
`MC_DISABLE_REFLEX=1` 启动 executor；这是测试专用开关，不属于产品配置，生产不要设置。
反射本身的触发/优先级由单元测试覆盖（`test/runtime/reflex.test.ts`）。

## 5. 停止与故障处理

- 正式游戏"停"由主人发送（推进意图版本）；必要时取消已知 task/plan 并查询唯一终态。
- `STOP_TIMEOUT` 先检查真实原生操作与插件 idle，**不要**用 `POST /fault/clear`
  循环掩盖；停止未确认时不得交接身体。
- `POST /fault/clear` 只有在 current/handover/队列/原生操作/stop-adapter 全空且插件
  idle 时才返回 200，否则 409 + reasons。
- 计划迟到 409：session/intent 或 `expiresAt` 已变，旧计划应失败；不要靠重试换新身份。
- 模型 401 查配置；429 按 Retry-After 与剩余 deadline 退避，重试共享同一预算。
- RL 训练：Ctrl+C 交给 Python finally 保存并 stop；不要在写 ZIP 时强杀进程。
