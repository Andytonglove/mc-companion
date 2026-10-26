# mc-companion

Minecraft Java **1.21.6** 中文陪玩 Bot：Node/TypeScript 负责实时游戏控制、规则、
十三项确定性技能、唯一身体调度与 HTTP 桥；Python 负责常驻可靠协调、LLM 规划与可选
judge；另有完全隔离的任务化 RL（`mc-rl-v2`：打斗 `duel` + 寻路 `navigate`，
Gymnasium + SB3 PPO，含真实示范采集、行为克隆、PPO 微调与独立种子评估）。

本仓库是依据 `AGENT_REPRODUCTION_SPEC.md`（1359 行规格）从空目录重建的实现。
规格是行为的权威来源；`docs/INTERFACES.md` 固定跨模块签名。

## 目录

```text
executor/   Node/TS：调度器、13 技能、反射、HTTP 桥、RL 桥、测试
planner/    Python：常驻协调器（daemon）、模型客户端、目标校验、judge
rl/         Python：Gymnasium Env、PPO、示范采集、BC、评估
schemas/    跨语言 JSON Schema 与共享正反例（Node + Python 都消费）
tools/      服务器/训练启动器、RCON、DSH 启动器、实服验收脚本
docs/       接口图、运行手册、缺口说明
validation/ 已提交的验收证据（运行时会新增）
```

## 快速开始（本机，不含真实服务器）

```bash
# Node executor
cd executor
npm ci --cache ./.npm-cache
npm run typecheck && npm test

# Python planner
cd ../planner
python3.11 -m venv .venv        # 或 uv venv --python 3.11 .venv
.venv/bin/pip install --require-hashes -r requirements-dev.lock.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -B -m pytest tests -q -p no:cacheprovider

# Python RL（CPU）
cd ../rl
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-resolved-cpu.txt
MPLCONFIGDIR=$PWD/runs/mpl-cache .venv/bin/python -B -m unittest discover -s tests -v
```

完整启动顺序、端口与验收步骤见 [docs/RUNNING.md](docs/RUNNING.md)；
已知缺口与"未完成项"清单见 [docs/KNOWN_GAPS.md](docs/KNOWN_GAPS.md)。

## 边界

- 默认单 Bot、单主人、本机 loopback；正式陪玩与 RL 训练完全隔离（不同世界、账号、端口、密码）。
- LLM 只能生成"计划"，不能运行代码、控制台命令、RCON、鼠标或直接控制身体。
- 不能把 HTTP 202 当动作完成；未知副作用标记 `effectState=unknown` 且不自动重试。
- 训练成绩只统计模型独立输出动作的结果，脚本教师代打不计入模型成绩。

## 状态（本机实测，2026-10-24）

| 验收 | 结果 |
|---|---|
| executor 类型检查 + 构建 + 编译产物测试 | 通过；**417/417** 测试 |
| planner pytest | **553 passed, 3 skipped**（skip 为跨语言用例，需夹具） |
| 跨语言 HTTP（真实 TS 桥夹具 + 真实 Python 协调器） | **3 passed** |
| rl unittest（fake bridge） | **103 passed** |
| tools 自测 | **19 passed**（9 + 10） |
| 真实 1.21.6 专服，bot-only | **12/12 场景**：合成链、放桌、装备回读、采矿双证、采集、击杀、68 格小屋 |
| 反射线上 | selfDefense 触发并执行；selfPreservation `lava_escape`→`flee` |
| 隔离 RL 协议（真实训练服 + RCON 致死） | **15/15** |
| 真实模型 → 原子计划 → 执行 → 反馈 | 成功（`deepseek-flash`，$0.00034） |
| 自托管 judge（v1/systemone，so1 + Qwen0.5B） | 真实概率、shadow 模式可接入 |
| RL 训练链路（演示→BC→DAgger→PPO→评估） | 打斗静止僵尸 **10/10 kill**（PPO）；会还手僵尸：DAgger 策略 + 安全层 **150/150 kill、0 死亡**；combat（铁剑+盾+铁甲 vs 僵尸/苦力怕/骷髅/蜘蛛）**80/80、0 死亡** |
| RL 寻路任务（mc-rl-v2 `navigate`） | 脚本教师 8/9 局到终点；BC 与 BC→PPO 独立评估均 **5/5 success**（第一阶段中线可通课程） |

一键复跑：`node scripts/verify-all.mjs`（写 `validation/verification-summary.json`）。
实服技能验收：`node scripts/live-acceptance.mjs`（证据 `validation/live-skill-acceptance.json`）。
完整证据矩阵与真实模型/RL 实验记录见 [docs/REPRODUCTION_REPORT.md](docs/REPRODUCTION_REPORT.md)；
RL 任务契约与寻路 runbook 见 [docs/RL_TASKS.md](docs/RL_TASKS.md)。

这些数字是**本机观测值**，不是重跑保证；训练/RL 没有真实服务器成绩。已知缺口、未验证项
与本次修复过的真实缺陷见 `docs/KNOWN_GAPS.md`。
