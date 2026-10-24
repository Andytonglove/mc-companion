# mc-companion

Minecraft Java **1.21.6** 中文陪玩 Bot：Node/TypeScript 负责实时游戏控制、规则、
十三项确定性技能、唯一身体调度与 HTTP 桥；Python 负责常驻可靠协调、LLM 规划与可选
judge；另有完全隔离的结构化战斗 RL（Gymnasium + SB3 PPO，含真实示范采集、行为克隆、
PPO 微调与独立种子评估）。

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

## 状态

本仓库的构建/测试结果与真实服务器验收结果分开记录：前者可重跑，后者依赖本机
Minecraft 1.21.6 服务端与（部分场景）真人主人账号。见 `validation/` 与
`docs/KNOWN_GAPS.md`。
