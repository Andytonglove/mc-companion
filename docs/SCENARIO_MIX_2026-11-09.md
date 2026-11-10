# 多v多场景随机化（2026-11-09）

## 问题

当前 K=2 训练场景是固定的：

- 固定 2 个僵尸（HP 8/20）；
- 固定位置、固定竞技场、固定永久夜晚；
- 队友是被动 bot，不会打；
- 只有 20 局 oracle BC 示范。

这确实容易过拟合：策略可能只学会“这个固定场景的固定解法”，而不是“多目标战斗”。

## 已加入的让步

### 混合敌人类型

bridge 新增 `MM_TARGET_TYPES`，按目标槽逐個指定：

```bash
MM_TARGETS=3
MM_TARGET_TYPES=zombie,skeleton,spider
MM_TARGET_HEALTHS=8,14,20
```

已支持/建议的敌人：

| 类型 | 作用 |
|---|---|
| `zombie` | 慢速近战，基础压力 |
| `skeleton` | 远程，迫使接近/躲箭 |
| `spider` | 快速，测试追击和优先目标 |
| `husk` | 高血近战，测试持续输出 |
| `creeper` | 爆炸，后期单独加（会改变奖励/安全约束） |

### 队伍规模

- `MM_ALLY_DISABLE=1`：**1v2**（学习 bot 单挑 2 敌）；
- 默认：**2v2**（学习 bot + 队友）；
- `MM_TARGETS=3` + ally：**2v3**；
- `MM_TARGETS=3` + `MM_ALLY_DISABLE=1`：**1v3**。

### 主动队友

新增 `MM_ALLY_ATTACK=1`：队友会朝最近敌人移动，进入 3.2 格后攻击（1.1s 间隔）。

- 之前队友是纯被动，2v3 其实只是“1 个学习 bot + 一个站桩目标”；
- 现在 2v3 至少有真实的友军输出和敌方仇恨分配；
- 但它仍是**脚本队友**，不是学习策略；真正的 2v3 协作还需要队友策略/self-play。

### 场景池

新增 `tools/start-scenario-pool.mjs`，默认 4 个场景：

| arena | 场景 | 目标 | 队友 |
|---:|---|---|---|
| 0 | 1v2 僵尸 | zombie+zombie, HP 8/20 | 无 |
| 1 | 1v2 混合 | zombie+skeleton, HP 8/20 | 无 |
| 2 | 2v2 混合 | zombie+skeleton, HP 8/20 | 主动 |
| 3 | 2v3 混合 | zombie+skeleton+spider, HP 8/14/20 | 主动 |

启动：

```bash
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs
ARENA_BASE_TCP=8912 MM_SERVER_PORT=25568 MM_RCON_PORT=25577 \
MM_RCON_PASSWORD_PATH=.server-rl2/server.properties \
node tools/start-scenario-pool.mjs
```

已实测 4 个 arena 同时 reset：

- 8912：zombie+zombie，无 ally；
- 8913：zombie+skeleton，无 ally；
- 8914：zombie+skeleton，有 ally；
- 8915：zombie+skeleton+spider，有 ally；
- 主动 ally 会从 `(2997.5,-0.5)` 向目标移动。

## 训练分布建议

### 训练集

至少覆盖：

- 1v2：zombie+zombie、zombie+skeleton；
- 2v2：zombie+skeleton、zombie+spider；
- 2v3：zombie+skeleton+spider、zombie+husk+skeleton；
- 1v3：zombie+skeleton+spider（少量）。

### 留出验证集

**不要用训练场景评估**。留出：

- 1v2 skeleton+spider（没见过的组合）；
- 2v3 husk+skeleton+spider（没见过的组合）；
- 2v4 或 1v4（容量允许时）。

每个场景单独报 wins / selfHP / targetMasked / 友伤 / TTK，不能只看总平均。

### 随机化维度

| 维度 | 建议 |
|---|---|
| 敌人数量 | 2–4，按课程逐步加 |
| 敌人类型 | 每次从池中抽 2–4 个，不重复过多 |
| 敌人 HP | 6–20，低血/满血混合 |
| 初始位置 | 目标/队友/学习 bot 加 ±2–3 格抖动 |
| 队友 | 无/脚本主动，后期学习队友 |
| 竞技场 | 至少 2 种尺寸/掩体布局 |
| 装备 | 先固定铁剑+盾，后期换武器/护甲 |

## 训练流程（下一阶段）

1. **重收 BC demos**：按场景池分别收 20–30 局（至少覆盖 1v2、2v2、2v3），不要只用原来的 K=2 固定场景。
2. **BC 冷启动**：target head + 攻击/移动头；K=2 旧权重只作为初始化，不当作最终。
3. **PPO 混合场景**：`SubprocVecEnv` 接 4 个不同 bridge（场景池），每 2k–4k 步评估一次。
4. **场景级评估**：每个训练场景 + 留出场景各 50 种子；报告每场景，而不是只报总 wins。
5. **课程**：先 1v2/2v2，稳定后加 2v3；不要一上来 2v4。
6. **队友**：脚本主动队友先作为 baseline；后续再考虑学习队友/self-play。

## 注意

- 当前 `TargetLockEnv` 的 target 槽固定 4 个，动作 target 头固定 5；敌人数量 1–4 都能容纳。
- 场景池是**每个 bridge 固定一个场景**；真正的“每 episode 随机类型/数量/位置”还需要 bridge 支持 reset 时动态 `targets/types/positions`，这是下一步代码改动。
- 1v2 没有队友时，`allyAttackAttempts` 永远 0；友伤约束只在有 ally 的场景有意义。
- 2v3 的脚本队友不是策略，不能宣称“多智能体协作已解决”。

## 产物

- `tools/multi-mob-bridge.mjs`：`MM_TARGET_TYPES`、`MM_ALLY_ATTACK`、主动 ally。
- `tools/start-scenario-pool.mjs`：4 场景默认池。
- 场景池测试：4 arena 独立 reset 通过。
