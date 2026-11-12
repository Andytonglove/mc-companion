# 通用 NvN 架构（2026-11-12）

## 现状缺口

- 2v2 bridge 固定 A1/A2/B1/B2；A1 learner，其余脚本；
- obs 334 = 102 + 4×58；target 头 5；
- 4 槽最多 3 敌人 + 1 队友：2v2/2v3 够，3v3 不够；
- 1v1 2-bot 与 2v2 N-bot 是两套独立环境；
- 没有可变队伍规模、可变队友/对手策略、可变 loadout。

## 推荐总体方案

```text
动态 roster bridge
  + 实体 token 观测（attention）
  + pointer target head
  + 全 bot 共享策略 selfplay
  + 课程/对手池
```

### 1. Bridge：动态 roster

不要写死 `A1/A2/B1/B2`，改用配置：

```js
reset({
  teams: {
    A: [{ id: 'A1', controller: 'learner' }, { id: 'A2', controller: 'scripted' }],
    B: [{ id: 'B1', controller: 'frozen', checkpoint: '...' }],
  },
  maxEntities: 7,
  loadouts, healths, distance
})
step({ A1: [8], A2: [8], ... })
  -> { obs: { A1: ... }, entities: { A1: ... }, targetMask: {...} }
```

- controller 支持 learner / scripted / frozen；
- 每个 bot 的 target 槽 = 除自己外的所有实体（敌人+队友），队友 mask；
- reset 可改队伍规模、出生点、血量、装备；
- 一个 bridge 管一个 arena，Python 侧统一收 dict。

### 2. 观测：实体 token，不继续堆 4 槽

当前 flatten 4 槽 334 只能到 2v3。两种选择：

| 方案 | 适合 | obs | target |
|---|---|---|---|
| 固定最大 K 槽 + mask | 先支持到 4v4/5v5 | K=7：**577**；K=9：**739** | K+1 离散 |
| 实体 attention + pointer | 真正任意 N | 不随 N 线性膨胀 | 对实体 softmax |

固定 K 公式：

```text
obs = 7(self) + K*23(slot) + 3(team) + K*58(type)
K=4 -> 334
K=5 -> 415（3v3）
K=7 -> 577（4v4）
K=9 -> 739（5v5）
```

推荐落地顺序：

1. 先做 **固定 K=7 + mask**，覆盖 1v1..4v4；实现简单，能直接复用 RecurrentPPO；
2. 再换 **实体 token + attention + pointer**，支持任意 N，泛化更好。

### 3. 策略：全 bot 共享参数

- 一个 policy 控制所有 learner bot（参数共享）；
- obs 加 role/team/队伍规模 embedding；
- target head：
  - 固定 K 方案：`MultiDiscrete([K+1, ...])`，mask 队友/死亡/空槽；
  - 通用方案：pointer/attention 对合法实体 softmax，天然支持任意 N。
- 不要给每个 bot 单独一个模型；NvN 下样本效率和泛化都更差。

### 4. 训练：课程 + selfplay + 对手池

- 课程：1v1 → 1v2 → 2v2 → 2v3 → 3v3 → 4v4；
- 每局随机队伍规模、队友/对手 controller、loadout、距离、血量；
- 双方都学习（shared policy selfplay），同时保留 frozen checkpoint 池；
- 奖励：
  - 对敌伤害；
  - 己方/队友受伤惩罚；
  - 友伤惩罚；
  - 胜/负；
  - 团队共享 reward + 可选每 bot credit。
- 初始策略：scripted teacher → BC → 低 lr PPO。纯 from-scratch 2v2 10k 已证明 0/50，不要重复。

### 5. 评估矩阵

每个配置独立评估，不能只报一个总胜率：

```text
1v1, 1v2, 2v2, 2v3, 3v3, 4v4
vs scripted / vs frozen pool / selfplay
50–100 种子
```

指标：团队胜率、友伤、平均 HP、击杀、超时率。

## 实施阶段

### P0：2v3（4 槽，现有 obs 够）

- 把 bridge 泛化到 2v3；
- 现有 334 模型可直接试跑，但需要重新训练/BC；
- 验证 target slot 到 3 个敌人 + 1 队友。

### P1：固定 K=7（4v4）

- 新 obs 577、target 8；
- 动态 roster bridge；
- scripted teacher → BC → 低 lr PPO；
- 1v1..4v4 课程。

### P2：attention + pointer

- 实体 token encoder；
- pointer target head；
- 任意 N、支持 5v5；
- 与 P1 共享 bridge/训练框架。

### P3：league/selfplay

- 对手池、checkpoint 采样、ELO；
- 双方学习；
- 评估矩阵 + holdout。

## 不建议

- 直接把 4 槽扩到 4 槽以上只改维度：target 头仍是固定槽，换队伍规模会错位；
- 继续从零 2v2 大步 PPO：10k 已 0/50；
- 每 bot 一个模型：NvN 组合爆炸；
- 只报单一 2v2 胜率就宣称 NvN。

## 结论

**最好方案**：动态 roster bridge + 实体 attention + pointer target + 共享策略 selfplay。  
**最省力的第一步**：固定 K=7（4v4）+ mask + target 8 + 动态 bridge，先打通 1v1..4v4，再换 pointer。
