# N-bot（2v2/2v3）bridge 设计（2026-11-11）

## 现状

- 2-bot target-head 334 selfplay：8k best（vs 2k 44/50，vs 4k 45/50）。
- 12k 退化（42/50、42/50）；8k 保留。
- 2v2/2v3 仍无环境。

## 为什么不能复用当前 bridge

`selfplay-bridge` 只有 A/B 两个 bot：

- target 头槽 1 = 对手；
- B 只作为 frozen 或脚本；
- obs 只有 A/B 两份。

2v2/2v3 需要：

- 4–5 个 player bot；
- 每个 bot 的 obs 都要有 4 个实体槽（敌人+队友）；
- 每个 bot 的 target head 要能选不同敌人；
- 每 tick 同时收 N 个 action、返回 N 份 obs/reward。

## 设计

### Bridge

新文件 `tools/nbot-bridge.mjs`：

```text
bots: A1..An, B1..Bm
每 tick:
  actions = {A1: [...8], ..., Bm: [...]}
  apply each bot's target-lock action
  return {obsA1..obsBm, entitiesA1.., rewardA1..}
```

- 每个 bot 的 target 槽 1..4 映射到“非自己”的实体（按距离排序）；
- 队友标记 `isAlly`，target mask 排除队友；
- 每 bot 独立 lookAt 选中目标；
- 死斗结束条件：一队全灭或 max steps。

### Obs

每个 bot 仍是 **334**：

```text
102 target-lock（self + 4 slots + team）
+ 4×58 type vectors
```

- 4 个槽：最多 3 个敌人 + 1 个队友；
- 2v3 时 4 槽：3 敌人 + 1 队友；
- 3v3 需要扩到 5 槽 → obs 392（后续）。

### Env

`MultiBotTargetEnv`：

- learner = A1；
- A2/B1..Bm 由 frozen policy 或脚本控制；
- step 返回 A1 的 obs/reward；
- 评估：按队伍胜负，而不是单个 bot HP。

### 训练顺序

1. 2v2：A1 learner + A2 frozen teammate vs B1/B2 frozen。
2. 2v3：A1+A2 vs B1/B2/B3。
3. 队友/对手池多 checkpoint。
4. 最后才考虑同时训练多个 bot。

## 当前缺口

- N-bot bridge 未实现；
- 队友/对手 frozen policy 的 LSTM state 管理；
- 2v3 的 5 实体槽需要 obs 扩展；
- 队伍胜负奖励。

## 建议的下一步

先实现 **2v2 的最小版本**（A1 learner、A2/B1/B2 都 frozen），不要一上来做 2v3/3v3。  
2v2 跑通后，再把 B3 加入做 2v3。
