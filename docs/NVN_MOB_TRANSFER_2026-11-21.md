# B1 零样本迁移到单 mob（2026-11-21）

## 目的

验证玩家训练的 B1 717-d policy 能否直接打 mob，不改权重。

## 实现

- `rl/src/mc_rl/nvn_mob_env.py`
  - 复用 `tools/multi-mob-bridge.mjs`（1 bot + K mobs）；
  - 把 40-d 原始 obs + entities 重新打包成 717-d v2 obs；
  - mob `kind` 从实体名（zombie/skeleton/creeper）填入 archetype；
  - 动作映射：
    - B1 target slot -> bridge `targetId`；
    - B1 7 个动作头 -> bridge 8 头（yaw/pitch 用 assist 默认）。
- `rl/src/mc_rl/eval_nvn_mob.py`：
  - 加载 B1 adapter/权重；
  - A1 identity；
  - deterministic eval。

## 结果（10 局筛查）

| mob | 结果 |
|---|---:|
| zombie | **9/10** |
| skeleton | **9/10** |
| creeper | **5/10** |

## 结论

1. B1 对 zombie/skeleton **零样本迁移成功**（90%）。
2. 说明 v2 的 type archetype 对 mob 有效。
3. creeper 5/10 不能当真实 creeper 结果：
   - `multi-mob-bridge` 用 `NoAI:1b` 生成目标；
   - creeper 不会靠近/引爆；
   - 只是“打静止 creeper”。
4. 这是单 mob、10 局筛查，不是 50 种子。
5. 没有做 mixed team。

## 下一步

1. 给 creeper 打开 AI/爆炸逻辑；
2. 1v2 zombie+skeleton；
3. 1v2 player+zombie；
4. 再扩到 2v2/3v3 mixed；
5. 全部 50 种子后再下结论。

## 真实 AI mob（2026-11-21）

`multi-mob-bridge` 新增 `MM_MOB_AI=1`，关闭 `NoAI/NoGravity`。

| mob（AI） | 10 局 |
|---|---:|
| zombie | **10/10** |
| skeleton | **10/10** |
| creeper | **8/10** |

对比 NoAI：

| mob | NoAI | AI |
|---|---:|---:|
| zombie | 9/10 | 10/10 |
| skeleton | 9/10 | 10/10 |
| creeper | 5/10 | 8/10 |

结论：

1. B1 对会移动的 zombie/skeleton 仍然强；
2. 会动的 creeper 8/10，说明爆炸/接近不是完全没处理，但仍需专项评估；
3. 仍是单 mob、10 局筛查。

## 1v2 mixed 阻塞

尝试 `MM_TARGETS=2`（zombie+skeleton / 2 zombie）：

```text
RuntimeError: target 1 entity id missing (entities=3)
```

- 多目标 spawn 后，bridge 找不到第二个 target 的 entity id；
- 这是 `multi-mob-bridge` 的多目标初始化问题，不是模型结果；
- 1v2 mixed 暂未得到结果。

### 下一步

1. 修 multi-mob-bridge 多目标 spawn/entity id 映射；
2. 再做 1v2 zombie+skeleton；
3. 再做 player+mob；
4. 50 种子。

## 1v2 mixed（2026-11-21）

### 修复

多目标 spawn 失败原因：

- `MM_MOB_AI=1` 时 summon 使用 `NoGravity:0`；
- 第二个 mob 在查找 entity id 前已经下落；
- 仍按 `y > 90` 查找，导致 `target 1 entity id missing`。

修复：

- summon 阶段始终 `NoGravity:1b`；
- 找到 entity id 后再 `data merge {NoGravity:0b}`；
- 单目标行为不变。

### 结果（10 局筛查）

| 配置 | 结果 |
|---|---:|
| 1v2 两个 zombie（AI） | **8/10** |
| 1v2 zombie + skeleton（AI） | **8/10** |

### 结论

1. B1 对 1v2 mixed mob 零样本可打到 80%；
2. 多目标 bridge 已修复；
3. 仍是 10 局筛查；
4. 下一步 50 种子 + player+mob。

### 下一步

1. 1v2 mixed 50 种子；
2. player + zombie / player + skeleton；
3. 2v2 2 bots vs mobs；
4. 再考虑 mob 专项训练。

## 1v2 mixed 50 种子（2026-11-21）

配置：zombie + skeleton，AI，单 bot 对两 mob。

| seed block | 结果 |
|---|---:|
| 1109000–1109024 | 22/25 |
| 1110000–1110024 | 20/25 |
| 合计 | **42/50（84%）** |

结论：

- B1 零样本 1v2 mixed mob 84%；
- 比 10 局筛查的 8/10 更稳；
- 2 zombie 目前只有 8/10 筛查，没有 50 种子；
- 仍不是 NvN：这是 1 bot vs 2 mobs，不是 player+mob。

## 下一步

- player + zombie 需要 NvN bridge 支持 mob 实体；
- 2v2 mixed 需要多 learner + mob；
- 先决定是否扩展 NvN bridge，还是先做 2 zombie 50 种子。

## 2 zombie 50 种子（2026-11-22）

| seed block | 结果 |
|---|---:|
| 1111000–1111024 | 23/25 |
| 1112000–1112024 | 23/25 |
| 合计 | **46/50（92%）** |

## 当前 mob 矩阵（B1 零样本）

| 配置 | 结果 |
|---|---:|
| zombie 1v1 AI | 10/10 |
| skeleton 1v1 AI | 10/10 |
| creeper 1v1 AI | 8/10 |
| 2 zombie 1v2 AI（50） | **46/50（92%）** |
| zombie+skeleton 1v2 AI（50） | **42/50（84%）** |

结论：

- B1 零样本 mob 矩阵已经完整；
- 同质 mob 数量泛化 92%；
- 异质混合 84%；
- 下一步是 player+mob / 2v2 mixed，需要 NvN bridge 支持 mob。

## player + mob（2026-11-22）

新增 multi-mob bridge 选项：

```text
MM_ALLY_ENEMY=1
```

把原本的 ally bot 变成敌方玩家：

- 玩家 bot：iron sword + shield，脚本攻击 learner；
- 同时保留 1 个 AI mob；
- learner 目标槽可以选玩家或 mob。

### 结果（10 局筛查）

| 配置 | 结果 |
|---|---:|
| 1 player + zombie | **8/10** |
| 1 player + skeleton | **10/10** |

### 结论

1. B1 零样本可打 **player + mob** 混编；
2. 这是 1 learner vs 1 scripted player + 1 mob；
3. 不是 2v2 NvN，也不是两个 learner；
4. 10 局筛查，未做 50 种子；
5. 敌方玩家是脚本 bot，不是人类玩家。

### 下一步

1. player+mob 50 种子；
2. 1v2 两个玩家 + mob；
3. 2v2 mixed（需要 NvN bridge 多 learner + mob）。

## player + zombie 50 种子（2026-11-22）

| seed block | 结果 |
|---|---:|
| 1113000–1113009 | 8/10 |
| 1115000–1115019 | 17/20 |
| 1116000–1116019 | 18/20 |
| 合计 | **43/50（86%）** |

player + skeleton 只有 10 局筛查：

```text
10/10
```

## 结论

- B1 零样本 player+mob 86%（50 种子，player+zombie）；
- player+skeleton 10/10 但未 50 种子；
- 敌方玩家是脚本 bot，不是人类；
- 仍是 1 learner vs 1 player + 1 mob，不是 2v2；
- bridge 每 20 局左右会出现实体累积/超时，需要重启 bridge 分段跑。

## 下一步

1. player+skeleton 50 种子；
2. 两个玩家 + 1 mob；
3. 2v2 mixed 需要 NvN bridge 多 learner + mob。

## player + skeleton 50 种子 / player + 2 zombie（2026-11-22）

### player + skeleton

| seed block | 结果 |
|---|---:|
| 1113000–1113009 | 10/10 |
| 1117000–1117019 | 20/20 |
| 1118000–1118019 | 19/20 |
| 合计 | **49/50（98%）** |

### player + 2 zombie（10 局筛查）

```text
10/10
```

## 当前 player+mob 结果

| 配置 | 结果 |
|---|---:|
| player + zombie | 43/50（86%） |
| player + skeleton | 49/50（98%） |
| player + 2 zombie | 10/10（10局） |

## 结论

1. B1 零样本对“脚本玩家 + 1–2 mob”非常强。
2. 仍不是 2v2 NvN：
   - 1 learner；
   - 1 scripted player；
   - 1–2 mobs。
3. 敌方玩家是脚本 bot。
4. 结果说明 v2 的 entity type/pointer 泛化不只是同分布。
5. 下一步双玩家+mob / 2v2 mixed 需要 NvN bridge 支持多 learner + mob。

## 2 players + mob（2026-11-22）

新增：

```text
MM_ENEMY2=1
```

第二个敌方玩家 bot：

- 与 `MM_ALLY_ENEMY` 配合；
- 两个脚本玩家 + 1 个 AI mob；
- learner 仍是单个 B1 policy。

### 结果

| 配置 | 结果 |
|---|---:|
| 2 player + zombie（50） | **48/50（96%）** |
| 2 player + skeleton（10） | **10/10** |

2 player + zombie 分块：

```text
9/10 + 20/20 + 19/20 = 48/50
```

## 结论

1. B1 零样本 1 vs **2 脚本玩家 + 1 mob** 到 96%。
2. 这比“1 player + mob”更难，但结果没有掉。
3. 仍是 1 learner vs scripted enemies：不是 2v2，也不是双 learner。
4. 敌方玩家是脚本 bot。
5. 说明 B1 的 pointer/type 泛化对多敌方玩家 + mob 有效。
6. 下一步的剩余缺口是 **多 learner + mob 的 2v2/3v3**。
