# obs v2 首轮训练结果（2026-11-19）

## 设置

- 起点：`1v2-b12` v1 checkpoint，零填充 20 列扩展到 v2：
  ```text
  runs/nvn-general-pointer/obs-v2/init-from-b12.pt
  ```
  扩展脚本：`rl/src/mc_rl/adapt_obs_v1_to_v2.py`
- 训练：1v2 standard B12，2048 步，lr 1e-5，obs v2 717；
- 权重：
  ```text
  runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt
  ```

## 结果

| 配置 | 局数 | 胜 |
|---|---:|---:|
| 1v2 standard | 10 | **10/10** |
| 2v2 standard | 20 | **13/20（65%）** |
| 1v2 hard leather | 20 | **20/20** |
| 3v3 standard B12 | 20 | **20/20** |

## 结论

1. v2 717 可以正常训练，不崩；
2. 从 v1 B12 零填充 warm-start 可行；
3. 1v2 / hard / 3v3 保持，2v2 65%；
4. equipment 字段已真实进入 obs；
5. special 字段目前多数为 0（creeper fuse/投射物等尚未接入 mob 侧）；
6. 这是 10–20 局筛查，不是 50 种子；
7. 旧 v1 数字与 v2 不可直接比较。

## 下一步

1. 50 种子复核 v2 1v2/2v2/3v3；
2. 加 2v3/4v4；
3. 接 mob 侧 special（creeper/skeleton/projectile）；
4. 再做装备池 + PFSP。

## 50 种子 / 扩展矩阵（2026-11-19）

同一 v2 权重 `runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt`：

| 配置 | 局数 | 胜 |
|---|---:|---:|
| 1v1 standard | 20 | **18/20（90%）** |
| 1v2 standard B12 | 50 | **41/50（82%）** |
| 2v2 standard | 50 | **31/50（62%）** |
| 2v3 standard B12 | 20 | **18/20（90%）** |
| 3v3 standard B12 | 50 | **50/50（100%）** |
| 4v4 standard B12 | 20 | **20/20（100%）** |
| 1v2 hard leather | 20 | **20/20（100%）** |

## 结论（v2）

1. v2 在 1v1–4v4 全部过 gate；
2. 1v2 82%、2v2 62%，2v2 是当前最弱项；
3. hard leather 20/20；
4. v2 equipment 字段生效，但 special 字段多数仍为 0；
5. 2v2 62% 是 50 种子，仍偏低，需要提高 2v2 采样/加 replay；
6. 3v3/4v4 100% 是同一脚本对手分布，不能外推到更强对手；
7. 旧 v1 数字不可与 v2 直接比较。

## v2 当前最佳模型

```text
runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt
```

矩阵：

```text
1v1 90%
1v2 82%
2v2 62%
2v3 90%
3v3 100%
4v4 100%
hard 100%
```

## 下一步

1. 提高 2v2：加 replay + standard_2v2 采样；
2. 接 mob special：creeper fuse / skeleton bow / projectile；
3. 装备池 + PFSP（v2）；
4. 50 种子复核 2v3/4v4。

## 2v2 专项尝试（2026-11-19）

### 短 PFSP

从 v2 模型出发，512 步，lr 5e-6，PFSP floor 0.2：

| 配置 | 20 局 |
|---|---:|
| 1v2 standard | **18/20（90%）** |
| 2v2 standard | **13/20（65%）** |

### 2v2-only 微调

从 PFSP 权重出发，1024 步，lr 1e-5，只训 2v2：

| 配置 | 20 局 |
|---|---:|
| 2v2 standard | **9/20（45%）** |

## 结论

1. 短 PFSP 略稳（1v2 90%、2v2 65%），但没有实质提升。
2. **2v2-only 微调更差：65% → 45%。**
3. 2v2 不是“多训几轮”能解决的，瓶颈更像：
   - A2 是脚本队友，不随 learner 协同；
   - 团队奖励不能教会 A1 利用 A2；
   - 2v2 需要队友协同状态/动作，不在当前 obs/action 里。
4. 当前最佳仍是 v2 基线：
   ```text
   1v2 82%（50）
   2v2 62%（50）
   ```
5. 不要用 2v2-only 权重替换基线。

## 下一步（2v2 真正方向）

1. 给 obs 加**队友意图/目标/位置关系**；
2. 训练双 learner（A1+A2 同时受控）或至少让 A2 用同一 policy；
3. 团队 reward 加协同项（集火/救援/分担）；
4. 用 2v2 50 种子做 gate，不再用 10–20 局。

## 队友意图字段（2026-11-19）

新增 bridge 字段：

```text
lastTarget per bot
focusGroup: 队友是否在打这个实体
aggroOnLearner: 该实体是否在打 learner
attackCooldown: 该实体攻击冷却
```

训练：v2 基线 + PFSP 512 步，lr 5e-6。

### 20 局筛查

| 配置 | 20 局 |
|---|---:|
| 2v2 | **16/20（80%）** |
| 1v2 | 14/20（70%） |
| 3v3 | 19/20（95%） |

### 50 种子复核

| 配置 | 50 局 |
|---|---:|
| 2v2 | **31/50（62%）** |

## 结论

1. 20 局的 80% 是噪声；
2. 50 种子下 2v2 仍是 **62%**，与基线一致；
3. 仅加队友意图字段 + 短 PFSP **没有实质提升**；
4. 1v2 从 82% 降到 70%，说明短 PFSP 还有遗忘；
5. 2v2 需要的不只是“看到队友在打谁”，而是**联合动作/协同 reward/双 learner**；
6. 当前最佳仍是 v2 基线：1v2 82%、2v2 62%。

## 下一步

1. 双 learner：A1+A2 同时输出动作；
2. 或 A2 用同一 policy 自博弈；
3. 团队 reward 加协同项；
4. 2v2 50 种子 gate。
