# 通用 pointer 从零课程：首轮结果（2026-11-17）

## 设置

- 架构：`RecurrentEntityPointerPolicy`（entity attention + LSTM + pointer，577/7/target 8）；
- 初始化：`scratch_1v1_passive` 随机初始化，后续阶段 warm-start 自己的权重；
- 不使用 teacher/BC/DAgger；
- 每阶段短评估，不是最终 50 种子。

## 结果

| 阶段 | 训练步数 | 评估 | 备注 |
|---|---:|---:|---|
| 1v1 passive | 2048 | **20/20** | 随机初始化 |
| 1v1 standard | 512 | **4/5（80%）** | 从 passive 升级 |
| 1v2 B8 | 1024 | **5/5** | chase/none/4.5 |
| 1v2 B10 | 1024 | **5/5** | standard/leather/4.0 |
| 1v2 B12 | 1024 | **8/10（80%）** | standard/default/3.5 |

## 结论

1. **同一 pointer 架构、无 teacher**，可以走完：
   ```text
   1v1 passive -> 1v1 standard -> 1v2 B8 -> B10 -> B12
   ```
2. 1v2 B12 达到 **8/10**，说明“从零课程 + 通用 pointer 架构”在这条链上是可行的初证。
3. 这是 5–20 局筛查，不是 50 种子；不能当最终成绩。
4. 2v2 阶段尝试时 RCON/环境卡住，未完成，不能声称 2v2 已通过。
5. 与 A mixture（1v2 48%）相比，这条从零链的 B12 评估更高，但样本量小，需 50 种子确认。

## 注意事项

- `1v1 standard` 4/5 只过 70% gate 边缘；
- `1v2 B12` 8/10 若 50 种子掉到 40% 以下，仍算失败；
- 2v2/2v3 是通用模型必须补的，不然只是 1v1/1v2 专用；
- RCON timeout 是环境问题，不是模型失败。

## 下一步

1. 用 **50 种子**重评 1v1 standard、1v2 B12；
2. 补 2v2、2v3 B12；
3. 若 2v2/2v3 掉点，说明“从零链”过拟合 1v2，需要 replay/混合采样；
4. 若 50 种子仍稳定，则这是单架构通用 NvN 的第一条可行证据。

## 产物

- `rl/runs/nvn-general-pointer/1v1-standard-512/`
- `rl/runs/nvn-general-pointer/1v2-b8/`
- `rl/runs/nvn-general-pointer/1v2-b10/`
- `rl/runs/nvn-general-pointer/1v2-b12/`
- 2v2：`rl/runs/nvn-general-pointer/2v2/`（未完成）

## 50 种子复核（2026-11-18）

使用同一个 `1v2-b12` pointer 权重（`runs/nvn-general-pointer/1v2-b12/policy.pt`），不再训练：

| 配置 | 50 种子 | 说明 |
|---|---:|---|
| 1v1 | **49/50（98%）** | zero-shot |
| 1v2 B12 | **44/50（88%）** | 训练链目标 |
| 2v2 | **37/50（74%）** | zero-shot，含 A2 队友 |
| 2v3 B12 | **47/50（94%）** | zero-shot，含 A2 队友 |

Gate：

```text
1v1 ≥70%      PASS
1v2 B12 ≥40%  PASS
2v2 ≥60%      PASS
2v3 B12 ≥70%  PASS
```

## 结论（更新）

1. **同一个 pointer 权重**，无 teacher/BC，通过全部 50 种子 gate。
2. 训练链只覆盖 1v1/1v2，2v2/2v3 是 **zero-shot 泛化**。
3. 架构级目标初步成立：
   ```text
   RecurrentEntityPointerPolicy
   entity attention + LSTM + pointer
   577 obs / 7 槽 / target 8
   ```
4. 1v2 88%、2v2 74%、2v3 94%、1v1 98% 是当前最好单模型结果。
5. 2v2 74% 仍低于 63% anchor 的 63? 不，74% 更高；但 2v2 是 577 环境，和 334 anchor 不同环境。
6. 仍需独立环境/更多种子复核；不能外推到 3v3/4v4/满血 1v2。

## 剩余风险

- 2v2 74% 是 50 种子，但 2v2 对局环境与 334 anchor 不同；
- 1v2 88% 高得异常，需换种子块/对手行为复核；
- 2v3 94% 是 B12 课程档，不是满血；
- 同一权重对 2v2/2v3 是 zero-shot，没有在这些配置上训练；
- 3v3/4v4 未测；
- RCON 偶发 timeout，长评估要分段。

## 独立种子块 + 3v3/4v4 复核（2026-11-18）

同一 `1v2-b12` 权重，零训练：

| 配置 | 种子 | 胜 | 备注 |
|---|---|---:|---|
| 1v2 B12 | 897000–897049 | **37/50（74%）** | 独立块，低于前一块 88% |
| 2v2 | 898000–898049 | **40/50（80%）** | 独立块 |
| 3v3 B12 | 899000–899019 + 901000–901029 | **50/50（100%）** | zero-shot |
| 4v4 B12 | 900000–900019 + 902000–902029 | **49/50（98%）** | zero-shot |

## 结论（再次更新）

1. 1v2 独立块 74%，前一块 88% → 存在明显种子方差，但都 >40% gate。
2. 2v2 独立块 80%，比前一块 74% 更高，说明 2v2 稳定在 74–80%。
3. **3v3 / 4v4 同权重 zero-shot 到 100% / 98%**，架构泛化能力初步成立。
4. 这是 B12 课程档、脚本 B、脚本 A2/A3/A4；不是满血、不是更强对手。
5. 不能因为 3v3/4v4 zero-shot 高就宣称“任意 N 已解决”；5v5+、不同装备/行为未测。

## 当前最佳单模型

```text
RecurrentEntityPointerPolicy
runs/nvn-general-pointer/1v2-b12/policy.pt
```

| 配置 | 最好/独立 |
|---|---:|
| 1v1 | 49/50 |
| 1v2 B12 | 44/50 / 37/50 |
| 2v2 | 37/50 / 40/50 |
| 2v3 B12 | 47/50 |
| 3v3 B12 | 50/50 |
| 4v4 B12 | 49/50 |

## 下一步

1. 用 hard B（aggressive/iron/2.8）测 3v3/4v4；
2. 测 5v5（需要 max slots >7，当前 obs 只支持 7 个其他实体）；
3. 换不同对手行为/装备的 held-out 池；
4. 用 100 种子确认 3v3/4v4；
5. 满血 1v2/2v3 仍作为单独失败项。

## Hard B 泛化（2026-11-18）

同一 `1v2-b12` 权重，对手改为：

```text
B behavior = aggressive
B gear = iron
distance = 2.8
B HP = 12
```

| 配置 | 20 种子 |
|---|---:|
| 3v3 B12 hard | **6/20（30%）** |
| 4v4 B12 hard | **6/20（30%）** |

标准 B：

| 配置 | 50 种子 |
|---|---:|
| 3v3 B12 standard | 50/50（100%） |
| 4v4 B12 standard | 49/50（98%） |

## 结论

1. 标准脚本 B 下，3v3/4v4 zero-shot 很强；
2. **hard B（aggressive + 铁甲 + 近出生）下掉到 30%**；
3. 说明当前泛化主要是“同分布实体数量泛化”，不是“对手强度泛化”；
4. 模型没见过 aggressive/iron/近距离，属于 OOD；
5. 下一步应把 hard B 加入课程/微调，而不是继续只测标准 B。

## 下一步

1. 用 hard B 做 1v2/2v2/3v3 课程微调；
2. 训练时混合 standard + hard B，避免只适应标准脚本；
3. 5v5 需扩 max slots / obs；
4. 100 种子确认 standard 3v3/4v4。

## Hard B 课程微调（2026-11-18）

### 先测 teacher：hard 难度是否合法

用 scripted teacher 评估：

| 配置 | teacher |
|---|---:|
| aggressive / iron / 2.8 | **0/10** |
| aggressive / none / 3.5 | **10/10** |
| aggressive / leather / 3.2 | **10/10** |
| aggressive / iron / 3.2 | **0/10** |

结论：

- `aggressive + iron + 2.8` **teacher 都赢不了**，不是有效训练目标；
- `aggressive + leather + 3.2` 是 teacher 可赢的 hard 档，适合先做课程。

### 在 aggressive/leather/3.2 上微调

- 起点：`1v2-b12` pointer；
- 2048 步，lr 3e-5；
- 1v2 hard 评估：**20/20 + 30/30 = 50/50（100%）**。

### 但标准场景遗忘

| 配置 | 微调后 |
|---|---:|
| 1v2 hard（aggressive/leather/3.2） | 50/50（100%） |
| 2v2 standard | **10/20（50%）** |

- 微调前 2v2 standard 是 40/50（80%）；
- 说明 hard-only 微调造成 **灾难性遗忘**；
- 不能直接替换通用模型。

## 结论

1. hard B 不是“不能学”，而是 **iron/2.8 这档 teacher 都 0/10，场景不合法**。
2. 合法 hard 档 `aggressive/leather/3.2` 微调后 1v2 **50/50**。
3. 但 hard-only 微调把 2v2 从 80% 拉到 50%，发生遗忘。
4. 下一步必须 **standard + hard 混合训练**，而不是单独 hard 微调。
5. `iron/2.8` 只能作为“超难/不可赢”标记，不作为课程目标。
