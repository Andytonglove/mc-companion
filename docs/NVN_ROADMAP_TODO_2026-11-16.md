# 通用 NvN 长期 TODO / 实验路线（2026-11-16）

> 本文是长期执行清单。之后按阶段推进；不得跳过 gate。  
> 任何阶段结果都必须写回本文（状态、命令、产物、50/100 种子数字）。  
> 遇到问题先核对本文的 gate 和已知约束，再决定是否改路线。

## 0. 当前事实（基线）

| 项目 | 结果 | 产物 |
|---|---:|---|
| 2v2 flat + LSTM（63% 模型） | 189/300（63%） | `rl/runs/nbot-2v2-low-lr/policy.zip` |
| 2v2 SB3 BC（同数据，无 PPO） | 30/50（60%） | `rl/runs/nbot-2v2-rnn/controlA/rnn_bc.zip` |
| 2v2 自定义 flat BC（无 BPTT） | 9/50（18%） | `rl/runs/nbot-2v2-rnn/controlC/rnn_bc.pt` |
| 2v2 自定义 flat BC（BPTT） | 20/50（40%） | `rl/runs/nbot-2v2-rnn/controlC-bptt/rnn_bc.pt` |
| 2v2 pointer（BPTT） | 13/50（26%） | `rl/runs/nbot-2v2-rnn/pointer-bptt/rnn_bc.pt` |
| 1v2 B=12 RNN BC（旧 BC，无 BPTT） | 21/50（42%） | `rl/runs/nvn-1v2-b12-rnn-bc/rnn_bc.pt` |
| 2v3 B=12 BC / PPO | 49/50、50/50 | `rl/runs/nvn-2v3-b12-*` |
| 1v2 满血 teacher | 0/10 | — |
| 2v3 满血 teacher | 0/10 | — |

结论：

- 2v2 固定 4 槽：flat + LSTM 最好；attention/pointer 反而掉点。
- 自定义 recurrent BC 必须真 BPTT；不能每步 detach hidden。
- 满血 1v2/2v3 是场景失衡，不是模型容量；B=12 是课程档位。

## 1. 总原则

1. 所有结论至少 **50 种子**；最终阶段用 **100 种子**。
2. 先过 gate 再扩规模；不允许“牺牲 2v2 换 N”。
3. 2v2 63% 模型是 **anchor/teacher/opponent**，不是最终 NvN 模型。
4. 通用 NvN 第一版用 **变长 flat + mask + LSTM**，不先上 attention/pointer。
5. 只有 4v4+ 或真正任意 N 才考虑 attention/pointer。
6. 每个实验必须记录：配置、种子、命令、产物、结果、失败原因。
7. 遇到失败，先查：teacher 同条件胜率、数据量、BPTT/训练实现、评估种子数。

## 2. 阶段与 TODO

### Phase 0：冻结基线（TODO）

- [ ] 确认 `rl/runs/nbot-2v2-low-lr/policy.zip` 为 2v2 anchor。
- [ ] 固定 2v2 评估脚本与种子集合（50/100）。
- [ ] 把 anchor 作为 teacher/opponent 的加载路径写进实验配置。
- [ ] 不再用当前 pointer 替换 2v2 anchor。

**Gate 0**：anchor 在固定 50 种子上 ≥60%。

### Phase 1：Variable Flat LSTM（TODO）

目标：1v1..4v4 共用策略，最大 7 槽，先保住 2v2。

- [x] 实现 `VariableFlatLSTM`：
  - 输入 577 = 7 + 7×23 + 3 + 7×58；
  - target = 8（0=no target，1..7=slot）；
  - 其余 7 个动作头不变；
  - 无效槽/队友 mask；
  - LSTM 128，MLP 128×2。
- [x] 先只训练 2v2（4 槽有效，其余 mask）。
- [x] 评估 2v2 50 种子。
- [x] 与 anchor 63% 对比。

**Gate 1**：PASS（2026-11-16，2v2 Nvn 42/50 = 84%）。  
继续 Phase 2。

### Phase 2：混合 NvN 训练（TODO）

目标：一个共享策略覆盖 1v1、1v2 B12、2v2、2v3 B12。

- [ ] 数据混合：
  - 1v1 teacher demos；
  - 1v2 B=12 teacher demos；
  - 2v2 teacher demos；
  - 2v3 B=12 teacher demos。
- [ ] obs 加队伍规模/角色/是否有队友 embedding。
- [ ] BC 冷启动（真 BPTT）。
- [ ] 低 lr PPO（lr 1e-5/3e-5，512–2048 步）。
- [ ] 每配置 50 种子矩阵：
  - 1v1；
  - 1v2 B=12；
  - 2v2；
  - 2v3 B=12。

**Gate 2**：

- 2v2 ≥60%（不能为 N 牺牲 2v2）；
- 1v1 ≥80%；
- 1v2 B=12 ≥40%；
- 2v3 B=12 ≥70%。

任一不达标：先分析该配置 teacher/数据/训练，不扩 3v3。

### Phase 3：League / 对手池（TODO）

目标：突破单一 teacher 上限，接近 AlphaStar 的 league 思路（小规模）。

- [ ] 对手池：
  - scripted teacher；
  - 2v2 anchor 63%；
  - 历史 checkpoint；
  - 当前 main。
- [ ] main exploiter：专打当前 main。
- [ ] league exploiter：打历史 checkpoint。
- [ ] PFSP：按胜率采样对手。
- [ ] 每轮 50 种子评估，保存 best。
- [ ] 固定 held-out 对手池。

**Gate 3**：2v2 对 held-out pool ≥65/100，且 1v2/2v3 不退化。

### Phase 4：3v3 / 4v4（TODO）

目标：扩到 5/7 槽。

- [ ] 3v3：5 槽（3 敌人 + 2 队友）；
- [ ] 4v4：7 槽（4 敌人 + 3 队友）；
- [ ] 先做 teacher 基线：
  - teacher ≥8/10 才训练；
  - 否则先改队伍/资源/出生点。
- [ ] 2v3/3v3 共用策略；
- [ ] 每配置 50–100 种子。

**Gate 4**：3v3 teacher ≥8/10；否则不训练 3v3。

### Phase 5：Attention + Pointer（TODO，可选）

只在以下条件满足时做：

- 4v4 已稳定；或
- 需要 5v5+；或
- 变长 flat 到瓶颈。

- [ ] entity token encoder；
- [ ] transformer/attention；
- [ ] pointer target；
- [ ] 动作头 concat slot 特征，不只 pooled；
- [ ] 真 BPTT；
- [ ] 与 Phase 1/2 的 flat 模型同数据对比；
- [ ] 50/100 种子。

**Gate 5**：pointer 在 2v2 不低于 flat -5 点；否则 pointer 只用于大 N，不替换 small N。

## 3. 明确不做

- [ ] 不对固定 4 槽 2v2 继续堆 attention/pointer。
- [ ] 不做每步 detach hidden 的 recurrent BC。
- [ ] 不用 20 局结论。
- [ ] 不跳过 2v2 gate 直接 3v3/4v4。
- [ ] 不把满血 1v2/2v3 的 0 胜归因于模型容量（先测 teacher）。
- [ ] 不删除 63% anchor。

## 4. 实验记录模板

每次实验追加到本文末尾：

```text
日期：
阶段：
配置：
种子：
命令：
产物：
结果：
gate 是否通过：
失败原因/下一步：
```

## 5. 当前下一步

**Phase 1.0：实现 VariableFlatLSTM（577 obs / 7 槽 / target 8），先做 2v2 gate。**

在 gate 通过前，不做 3v3/4v4/league。


## 6. 实验记录

### 2026-11-16 · Phase 1

```text
阶段：Phase 1 VariableFlatLSTM
配置：577 obs / 7 槽 / target 8；2v2 A=2 B=2
数据：100 局 / 2,781 样本（seed 800000）
种子：810000–810049
命令：train_entity_pointer_rnn_bc --flat --obs-size 577 --target-n 8 ...
结果：42/50（84%）
Gate：PASS
产物：rl/runs/nvn-phase1/flat-bc/rnn_bc.pt
备注：2v2 Nvn 环境；与 334 维 63% anchor 非同环境，不能直接等价比较
下一步：Phase 2 混合 NvN
```


### 2026-11-16 · Phase 2（Gate FAIL）

```text
阶段：Phase 2 混合 NvN
配置：1v1 50局 / 1v2B12 50局 / 2v2 100局 / 2v3B12 20局 = 5593样本
种子：830000（1v1）、831000（1v2）、832000（2v2）
结果：1v1 50/50；1v2B12 0/50；2v2 39/50；2v3 未完成
Gate：FAIL（1v2 < 40%）
下一步：Gate 2-fix：1v2-only 复现 + 平衡采样 + config embedding
禁止：进入 Phase 3
```


### 2026-11-17 · Phase 2-fix（仍 FAIL）

```text
1v2-only：0/20
1v2 merged：9/50（18%）
结论：不是单纯混合干扰；flat 577 在 1v2 不行
Gate：仍 FAIL；不进入 Phase 3
下一步：1v2 adapter/expert 或 pointer 专用 1v2；DAgger 100+
```


### 2026-11-17 · 1v2 专用 pointer 突破

```text
1v2 pointer（BPTT）：18/50（36%）
1v2 pointer + DAgger100：24/50（48%）
结论：1v2 可由专用 pointer 解决；单共享模型仍未过 Gate2
下一步：A config-conditioned mixture 或 B 单一 pointer 共享
```


### 2026-11-17 · Phase 2-A config mixture

```text
路由：1v2 -> pointer；1v1/2v2/2v3 -> flat
组合：1v1 50/50；1v2 24/50；2v2 39/50
状态：A 可用（mixture），不是单模型
下一步：接受 A 或蒸馏单一 pointer
```


### 2026-11-17 · Phase 2-A accepted

```text
1v1 50/50；1v2 24/50；2v2 39/50；2v3 B12 49/50
routed smoke：1v1/2v2/2v3 通过，1v2 0/1（路由可用）
状态：A 接受为阶段性阶段 agent；单模型 Gate2 仍 open
下一步：以 A 为教师蒸馏单一 pointer（B）
```


### 2026-11-17 · Phase 2-B（single pointer distill, FAIL）

```text
单pointer平衡蒸馏：1v1 20/20；1v2 1/20；2v2 19/20；2v3 19/20
从1v2 expert低lr微调：1v2 0/20
结论：B 单一共享 pointer 不成立；1v2 知识被覆盖
下一步：config token/conditional pointer 或 1v2 adapter；否则接受 A
```


### 2026-11-17 · 课程 PPO

```text
场景课程：1v1 10/10 -> 2v2 8/10 -> 1v2 1/10；2v3 10/10
1v2 难度课程：B8 10/10 -> B10 7/10 -> B11 2/10 -> B12 1/10
结论：短 PPO 课程不能跨 B11/B12；1v2 best 仍 24/50（DAgger expert）
下一步：延长 B10/B11 步数或教师 DAgger；否则接受 A
```


### 2026-11-17 · gate-based curriculum v2

```text
新增 curriculum.py + train_nvn_curriculum.py
阶段：1v1 → 2v2 → 1v2_b8 → b10 → b11 → b12 → 2v3_b12
规则：eval gate 通过才晋级；失败重试（步数翻倍）；仍失败 BLOCKED
测试：151 passed；dry-run 通过
下一步：接入 b_behavior / replay / DAgger
```


### 2026-11-17 · from-scratch PPO suite

```text
新增 FROM_SCRATCH_STAGES + --suite from_scratch，--init "" 可空
已验证：scratch_1v1_passive 2048步 20/20（无 teacher）
未验证：1v1 standard、1v2 B12 从零
结论：teacher 非必需，但从零成本更高；gate 链先跑
```


### 2026-11-17 · general pointer from scratch（首轮）

```text
同一 RecurrentEntityPointerPolicy，无 teacher
1v1 passive 20/20 -> 1v1 standard 4/5 -> 1v2 B8 5/5 -> B10 5/5 -> B12 8/10
2v2 尝试因 RCON 卡住未完成
状态：初证可行；需 50 种子 + 2v2/2v3
```


### 2026-11-18 · general pointer passes 50-seed gate

```text
同一 1v2-b12 pointer 权重，无 teacher：
1v1 49/50；1v2 B12 44/50；2v2 37/50；2v3 B12 47/50
2v2/2v3 为 zero-shot
Gate 全 PASS
下一步：换种子块复核、3v3/4v4、长评估分段
```


### 2026-11-18 · 单模型泛化到 3v3/4v4

```text
同一 1v2-b12 pointer：
1v2 独立块 37/50；2v2 独立块 40/50
3v3 B12 zero-shot 50/50
4v4 B12 zero-shot 49/50
状态：架构泛化初证；hard B/5v5/满血未测
```


### 2026-11-18 · hard B 泛化测试

```text
standard B12：3v3 50/50、4v4 49/50
hard B（aggressive/iron/2.8）：3v3 6/20、4v4 6/20
结论：实体数量泛化成立，对手强度泛化不足；下一步 hard B 课程微调
```


### 2026-11-18 · hard B 课程微调

```text
teacher 校验：aggressive/iron/2.8 0/10（不合法）；aggressive/leather/3.2 10/10
1v2 hard 微调：50/50（100%）
但 2v2 standard 10/20（50%），从 80% 遗忘
结论：hard-only 微调不可用；下一步 standard+hard 混合
```


### 2026-11-19 · opponent pool + PFSP 首轮

```text
池：standard_1v2/hard_none/hard_leather/standard_2v2
PFSP 2048步：standard 1v2 评估 1/10；训练崩溃
统计：standard_1v2 65/76 采样，win rate 6%
结论：PFSP 公式生效但训练不稳；需降 lr/温度/replay
```


### 2026-11-19 · PFSP 修正版

```text
lr1e-5, alpha0.5, floor0.15, standard warmup256, 512步
1v2 standard 23/25；hard leather 20/20；2v2 13/20
未崩溃；但小样本，需 2048+步/50种子
```


### 2026-11-19 · PFSP 2048 长跑

```text
短跑512：standard 92%、hard 100%、2v2 65%
长跑2048：standard 30%、hard 100%、2v2 60%
池统计：standard 0/31，hard 6/6，2v2 6/8
结论：长跑过拟合 hard；需 eval-every/best/early-stop/replay
```
