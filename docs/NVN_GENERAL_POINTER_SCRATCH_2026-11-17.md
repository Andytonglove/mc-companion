# 通用 pointer 从零课程：实验协议（2026-11-17）

## 目标

验证**架构**（不是权重）：

```text
RecurrentEntityPointerPolicy
entity attention + LSTM + pointer
577 obs / 7 槽 / target 8
```

能否在不使用 teacher/BC 的情况下，通过 gate-based 课程训练成单一通用 NvN 模型。

## 关键区分

- **架构实验**：随机初始化，`--init ""`，不用 teacher；
- **权重实验**：从 B/A checkpoint 初始化，属于 fine-tune，不是 from-scratch；
- 两者不能混报。

## 实验组

| 组 | 初始化 | 目的 |
|---|---|---|
| S0 | 随机 | 通用 pointer 架构能否从零学 |
| S1 | B 单 pointer | 课程能否在预训练上继续提升 |
| S2 | A mixture | 阶段上限/教师，不是 from-scratch |

## 课程

`--suite from_scratch`：

| stage | 对手 |
|---|---|
| scratch_1v1_passive | B 被动、无装备、5.0 距离 |
| scratch_1v1_chase | B 追但不打 |
| scratch_1v1_standard | 标准 1v1 |
| scratch_1v2_b8 | 1v2 B8，chase/none |
| scratch_1v2_b10 | 1v2 B10，standard/leather |
| scratch_1v2_b12 | 1v2 B12，standard/default |
| scratch_2v2 | 2v2，standard/default |
| scratch_2v3_b12 | 2v3 B12，standard/default |

## 成功标准

同一组权重、无 teacher：

- 1v1 standard ≥70%；
- 1v2 B8 ≥80%；
- 1v2 B10 ≥70%；
- 1v2 B12 ≥40%；
- 2v2 ≥60%；
- 2v3 B12 ≥70%；
- 每配置最终 50 种子，gate 用 20 局筛查。

任一项不过：停在当前 stage，不进入下一阶段。

## 当前证据

- S0 的 `scratch_1v1_passive`：2048 步，**20/20**。
- `scratch_1v1_standard` 从零实验卡住/未完成。
- S0 的 1v2 B12 尚未验证。
- 因此目前只能证明“从零能学最简 1v1”，不能证明“从零能到通用 NvN”。

## 风险

1. PPO 样本效率低，1v1 standard 可能就需要 10k+ 步；
2. 动作头只接 pooled embedding，可能限制从零学习；
3. 7 槽上限只覆盖到 4v4；
4. 没有 replay 时，顺序课程会遗忘；
5. 奖励若过稀疏，课程也救不了。

## 下一步

1. 先单跑 `scratch_1v1_standard`，确认从 passive 权重能否升级；
2. 若卡住，检查 bridge/环境而不是继续加步数；
3. 通过后再跑 `scratch_1v2_b8/b10/b12`；
4. 最后用 S0 同一权重跑 2v2/2v3；
5. 所有阶段记录 50 种子。

## 运行

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --suite from_scratch \
  --init "" \
  --out runs/nvn-general-pointer-scratch
```

只跑 1v1 standard：

```bash
.venv/bin/python -B -m mc_rl.train_nvn_curriculum \
  --suite from_scratch \
  --init runs/nvn-scratch/1v1-passive/policy.pt \
  --stages scratch_1v1_standard \
  --out runs/nvn-general-pointer-scratch-1v1
```
