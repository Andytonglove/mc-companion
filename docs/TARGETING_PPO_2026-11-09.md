# A：BC 先验 + PPO 微调（2026-11-09）

## 设置

- 起点：A 的 oracle 示范（20 局 / 907 样本，HP 8/20 双目标 + 被动队友）。
- 方法：先用同一批示范对 SB3 PPO 的 policy 做 **BC 预训练**（200 epochs，最终 loss 0.0685），再做 PPO **2,048 步**。
- PPO：`MlpPolicy` 128×128，`n_steps=256`、`batch=64`、`n_epochs=4`、`lr=2e-4`、`ent_coef=0.01`、CPU。
- 奖励：环境原奖励 + **选中 oracle 目标 +0.02** + 每次被拒友伤尝试 -0.5（bridge 本身也有 -0.5）。
- 评估：20 个独立种子（60000–60019），deterministic。

## PPO 训练

| 阶段 | 值 |
|---|---:|
| BC 预训练 | 200 epochs，loss 0.0685 |
| PPO 步数 | 2,048（8×256），1,156s，约 1.8 steps/s |
| 末 approx_kl | 0.0057 |
| 末 entropy_loss | -0.179 |
| 末 explained_variance | 0.10 |
| 末 value_loss | 5.57 |

## 评估对比

| 指标 | A BC | A BC + PPO |
|---|---:|---:|
| wins | 15/20 | **19/20** |
| target acc（vs oracle） | **99.77%**（853/855） | 92.72%（777/838） |
| targetMasked | 2 | 4 |
| 被拒友伤尝试 | 14 | **46** |
| 平均步数 | 44.05 | 43.4 |
| selfHP mean | 12.75 | 12.55 |

逐局看：PPO 的 target acc 只有 1 局崩到 0.33，其余 19 局在 0.95–1.0；target acc 的下降主要来自这一局，不是全面退化。被拒友伤尝试从 14 升到 46，平均 2.3 次/局。

## 解读

1. **PPO 确实把胜率从 15/20 推到 19/20**，说明 BC 先验 + PPO 的配方在 A 上有效；走位/出手时机变好了。
2. **target 选择没有继续变好，反而略微退化**：99.8% → 92.7%，且出现一局 0.33。原因很可能是奖励里“伤害/击杀”权重远大于“选对目标 +0.02”；PPO 更愿意打当前能打到的目标，而不是持续追 oracle 目标。
3. **友伤尝试明显增加**（14 → 46）：PPO 更激进地挥砍，但 target 正确不等于挥砍锥里没有队友；46 次全部被 `ally_in_cone`/`ally_target` 拒绝，没有实际友伤——**硬约束仍然 load-bearing**。
4. A 的 19/20 仍不是“完美多v多”：selfHP 12.55、targetMasked 4、一局目标选择崩；需要看该局 replay 才能判断是卡住/目标丢失还是奖励误导。

## 下一步（A 的奖励调优）

1. **提高目标选择权重**：oracle 目标命中/伤害加成从 0.02 提到 0.1–0.2，或对“伤害非 oracle 目标”给小负奖励；同时加 `targetMasked` 惩罚。
2. **提高友伤惩罚**：被拒尝试 -0.5 → -1.0，并单独统计 `ally_in_cone` vs `ally_target`。
3. **选 best checkpoint**：每 512 步 20 种子 eval，按 “wins + target acc” 选 best，不只看最后一步。
4. **加入 K=3 / focus-fire**：当前 2 目标 + 队友；下一步扩到 3 目标，检验 target 头在更多候选下的排序能力。
5. B（方向头 + 微锁）已列为长期目标：先在 1v1 用教师 BC/DAgger 预训练方向/攻击头，再冻结 A target 头迁移；当前不占用 A 主线。

## 产物

- `rl/runs/target-a-ppo/{policy.zip,eval.json,pretrain.json}`
- 起点：`rl/runs/target-a-bc/{demos.npz,bc.pt,eval.json}`
- 代码：`rl/src/mc_rl/train_target_a_ppo.py`
- 服务端/桥已关闭（25567/25576/8912 均无监听）。
