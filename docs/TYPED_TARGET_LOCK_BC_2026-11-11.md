# Typed target-lock BC + PPO（2026-11-11）

## 设置

- 分类：32 战斗 archetype + 14 traits + 12 modifiers = 58 维类型向量
- Env：`TypedTargetLockEnv`，obs **334** = 102 target-lock + 4×58
- 动作：target-lock 8 头 `(5,3,3,2,2,2,2,3)`，无方向头
- 模型：`RecurrentPPO` + `MlpLstmPolicy`（LSTM 128，历史由 hidden state 维护）
- BC：4 场景各 20 局 oracle demos，共 **2,558 样本 / 80 局**，120 epoch，train joint 98.5%
- PPO：BC 初始化，4 env，2,048 步，reward scale 0.2

## 50 种子结果

| 场景 | wins | 说明 |
|---|---:|---|
| 1v2 zombie | **45/50（90%）** | — |
| 1v2 mixed | **43/50（86%）** | — |
| 2v2 mixed | **50/50（100%）** | — |
| 2v3 mixed | **46/50（92%）** | — |
| **合计** | **184/200（92%）** | 4 场景独立种子 70000–70049 |

说明：

- BC joint 98.5% 是**训练集**，不是评估；
- 胜率来自独立种子评估；
- 不再用 target acc 选模（oracle target 不是最优目标）；
- 2v2 仍是 100%，2v3 从之前 94% 保持到 92%。

## 4k 训练说明

原本从 BC 继续训 4,096 步，但训练在第 2,048 步附近遇到一次：

```text
RuntimeError: target 1 spawn/health failed
```

训练进程退出；已保存的 `ppo_2048_steps.zip` 用于评估。  
这是场景池 spawn flake，不是策略失败。4k/8k 需要重启池后重跑，当前结果先以 2,048 步为准。

## 结论

1. **BC 冷启动是关键**：从零 RecurrentPPO 2k 是 0/10；加 BC 后 2,048 步 PPO 达到 184/200。
2. **334 维 typed target-lock 模型可用**：32 archetype + traits + modifiers 没有破坏目标选择。
3. **2v2 100%、2v3 92%**：多目标 typed target-lock 在已试验的 mob 场景上成立。
4. **还没做动态随机化/self-play**：下一步再扩，不要把当前 4 场景结果当成最终泛化结论。
5. **target acc 已退出主指标**：后续只看胜率/HP/友伤/TTK。

## 产物

- demos：`rl/runs/typed-target-bc-mixed/demos.npz`（2,558）
- BC：`rl/runs/typed-target-bc-mixed/bc/rnn_bc.zip`
- PPO：`rl/runs/typed-target-bc-mixed/ppo4k/checkpoints/ppo_2048_steps.zip`
- 50 种子评估：`rl/runs/typed-target-bc-mixed/ppo4k/eval-*.json`
- 新代码：
  - `rl/src/mc_rl/entity_archetypes.py`
  - `rl/src/mc_rl/typed_target_lock.py`
  - `rl/src/mc_rl/collect_typed_target_bc.py`
  - `rl/src/mc_rl/train_typed_target_rnn_bc.py`
  - `rl/src/mc_rl/train_typed_target_lock.py`（`--init`、`--reward-scale`）
  - `rl/src/mc_rl/eval_typed_target_lock.py`
- 测试：RL **123 passed**
