# 双 learner 2v2 首轮（2026-11-19）

## 实现

- bridge：
  - `step` 接受 `actionA2`；
  - `controllers: {A1: learner, A2: learner}`；
  - 返回 `obsA2 / entitiesA2 / targetMaskA2`；
- `NvnDualEnv`：A1/A2 双动作、717 obs；
- `train_dual_ppo.py`：共享 policy，联合 action logp，team reward；
- `eval_dual_2v2.py`：同一 policy 同时控制 A1/A2。

## 结果

### 同一 v2 policy 直接控制 A1+A2（不训练）

```text
2v2：6/20（30%）
```

比脚本 A2 的 62% 更差。

### 双 learner PPO 512 步

```text
2v2：0/10
```

训练 reward 为正，但评估全败，训练不稳定。

## 结论

1. 双 learner 基建已通，但**朴素共享 policy 不可用**；
2. 同一 policy 独立控制 A1/A2 没有协同，反而更差；
3. 双 PPO 512 步直接崩，需要：
   - 角色/位置条件（A1 vs A2）；
   - 共享 critic / 联合 value；
   - 协同 reward；
   - 更稳的 lr/epoch/rollout；
   - 更长训练和 50 种子 gate。
4. 当前 2v2 最佳仍是**脚本 A2 + v2 基线：62%**。
5. 双 learner 不能直接替换现有模型。

## 下一步

1. 给 A2 加角色 embedding（主攻/辅助）；
2. 先 BC/DAgger 双 learner 冷启动，再 PPO；
3. 联合 value + 协同 reward；
4. 2v2 50 种子 gate。
