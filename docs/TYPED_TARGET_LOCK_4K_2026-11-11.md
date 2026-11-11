# Typed target-lock 4k 续训与 50 种子复评（2026-11-11）

## 设置

- 起点：`ppo4k/checkpoints/ppo_2048_steps.zip`（BC + 2,048 步 PPO，50 种子 184/200）
- 续训：从该 checkpoint 再训 2,048 步，总共 **4,096 步**
- 4 env（8912–8915），reward scale 0.2
- 新增 `MultiMobEnv.reset` spawn 重试（最多 3 次），避免 `target spawn/health failed` 直接杀训练
- 每场景 50 种子（71000–71049）

## 结果

| 场景 | 2k checkpoint | 4k checkpoint |
|---|---:|---:|
| 1v2 zombie | 45/50（90%） | **41/50（82%）** |
| 1v2 mixed | 43/50（86%） | **44/50（88%）** |
| 2v2 mixed | 50/50（100%） | **49/50（98%）** |
| 2v3 mixed | 46/50（92%） | **44/50（88%）** |
| **合计** | **184/200（92%）** | **178/200（89%）** |

## 结论

1. **4k 没有提升，整体下降 6 个点**：1v2 zombie 下降最多（90→82），2v3 也从 92→88。
2. **2k checkpoint 仍是当前 best**：不应按“训练更久”直接替换。
3. 4k 只有 1v2 mixed 小幅提升（86→88），不足以抵消其他场景退化。
4. **不做 8k**：没有独立评估提升前继续加步数只会放大退化；应先做动态随机化/课程，而不是堆步数。
5. spawn 重试生效：本轮 2k 续训和 50 种子评估完成，没有因 spawn flake 整体失败。

## 产物

- 2k best：`rl/runs/typed-target-bc-mixed/ppo4k/checkpoints/ppo_2048_steps.zip`
- 4k：`rl/runs/typed-target-bc-mixed/ppo4k-cont/policy.zip`
- 4k 50 种子：`rl/runs/typed-target-bc-mixed/ppo4k-cont/eval-50-*.json`
- 代码：`rl/src/mc_rl/multi_mob_env.py` reset spawn 重试

## 下一步

1. **保留 2k 为 best checkpoint**，4k/8k 暂停。
2. **动态随机化**：目标数量/类型/HP/出生位置随机；用 2k 权重做 warm start。
3. **selfplay bridge**：仍 0/10、双方满血，先修 bridge 再谈多智能体。
4. 评估继续用独立 50 种子；target acc 不参与选模。
