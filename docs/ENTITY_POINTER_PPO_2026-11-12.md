# entity attention + pointer 的自定义 PPO（2026-11-12）

## 实现

- `rl/src/mc_rl/train_entity_pointer_ppo.py`：
  - 2v2 `NbotTargetEnv`（334 obs）上的最小 PPO；
  - pointer target + 7 个动作头；
  - GAE、clip、value loss、entropy；
  - 从 `entity_pointer_bc.pt` warm start。
- `rl/src/mc_rl/eval_entity_pointer.py`：50 种子评估。
- `EntityPointerPolicy.evaluate_obs_actions` 支持 PPO log-prob/entropy/value。

## 结果

- PPO 512 步，10 局：**10/10**（小样本，高估）；
- 50 种子 210000–210049：**36/50（72%）**；
- 50 种子 211000–211049：**26/50（52%）**；
- 合计：**62/100（62%）**。

对比：

| 策略 | 2v2 胜 |
|---|---:|
| SB3 低 lr BC PPO | 189/300（63%） |
| entity pointer PPO | 62/100（62%） |
| BC-only | 22/50（44%） |
| teacher | 28/50（56%） |

## 结论

1. **自定义 PPO 能跑通 pointer + mask**，不是只有 BC。
2. 目前 62% 与 SB3 低 lr 63% 持平，**还没有超过**。
3. 10/10 再次证明小样本会严重高估；必须 50/100 种子。
4. 仍是 **4 槽 2v2**，不是通用 NvN。
5. pointer 的优势要等可变 N/动态 roster 才能体现。

## 下一步

1. 动态 roster bridge + 可变 N token env（1v1..4v4）；
2. 共享策略 selfplay；
3. 每配置 50–100 种子；
4. 固定 4 槽 2v2 不再继续加步数。

## 产物

- `rl/src/mc_rl/train_entity_pointer_ppo.py`
- `rl/src/mc_rl/eval_entity_pointer.py`
- `rl/runs/entity-pointer-ppo/policy.pt`
- `eval-50.json`：36/50
- `eval-100b.json`：26/50
