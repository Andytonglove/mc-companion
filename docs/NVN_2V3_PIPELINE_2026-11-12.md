# 动态 roster NvN 2v3 管线诊断（2026-11-12）

## 已打通

- `tools/nvn-bridge.mjs`：动态 roster 1v1..4v4，A1 learner + 其余脚本；本地 1.21.6 smoke 通过；
- `rl/src/mc_rl/nvn_target_env.py`：577 obs（7 + 7×23 + 3 + 7×58），target 8，mask；
- `EntityPointerPolicy`：`obs_to_tokens(max_entities=7)` 消费 577；
- `collect_nvn_bc.py`：2v3 scripted teacher demos，20 局 / 478 样本；
- `train_entity_pointer_bc.py --max-entities 7`；
- `train_entity_pointer_ppo.py --nvn --max-entities 7`；
- `eval_entity_pointer.py --nvn`。

## 2v3 结果

| 策略 | 2v3 团队胜 |
|---|---:|
| scripted A1 teacher | **0/10** |
| BC 577（val target 96.9%） | **0/10** |
| BC + pointer PPO 512 | **0/10** |

## 结论

1. **动态 roster/env/model 管线已打通**，577 训练/评估能跑。
2. 但 **2v3 连 scripted teacher 都 0/10**：不是 BC/PPO 的问题，是 2v3 场景本身不平衡/脚本队友不足。
3. BC val target 96.9% 仍 0/10：目标选择准确不等于能赢；需要更强队友/战术。
4. 2v2 的 63% 不能外推到 2v3。
5. 目前没有可用 NvN 胜率。

## 下一步

1. 诊断 2v3 teacher：A 队是否被 3 个 B 集火、A2 是否无效、spawn/HP 是否公平；
2. 改 2v3 配置（A2 更强/更多 HP、B 分散、减少 B 数量）做课程；
3. 再跑 BC → PPO；
4. 不要用 2v3 0/10 判定 attention/pointer 架构失败。

## 产物

- bridge/env/model 文件见上；
- demos：`rl/runs/nvn-2v3-bc/demos.npz`
- BC：`rl/runs/nvn-2v3-bc/bc/entity_pointer_bc.pt`
- PPO：`rl/runs/nvn-2v3-ppo/policy.pt`
- eval：0/10、0/10、teacher 0/10
