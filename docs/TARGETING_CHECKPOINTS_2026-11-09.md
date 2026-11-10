# A PPO checkpoint 评估 + target acc 口径（2026-11-09）

## 评估结果（20 独立种子，seed 60000–60019）

| checkpoint | wins | target acc | targetMasked | 被拒友伤尝试 | mean steps | selfHP |
|---|---:|---:|---:|---:|---:|---:|
| 256 | **20/20** | 96.67% | 2 | 46 | 41.9 | 13.7 |
| 512 | 17/20 | **99.76%** | 2 | 44 | 43.05 | 12.5 |
| 768 | 18/20 | 99.15% | 4 | **19** | 42.05 | **14.4** |

- **256** 胜率最高（20/20），但 target acc 最低、被拒友伤 46 次；更像“打得赢但选目标/挥砍更激进”。
- **512** target acc 最高（99.76%），但胜率 17/20、友伤 44 次。
- **768** 不是任何单项第一，但友伤尝试 19、selfHP 14.4 最好，胜率 18/20、target 99.15%，是**最均衡**的点。
- 三者在 20 局里的 wins 差异（20/17/18）都在噪声范围；不要只看 wins 选。

按目标选：

- 优先“选最优目标” → 512；
- 优先“少伤队友/存活” → 768；
- 优先“纯胜率” → 256，但接受 target acc 和友伤尝试的代价。

## target acc 到底怎么算

代码在 `train_target_a_ppo.evaluate`（`multi_mob_bc.evaluate` 同口径）：

```python
oracle = oracle_slot(env.client.entities)      # 动作前算一次
action, _ = model.predict(obs, deterministic=True)
if oracle > 0:
    total += 1
    correct += int(int(action[0]) == oracle)
```

- **分母**：所有 `oracle > 0` 的决策步（有合法敌人的步），跨 episode 累加；不是按 episode 平均。
- **比较对象**：`action[0]`（target 头输出的 1-based 槽位）是否等于 `oracle_slot` 的输出。
- **oracle 是什么**：`multi_mob_oracle.entity_score` 的固定规则：
  - 跳过 `isAlly` 和死亡目标；
  - `score = 1.5*(1-HP/20) + 1.0*in_range + 0.5*threat + 0.3*(1-min(distance,16)/16)`；
  - 取 `client.entities` 里的 1-based 槽位（实体按距离排序）。
- **不算什么**：
  - 不是“这一局是否击杀”的准确率；
  - 不是“选中的目标是否真的被打到/打中”；
  - 不是“长期最优目标”（oracle 是逐帧贪心规则，会随 HP/距离/threat 变化）；
  - 不包含 `oracle == 0` 的空场步。
- **选队友**：策略输出 ally 槽位时，env 会 sanitize 成 target=0 并计 `targetMasked`；如果此时 `oracle > 0`，这一步在 target acc 里算错。
- 因此 99% 的含义是“**逐帧与手写 oracle 的选择一致率**”，不是“战术上最优”。它适合衡量 target 头是否学会排序，但不能单独代表多v多战斗能力；要同时看 wins、targetMasked、被拒友伤和 selfHP。

## 产物

- `rl/runs/target-a-ppo-tuned2/eval-256.json`
- `rl/runs/target-a-ppo-tuned2/eval-512.json`
- `rl/runs/target-a-ppo-tuned2/eval.json`（768，之前已评）
- 脚本：`rl/src/mc_rl/eval_a_checkpoint.py`
- 服务端/桥已关闭。
