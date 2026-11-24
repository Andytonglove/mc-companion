# MARL / league self-play 诊断（2026-11-22）

## 1. 先复现一个确定的 bug

旧 `train_mappo_dual.py` 在 PPO 更新时：

```python
out = actor.forward_obs(o_t[slot][idx], max_entities=7, identity=ident)
```

没有传 rollout 时使用的 LSTM hidden。  
采集 logp 用的是 `hidden_t`，更新 logp 用的是 zero hidden，ratio 从第一步就是错的。

已修：

```text
rollout 时保存 (h,c)
update 时 forward_obs(..., hidden=(h,c))
```

## 2. 修复后仍然没有提升

B1 adapter 初始化，2048 steps，rollout 256，lr 1e-5，BC coef 0.05：

| 模型 | 2v2 10 局（seed 970000–970009） |
|---|---:|
| B1 BC adapter | **10/10** |
| 修复后 MAPPO | **7/10** |

结论：**LSTM hidden bug 是真实 bug，但不是 MARL 不起作用的唯一原因。**

## 3. 为什么 MARL 在当前阶段不起作用

### 3.1 不是 league self-play

当前训练：

```text
A1/A2 learner
B1/B2 固定 scripted
```

没有对手池、没有历史快照、没有 PFSP、没有 ELO。  
B 永远同一套脚本，A 只能拟合这个脚本，不能通过自博弈变强。

### 3.2 bridge 只支持 A1/A2 两个 learner

`nvn-bridge.mjs` 只接受 `actionA2`：

- B1/B2 不能发 policy action；
- 没有 `obsB1/obsB2`；
- 所以真正的 4-agent self-play 目前没有环境。

这是当前最大的基础设施缺口。

### 3.3 样本量差两个数量级

```text
BC: 2909 samples
MAPPO: 2048 steps = 8 个 update
```

RL 需要 10^4–10^5 级交互；现在只够 smoke test。

### 3.4 更新范围不对

`--a2-adapter` 只是“加 adapter”，但 optimizer 仍然是：

```python
Adam(actor.parameters())
```

所有共享权重都会更新，可能把 BC 的 A1/A2 一起改坏；  
BC adapter 的成功恰恰来自“冻结 base，只训 adapter”。

### 3.5 信用分配太粗

当前是 team reward：

```text
damageEnemies - 0.6 * team damage - 0.01 + win/lose
```

两个 agent 共享同一个 advantage；  
centralized critic 只给 team value，没有 per-agent counterfactual baseline。  
A2 的“辅助/拉扯”价值很难被单独识别。

### 3.6 recurrent PPO 只是截断近似

现在保存单步 hidden，更新时把 hidden 当常量，  
没有 sequence BPTT，也没有 recurrent replay。  
对 LSTM policy 来说，这是高方差近似。

### 3.7 评估噪声

10 局不足以证明 7/10 < 10/10；  
但同 seed 下 7/10 确实偏低，至少说明当前更新方向没有收益。

## 4. 要怎么做才行

### Phase 0：修基础设施

1. `nvn-bridge.mjs` 支持 `actionB1/actionB2`；
2. 返回 `obsB1/obsB2`、`entitiesB1/B2`、`targetMaskB1/B2`；
3. Python 增加 `NvnLeagueEnv`，4 个 agent 的 obs/action；
4. 允许 roster controllers: `A1/A2/B1/B2 = learner`。

### Phase 1：league self-play

```text
main agent: A1/A2（当前策略）
opponent pool: B1/B2 历史快照 + scripted + 当前策略
采样: PFSP（对强对手多采，对弱对手少采）
每 N 个 update 把当前策略加入 pool
定期评估 vs held-out pool
```

先做 **one-sided league**：

- 只训 A；
- B 从 pool 采样 frozen policy；
- 稳定后再做 alternating / shared-policy self-play。

### Phase 2：算法和规模

建议：

```text
4 个并行 env
rollout 512
50k–200k steps
lr 3e-4（从 BC 初始化可 1e-4）
entropy 0.01
GAE 0.95
clip 0.2
```

训练目标：

```text
PPO + KL-to-BC（防止遗忘）
+ 可选 per-agent advantage / counterfactual baseline
```

不要一上来全参数大 lr；先冻结 base 训 adapter，再解冻小 lr。

### Phase 3：评估

- 50 seeds；
- 对 held-out opponent pool；
- 对 scripted teacher；
- 报告胜率、掉血、击杀、平均回合长度；
- 不用训练 reward 代替。

## 5. 当前建议

先做 **Phase 0 + one-sided league**：

```text
A1/A2 vs frozen B1/B2 snapshot pool
```

不要继续在固定 scripted B 上跑 MAPPO。  
固定对手下，MAPPO 最多拟合教师，不能证明能超过教师。

## 6. 结论

```text
MARL 不是“算法名字不对”
而是：环境不支持真 self-play + 样本太少 + 更新范围/信用分配不对
```

修复顺序：

```text
bridge 4-agent 支持
-> league env
-> frozen opponent pool
-> 50k steps
-> 50 seeds
```

---

## 7. Phase 0 已实现（2026-11-22）

### bridge

- `nvn-bridge.mjs` 支持 `actionB1/actionB2`；
- 返回 `obsB1/obsB2`、`entitiesB1/B2`、`targetMaskB1/B2`；
- `normalizeRoster` 允许 B1/B2 为 learner；
- 原有 A1/A2 dual 路径保留。

### Python

- `rl/src/mc_rl/nvn_league_env.py`：4-agent obs/action；
- `rl/src/mc_rl/train_league_selfplay.py`：one-sided league，A1/A2 训练，B1/B2 用 frozen snapshot。

## 8. 第一次 league smoke

### 256 steps

```text
update 1 reward -54.2
eval 0/2
```

### 2048 steps

```text
reward 37.0, -43.3, -53.2, -102.4, -44.5, -8.8, -105.3, -10.8
eval 0/10
```

## 9. 这个结果说明什么

这不是“league 无效”的可信结论，因为：

1. B 初始就是和 A 同一份 B1 权重；
2. A/B 完全镜像，理论上应该接近 50/50；
3. 实际 0/10，说明存在**非学习因素**：
   - B 侧 action 是否真的生效；
   - B 侧 observation/target mask 是否正确；
   - 出生点/先手/攻击顺序是否偏向 B；
   - B1/B2 controller 是否在 reset 后被正确保留。
4. 必须先排除环境/镜像 bug，再谈 league 学习。

## 10. 下一步（阻塞点）

先做一个最小诊断：

1. 在 bridge `info` 中记录 B1/B2 的 `attackIssued`、damage dealt/taken；
2. 用 A/B 同一策略、零训练跑 10 局，检查：
   - A1/A2 是否真的发出 action；
   - B1/B2 是否真的发出 action；
   - 双方伤害是否对称；
3. 交换 A/B 出生侧或 learner 身份，确认是否 side bias；
4. 修好镜像后，再跑 50k one-sided league。

当前不应把 0/10 当作“MARL 失败”的证据。

---

## 11. 镜像诊断结果（2026-11-22）

### 根因

`NvnLeagueEnv._agent_obs` 对 A1 使用了错误 key：

```text
A1 实际 key: obs / entities / selfYaw
错误代码: obsA1 / entitiesA1 / selfYawA1
```

结果：

- A1 拿到全零观测；
- A1 target head 永远选 no-target；
- B1 正常看到 A1 并攻击；
- 镜像自博弈变成“B 打瞎子 A”。

这就是 0/10 的真正原因，不是 MARL 算法无效。

### 修复

```python
suffix = "" if key == "A1" else key
```

### 修复后

| 配置 | W / L / D |
|---|---|
| 1v1 镜像 | **6 / 4 / 0** |
| 2v2 镜像 | **8 / 0 / 2** |
| 2v2 one-sided league 2k | **6 / 0 / 4** |

1v1 已经接近公平；2v2 仍有 A 侧优势（8/0/2），说明还有：

- A2/B2 支持角色的行为差异；
- 出生侧/先手残余；
- 目标分配不对称。

### 训练效果

```text
初始 2v2 镜像：8/10
league 2k：6W / 0L / 4D
```

训练后胜场没有提升，draw 增加；当前 one-sided league 仍未证明有效。

## 12. 下一步

1. 交换 A/B 出生侧，量化 2v2 的 side bias；
2. 分别训练 A1 和 A2 的独立 policy，不用共享 adapter 充当两个角色；
3. league 评估改为 W/L/D + 平均回合长度；
4. 再跑 50k one-sided league；
5. 最后做 alternating self-play / PFSP。

---

## 13. Side bias 诊断（2026-11-22）

### 交换出生侧

同一份 B1 权重，2v2 镜像：

| 配置 | W / L / D |
|---|---:|
| A 在 -x，B 在 +x | **7 / 0 / 3** |
| A 在 +x，B 在 -x | **0 / 9 / 1** |
| 随机出生侧（20 局） | **7 / 9 / 4** |

结论：

```text
2v2 镜像不是模型角色问题，主要是出生侧优势。
A 在 -x 侧几乎必胜；A 在 +x 侧几乎必败。
随机出生侧后接近 50/50。
```

### 影响

- 之前 league 2k 的 6W/0L/4D 是在固定优势侧拿到的，不能当作训练效果；
- 所有 self-play / league 训练与评估必须随机出生侧；
- 旧 2v2/3v3/4v4 结果也可能受出生侧影响，需重新审视评估协议。

## 14. 当前结论

```text
A1 全零观测：已修
出生侧 bias：已量化，randomSides 后接近公平
league 训练：尚未在随机侧下重跑
```

## 15. 下一步

1. league 2k/50k 全部加 `--random-sides`；
2. 评估同时报告 W/L/D、平均回合长度；
3. A1/A2 独立 policy，避免共享 actor 角色耦合；
4. 重新审视旧 2v2/3v3/4v4 结果是否受固定出生侧影响。

---

## 16. 随机出生侧后的 league 2k（2026-11-22）

### 协议

```text
--random-sides
--freeze-base
2048 steps, rollout 256, 4 epochs, lr 1e-5
```

### 评估

10 局随机侧（单独重跑，非训练同批）：

```text
W / L / D = 4 / 2 / 4
```

对比未训练随机侧 20 局：

```text
W / L / D = 7 / 9 / 4
```

### 解释

- 训练后 losses 从 45% 降到 20%，draws 从 20% 升到 40%；
- wins 约 40%，没有明显超过初始策略；
- 10 局样本太小，不能下结论；
- 但至少说明：**随机侧后，训练不再被“固定优势侧”污染**；
- 下一步必须 50k + 50 局，并再看 W/L/D 与回合长度。

### 当前结论

```text
环境公平性：已修（A1 obs + random sides）
league 训练：可跑，但 2k 不足以证明收益
```

### 下一步

1. 50k one-sided league（random sides）；
2. 每 5k 保存 snapshot，评估 vs held-out；
3. A1/A2 独立 policy；
4. 评估 50 局 W/L/D + 回合长度。

---

## 17. League 5k 结果（2026-11-23）

### 训练

```text
5120 steps, random sides, freeze-base
```

### 评估

重启 bridge 后单独评估 10 局：

```text
W / L / D = 1 / 4 / 5
```

对比：

| 模型 | W / L / D |
|---|---:|
| 未训练（随机侧 20 局） | 7 / 9 / 4 |
| league 2k（10 局） | 4 / 2 / 4 |
| league 5k（10 局） | **1 / 4 / 5** |

## 结论

1. 训练更久没有变好，反而 wins 下降、draws 增加。
2. 当前 one-sided league 不稳定。
3. 不是“样本不够”这么简单：2k 已经出现退化趋势，5k 更差。
4. 可能原因：
   - 只训练 A2 adapter，A1 固定，角色不对称；
   - B 是当前策略快照，A 容易学成“打自己”的局部策略；
   - team reward + shared advantage 让双方都倾向保守/拖延；
   - 没有 draw penalty / timeout penalty，策略可以靠拖到 timeout 避免失败；
   - 共享 actor 让 A1/A2 角色耦合。
5. 另外，长训练后 bridge 需要重启；否则评估会卡住。

## 下一步（不要直接 50k）

1. 先修 reward：timeout 给负奖励，draw 不能无成本；
2. A1/A2 独立 policy；
3. 用 scripted + 历史快照组成 opponent pool，而不是只打“当前自己”；
4. 2k 先看趋势，趋势不正向不扩到 50k；
5. 每 1k 存 snapshot，评估 W/L/D 与回合长度。

---

## 18. Draw/timeout 惩罚实验（2026-11-23）

### 设置

```text
--draw-penalty 2.0
2048 steps, random sides, freeze-base
```

### 结果

| 配置 | W / L / D |
|---|---:|
| 无惩罚 2k | 4 / 2 / 4 |
| draw penalty 2k | **4 / 5 / 1** |

## 解释

1. draw 从 4 降到 1，timeout 惩罚生效；
2. 但没有转成 wins，反而 losses 从 2 升到 5；
3. 说明策略不是“不知道要进攻”，而是：
   - 进攻能力/目标分配不足；
   - 或对手（自己的快照）能稳定惩罚冒进；
4. 单纯加 timeout 惩罚不够。

## 下一步

1. A1/A2 独立 policy；
2. scripted + 历史快照 opponent pool；
3. 训练中定期对 scripted 与 held-out 评估；
4. 加入进攻性/伤害 shaping，而不是只惩罚 draw。

---

## 19. Scripted opponent pool 1k（2026-11-24）

### 设置

```text
--scripted-prob 0.3
--draw-penalty 2.0
--random-sides
1024 steps
```

对手池：

```text
70% 当前 A 快照
30% scripted B
```

### 结果

10 局评估：

```text
W / L / D = 2 / 3 / 5
```

对比：

| 配置 | W / L / D |
|---|---:|
| 无惩罚 2k | 4 / 2 / 4 |
| draw penalty 2k | 4 / 5 / 1 |
| scripted pool 1k | 2 / 3 / 5 |

## 结论

1. 加 scripted 对手没有带来正向信号；
2. 1k 样本小，但趋势不比 2k 好；
3. 当前问题不是“对手不够多样”，而是：
   - A1/A2 共享 actor；
   - 只训 A2 adapter；
   - team-level advantage 无法区分角色；
   - 训练目标仍偏向保守。
4. 继续调 1k/2k 的 league 是低收益的。

## 下一步建议

暂停 league 短跑，改做：

1. **A1/A2 独立 policy**（各自 optimizer / 各自 BC 初始化）；
2. 每角色独立 advantage 或 counterfactual baseline；
3. 如果仍无提升，转 **offline RL（IQL/AWAC）**，用教师数据 + reward，而不是在线 self-play；
4. league 只在角色结构修好后恢复。

---

## 20. 方案 A：independent actors + per-agent critics（2026-11-24）

### 实现

新增：

```text
rl/src/mc_rl/train_mappo_independent.py
```

结构：

```text
A1: 独立 actor + 独立 critic
A2: 独立 actor + 独立 critic
per-agent GAE
A1 reward = 0.5 * team damage -0.6 * A1 taken + 0.5 terminal
A2 reward = team reward - A1 reward
```

A1/A2 都从 B1 adapter 初始化；actor 不再共享。  
`NvnLeagueEnv` 使用 4-agent league，B 用 frozen snapshot。

### 结果

| 配置 | W / L / D |
|---|---:|
| 512 smoke | 2 / 1 / 2 |
| **2048 independent CTDE** | **0 / 2 / 8** |

### 结论

1. 独立 actor + per-agent critic 的代码已经能跑。
2. 2k 后 **0 wins / 8 draws**，比初始镜像更差。
3. 当前 per-agent reward 是近似分解：
   - A1 拿一半团队伤害；
   - A2 拿 team reward 残差；
   - 不是严格 counterfactual。
4. 这说明：
   - 仅“独立 actor + 两个 critic”不够；
   - reward 分解仍然粗糙；
   - 2k 样本太小且训练导致保守化；
   - A2 的残差 reward 可能鼓励“少做少错”。
5. 不能把 0/2/8 当作最终结论，但方向没有立即变好。

### 下一步

1. A2 用真正的 counterfactual baseline / COMA，而不是残差 reward；
2. 加 BC/KL 约束，防止独立 actor 偏离教师；
3. 增大 batch/并行环境；
4. 2k 不正向不扩 50k。

---

## 21. Damage attribution + independent CTDE（2026-11-24）

### 修正 credit

bridge 增加 per-action health snapshot：

```text
acting bot 对敌方队伍造成的掉血 -> dealtByBot
```

然后：

```text
A1 reward = dealt_A1 - 0.6 * taken_A1 + 0.5 * terminal
A2 reward = team reward - A1 reward
```

这比上一版“A1 拿一半团队伤害”更接近 difference reward。

### 结果

| 配置 | W / L / D |
|---|---:|
| 512 smoke | 4 / 1 / 0 |
| **2048 attributed CTDE** | **3 / 5 / 2** |

### 结论

1. 归因后比上一版 0/2/8 好，但仍低于初始镜像 7/9/4。
2. 2k 训练仍在退化，不是稳定的正向信号。
3. 说明 credits 改善了一点，但还不够。
4. 下一步：
   - 加 KL-to-BC，阻止 independent actor 偏离教师；
   - 4 个并行 env；
   - 真 COMA/counterfactual baseline，而不是 residual decomposition；
   - 2k 不正向不扩 50k。

---

## 22. KL-to-BC（2026-11-24）

### 实现

`train_mappo_independent.py` 新增：

```text
--kl-coef 0.1
```

冻结参考 BC 策略，对 target head + 7 个 action head 计算：

```text
KL( π_BC || π_θ )
```

加进每个独立 actor 的 PPO loss。

### 状态

- 1k 训练完成，`a1.pt` / `a2.pt` 已保存；
- 但 bridge 长跑后评估卡住，10 局评估未完成；
- 因此 **暂无 KL 版本的有效胜率数字**。

### 当前结论

```text
KL 代码已接入
但评估基础设施在长跑后不稳定
```

### 下一步

1. 评估前重启 server + bridge；
2. 只跑 5 局 smoke，确认不卡；
3. 再跑 10/20 局；
4. 对比无 KL / KL 的 W/L/D；
5. 有正向再扩 50k。

---

## 23. KL-to-BC 1k 评估（2026-11-24）

重启 server + bridge 后，独立评估：

| seed block | W / L / D |
|---|---:|
| 994500–994504（5 局） | 3 / 1 / 1 |
| 994600–994609（10 局） | 4 / 6 / 0 |
| 合计 15 局 | **7 / 7 / 1** |

对比未训练随机侧 20 局：

| 配置 | W / L / D |
|---|---:|
| 未训练 | 7 / 9 / 4 |
| KL-to-BC 1k | 7 / 7 / 1 |

## 解释

1. 胜场持平（7），但 losses 从 9 降到 7，draws 从 4 降到 1。
2. 至少不是继续退化；KL 把策略从“拖延”推向了“分胜负”。
3. 15 局样本小，不能证明 KL 版本更强。
4. 下一步需要 50 局，且对 held-out scripted/快照评估。
5. 这是目前 league 系列里第一个不劣于初始、且 draw 明显减少的版本。

## 下一步

1. KL 1k 跑 50 局；
2. 若胜率 ≥ 初始，再扩 5k/50k；
3. 若 50 局回落到初始以下，保留 B1 不动；
4. 之后再加并行 env / 真 COMA。

---

## 24. 长评估污染（2026-11-24）

KL 1k 追加 20 局：

| 序号 | W | L | D |
|---:|---:|---:|---:|
| 0–7 | 4 | 0 | 4 |
| 8–19 | 1 | 11 | 0 |
| 20 局合计 | 5 | 11 | 4 |

这个序列不是模型逐渐变差，而是：

```text
前 8 局：4W / 0L / 4D
第 8 局后突然连续失败
```

典型 bridge 状态污染：

- bot 客户端实体缓存累积；
- 死亡/复活状态或 posCache 过期；
- 长连接服务端 tick/客户端 keepalive 漂移；
- 评估进程不重启 bridge，后续对局不可比。

## 结论

1. 15 局 7/7/1 的结果是有效的短块。
2. 20 局长块 5/11/4 **不能当 KL 模型结果**，有强状态污染。
3. 50 局评估必须先解决“每 5–8 局重启 bridge/server”的问题。
4. 在那之前，不能判断 KL 是否优于 B1。

## 下一步

1. 评估脚本化：每 5 局重启 bridge（server 可保留）；
2. 每个 block 记录 W/L/D；
3. 用 10 个独立 block 汇总 50 局；
4. 同时记录每局结束原因（win/lose/timeout）；
5. 之后再比较 KL vs B1。

---

## 25. Block 评估基础设施 + KL 复测（2026-11-24）

### 新增

- `rl/src/mc_rl/eval_league_independent.py`
- `scripts/eval_league_blocks.py`

行为：

```text
启动 server
每个 block 启动全新 bridge
每个 block 评估 5 局
kill bridge
汇总 W/L/D
```

这解决长连接状态污染。

### KL 1k 两个 block 复测

| block | W / L / D |
|---|---:|
| 995000–995004 | 2 / 3 / 0 |
| 995005–995009 | 0 / 4 / 1 |
| 合计 10 局 | **2 / 7 / 1** |

### 结论

1. Block 评估基础设施已经可用。
2. KL 1k 在干净 block 下是 **2W/7L/1D**，并不优于 B1。
3. 之前 15 局 7/7/1 是短块 + 噪声的乐观结果。
4. 当前 KL 1k 不能作为新基线。
5. 不应该继续扩 5k/50k。

## 最终判断（当前阶段）

```text
B1 BC adapter 仍是最好模型
league / independent CTDE / KL 1k 都没有超过 B1
```

### 下一步

1. 保留 B1 作为交付基线；
2. league 暂停；
3. 若要继续，转 offline RL（IQL/AWAC）或先做更大规模的数据/并行环境；
4. 每次评估使用 block 重启协议；
5. 不再用 2k/5k 短跑判断 MARL 成败。
