# 标准对手池 + PFSP（2026-11-19）

## 目标

把训练从“单一脚本对手”扩展为：

```text
standard + 合法 hard + 多配置
```

并按 PFSP 动态调整采样，避免 hard-only 微调造成 standard 遗忘。

## 对手池

代码：`rl/src/mc_rl/opponent_pool.py`

| profile | 队伍 | B HP | 行为 | 装备 | 距离 | 依据 |
|---|---|---:|---|---|---:|---|
| standard_1v2 | 1v2 | 12 | standard | default | 3.5 | 当前分布 |
| hard_none_1v2 | 1v2 | 12 | aggressive | none | 3.5 | teacher 10/10 |
| hard_leather_1v2 | 1v2 | 12 | aggressive | leather | 3.2 | teacher 10/10 |
| standard_2v2 | 2v2 | 20 | standard | default | 3.5 | 队友/双敌 |

不放入主池：

```text
aggressive / iron / 2.8 -> teacher 0/10
aggressive / iron / 3.2 -> teacher 0/10
```

它们只能作为“超难/不可赢”评估，不是训练目标。

## PFSP

权重：

```text
w_i = (1 - win_rate_i + eps)^alpha
p_i = w_i / sum(w)
```

含义：

- 对当前模型**胜率高**的对手，降权；
- 对当前模型**胜率低**的对手，升权；
- 初始无统计时 uniform；
- `eps=0.05` 防止权重归零；
- `alpha=1.0` 默认，越大越偏向弱项。

实现：

```python
pool.sample(rng)
pool.update(profile, learner_won)
pool.probabilities()
pool.save("opponent_pool.json")
```

## 训练用法

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_entity_pointer_ppo \
  --recurrent --nvn --port 8930 \
  --init runs/nvn-general-pointer/1v2-b12/policy.pt \
  --opponent-pool --pfsp-alpha 1.0 \
  --steps 2048 --lr 3e-5 \
  --a-size 1 --b-size 2 --b-hp 12 \
  --out runs/nvn-general-pointer/pfsp-ft
```

说明：

- `--a-size/--b-size/--b-hp` 是训练环境的基础尺寸；
- 每个 episode reset 时从池中采样 profile，并用该 profile 的 sizes/HP/behavior/gear/distance；
- 评估仍用固定 `--b-behavior/--b-gear/--distance`，用于回归；
- 训练结束写 `opponent_pool.json`，含每 profile 的 wins/games/win_rate/probability。

## 验收

训练后至少测：

| 配置 | gate |
|---|---:|
| 1v2 standard | ≥40% |
| 1v2 hard leather | ≥60% |
| 2v2 standard | ≥60% |
| 3v3 standard | ≥60% |

不能只看 hard 提升；standard 掉点就是遗忘。

## 说明

- 当前池是**脚本对手池**，不是 learned population；
- 历史 checkpoint 作为对手需要 bridge 支持 B 队 learner controller，尚未接入；
- 先把脚本池 + PFSP 跑通，再接 checkpoint pool。

## 首轮 PFSP 微调结果（2026-11-19）

设置：

- 起点：`1v2-b12` pointer；
- 池：standard_1v2 / hard_none_1v2 / hard_leather_1v2 / standard_2v2；
- 2048 步，lr 3e-5，alpha 1.0；
- 池内统计（训练结束）：

| profile | games | wins | win rate |
|---|---:|---:|---:|
| standard_1v2 | 65 | 4 | 6% |
| hard_none_1v2 | 3 | 3 | 100% |
| hard_leather_1v2 | 6 | 6 | 100% |
| standard_2v2 | 2 | 0 | 0% |

固定评估：

```text
1v2 standard：1/10
```

## 结论

1. PFSP 按预期把采样集中到弱项（standard_1v2 65/76）。
2. 但 2048 步 PPO 在该分布上把 standard 1v2 从 44/50 打到 1/10，**训练崩溃**。
3. 不是 PFSP 公式错，而是：
   - 学习率/步数不适合这种混合池；
   - 没有 replay/DAgger，快速覆盖；
   - standard_1v2 的 win rate 统计一开始就低，导致过度采样。
4. 该模型不能替换 B12 通用模型。

## 修正方向

1. 降低 lr（1e-5）并缩短单次更新；
2. PFSP 加概率下限/温度（避免 85% 采样单一 profile）；
3. 加 replay：每轮保留 standard 样本；
4. 先只混 standard_1v2 + standard_2v2，再加 hard；
5. 训练中周期评估 standard，掉点就回滚。

## 修正版 PFSP（2026-11-19）

修正项：

- lr：3e-5 → **1e-5**；
- PFSP alpha：1.0 → **0.5**；
- 新增 `--pfsp-floor 0.15`，防止单一 profile 吃掉 batch；
- 新增 `--standard-warmup-steps 256`，先用 standard 1v2 稳定，再进池；
- 总步数 512（warmup 256 + pool 256），只做筛查。

命令：

```bash
.venv/bin/python -B -m mc_rl.train_entity_pointer_ppo \
  --recurrent --nvn --port 8930 \
  --a-size 1 --b-size 2 --b-hp 12 --max-entities 7 \
  --opponent-pool --pfsp-alpha 0.5 --pfsp-floor 0.15 \
  --standard-warmup-steps 256 \
  --init runs/nvn-general-pointer/1v2-b12/policy.pt \
  --steps 512 --lr 1e-5 \
  --out runs/nvn-general-pointer/pfsp-ft3
```

结果（短筛查）：

| 配置 | 胜 |
|---|---:|
| 1v2 standard | **23/25（92%）** |
| 1v2 hard leather | **20/20（100%）** |
| 2v2 standard | **13/20（65%）** |

池统计：

```text
standard_1v2   2 games
hard_none      1
hard_leather   3
standard_2v2   1
probability: standard_1v2 0.57, 其他 0.14（floor 生效）
```

## 解释

- 没有出现上一轮 1/10 的崩溃；
- standard 保持 92%，hard 100%，2v2 65%；
- 但这是 **25/20/20 局筛查**，不是 50 种子；
- 训练只 512 步、池只走了 7 局，统计很小；
- 不能当最终结论，只能说明修正方向有效。

## 下一步

1. 用 2048+ 步、50 种子重跑；
2. 加 replay/周期评估，防止 2v2 下滑；
3. 把 `standard_2v2` 采样比例提高；
4. 再加 3v3/4v4 profile。

## 2048 步长跑（2026-11-19）

设置：

- 起点：`pfsp-ft3`（512 步修正版）；
- 2048 步，lr 1e-5，alpha 0.5，floor 0.15，warmup 512；
- 同一对手池。

结果：

| 配置 | 评估 |
|---|---:|
| 1v2 standard | **3/10（30%）** |
| 1v2 hard leather | **10/10（100%）** |
| 2v2 standard | **6/10（60%）** |

池统计（训练结束）：

| profile | games | wins | win rate |
|---|---:|---:|---:|
| standard_1v2 | 31 | 0 | 0% |
| hard_none_1v2 | 6 | 6 | 100% |
| hard_leather_1v2 | 6 | 6 | 100% |
| standard_2v2 | 8 | 6 | 75% |

概率：standard_1v2 0.47，hard 各 0.14，2v2 0.25。

## 结论

1. 512 步短跑：standard 92%、hard 100%、2v2 65%；
2. 2048 步长跑：standard 30%、hard 100%、2v2 60%；
3. **延长训练过拟合 hard，standard 崩溃**；
4. PFSP 公式+floor 仍不能阻止策略向 hard 偏移；
5. 不能继续“固定步数长跑”，必须加**周期评估 + best checkpoint + 早停**。

## 下一步（必须）

1. `--eval-every N`：每隔 N 步评估 standard；
2. 保存 best（按 standard 1v2 + 2v2 综合）；
3. standard 掉点立即回滚/停止；
4. 加 replay/DAgger；
5. 不要用 2048 步连续训练直接当结果。
