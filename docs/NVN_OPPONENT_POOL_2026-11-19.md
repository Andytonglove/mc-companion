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
