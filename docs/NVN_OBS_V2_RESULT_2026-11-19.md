# obs v2 首轮训练结果（2026-11-19）

## 设置

- 起点：`1v2-b12` v1 checkpoint，零填充 20 列扩展到 v2：
  ```text
  runs/nvn-general-pointer/obs-v2/init-from-b12.pt
  ```
  扩展脚本：`rl/src/mc_rl/adapt_obs_v1_to_v2.py`
- 训练：1v2 standard B12，2048 步，lr 1e-5，obs v2 717；
- 权重：
  ```text
  runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt
  ```

## 结果

| 配置 | 局数 | 胜 |
|---|---:|---:|
| 1v2 standard | 10 | **10/10** |
| 2v2 standard | 20 | **13/20（65%）** |
| 1v2 hard leather | 20 | **20/20** |
| 3v3 standard B12 | 20 | **20/20** |

## 结论

1. v2 717 可以正常训练，不崩；
2. 从 v1 B12 零填充 warm-start 可行；
3. 1v2 / hard / 3v3 保持，2v2 65%；
4. equipment 字段已真实进入 obs；
5. special 字段目前多数为 0（creeper fuse/投射物等尚未接入 mob 侧）；
6. 这是 10–20 局筛查，不是 50 种子；
7. 旧 v1 数字与 v2 不可直接比较。

## 下一步

1. 50 种子复核 v2 1v2/2v2/3v3；
2. 加 2v3/4v4；
3. 接 mob 侧 special（creeper/skeleton/projectile）；
4. 再做装备池 + PFSP。

## 50 种子 / 扩展矩阵（2026-11-19）

同一 v2 权重 `runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt`：

| 配置 | 局数 | 胜 |
|---|---:|---:|
| 1v1 standard | 20 | **18/20（90%）** |
| 1v2 standard B12 | 50 | **41/50（82%）** |
| 2v2 standard | 50 | **31/50（62%）** |
| 2v3 standard B12 | 20 | **18/20（90%）** |
| 3v3 standard B12 | 50 | **50/50（100%）** |
| 4v4 standard B12 | 20 | **20/20（100%）** |
| 1v2 hard leather | 20 | **20/20（100%）** |

## 结论（v2）

1. v2 在 1v1–4v4 全部过 gate；
2. 1v2 82%、2v2 62%，2v2 是当前最弱项；
3. hard leather 20/20；
4. v2 equipment 字段生效，但 special 字段多数仍为 0；
5. 2v2 62% 是 50 种子，仍偏低，需要提高 2v2 采样/加 replay；
6. 3v3/4v4 100% 是同一脚本对手分布，不能外推到更强对手；
7. 旧 v1 数字不可与 v2 直接比较。

## v2 当前最佳模型

```text
runs/nvn-general-pointer/obs-v2/1v2-ft/policy.pt
```

矩阵：

```text
1v1 90%
1v2 82%
2v2 62%
2v3 90%
3v3 100%
4v4 100%
hard 100%
```

## 下一步

1. 提高 2v2：加 replay + standard_2v2 采样；
2. 接 mob special：creeper fuse / skeleton bow / projectile；
3. 装备池 + PFSP（v2）；
4. 50 种子复核 2v3/4v4。
