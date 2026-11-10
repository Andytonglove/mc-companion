# 同 server 多 arena 并行采样 pipeline（mc-companion）

适用于 multi-mob A 基座（`TargetLockEnv` / `MicroLockEnv`）的训练、评估和批量模拟。  
目标：**一个 MC server + 多个 arena**，用 `SubprocVecEnv` 并行采样；不再为每个 env 起一整个 server。

## TL;DR

- **单 server 上最多开 2 arena**：N=1 2.01 → N=2 3.34 steps/s（1.66×）；N=3/4 反而更慢。
- **多 server 时每 server 只开 1 arena**：2 server 4.39、3 server 5.06、4 server 5.95、5 server 7.85–8.79 steps/s（最高约 4.4×）。
- **多 server + 每 server 2 arena 只有 3.09 steps/s**，比“2 server ×1 arena”（4.39）和“1 server ×2 arena”（3.34）都差；不要这样配。
- 训练用 `--num-envs 2`（单 server 2 arena）或 `--num-envs 2` 配 2 个单 arena server；评估按 arena/端口分开跑。
- 实测 PPO：单 server 2 env 2,048 步 **706s**（约 2.9 steps/s）；单 env 约 1,111s（1.84 steps/s），约 1.57×。

## 架构

```
one Minecraft server (.server-rl2, 25568/25577)
  ├─ arena 0: x=0     bridge 8912  bot MultiMob0 / ally MultiMobAlly0
  ├─ arena 1: x=1000  bridge 8913  bot MultiMob1 / ally MultiMobAlly1
  └─ arena N: x=N*1000 bridge 8912+N ...
        │
        └─ SubprocVecEnv([TargetLockEnv(port=8912+i) ...])
```

每个 arena 独立：

- 地面/墙/目标在 `x = i*1000`；
- target tag `mm_a{i}_t{j}`，不会杀到别的 arena；
- bot/ally 名字唯一；
- 观察位置已改成 **arena-local**（`x - ARENA_X`），不能再用绝对 x。

## 相关文件

- `tools/multi-mob-bridge.mjs`：`MM_ARENA_ID`/`MM_ARENA_X`、per-arena tag、local obs。
- `tools/start-multi-mob-pool.mjs`：同 server 起 N 个 bridge。
- `rl/src/mc_rl/train_target_a_ppo.py`：`--num-envs N`，内部 `SubprocVecEnv`。
- `rl/src/mc_rl/bench_arena_pool.py`：吞吐 benchmark。
- `docs/TARGETING_MULTIARENA_2026-11-09.md`：首轮多 arena 结果。

## 启动

### 1. 起隔离服

```bash
# .server-rl2 已存在；EULA 已接受，端口 25568/25577，max-players 20
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs
```

等 `nc -z 127.0.0.1 25568` 成功。

### 2. 起 arena pool

```bash
ARENA_COUNT=2 \
ARENA_BASE_TCP=8912 \
MM_SERVER_PORT=25568 \
MM_RCON_PORT=25577 \
MM_RCON_PASSWORD_PATH=.server-rl2/server.properties \
node tools/start-multi-mob-pool.mjs
```

`ARENA_COUNT=2` 是当前推荐值；更高值会变慢，见 benchmark。

### 3. 检查

```bash
for p in 8912 8913; do nc -z 127.0.0.1 "$p" && echo "$p up"; done
node tools/rcon.mjs --port 25577 --password-file .server-rl2/server.properties "list"
```

应看到 `MultiMob0/1` 和 `MultiMobAlly0/1` 在线。

### 4. 训练

```bash
cd rl
.venv/bin/python -B -m mc_rl.train_target_a_ppo \
  --port 8912 --num-envs 2 \
  --steps 2048 \
  --demos runs/target-a-bc/demos.npz --pretrain-epochs 200 \
  --reward-mode task --target-credit 0.10 --clear-bonus 5.0 \
  --ally-penalty 1.0 --target-masked-penalty 1.0 \
  --n-steps 512 --batch-size 128 --checkpoint-every 512 \
  --eval-episodes 25 --seed 46 \
  --out runs/target-a-seed46
```

`--num-envs 2` 时端口是 `--port` 和 `--port+1`（8912/8913）。

### 5. 评估（并行）

两个 arena 可以同时各跑一个评估，不同输出文件：

```bash
cd rl
.venv/bin/python -B -m mc_rl.eval_a_checkpoint \
  --checkpoint runs/target-a-seed46/policy.zip --port 8912 \
  --episodes 25 --seed 60000 --out runs/target-a-seed46/eval-A.json &

.venv/bin/python -B -m mc_rl.eval_a_checkpoint \
  --checkpoint runs/target-a-seed46/policy.zip --port 8913 \
  --episodes 25 --seed 60025 --out runs/target-a-seed46/eval-B.json &
wait
```

评估仍按“同 checkpoint、同种子集”合并；不要用不同 arena 的不同种子直接比较。

### 6. Benchmark

```bash
cd rl
.venv/bin/python -B -m mc_rl.bench_arena_pool --ports 8912,8913 --steps 100
```

## 实测吞吐

同一 `.server-rl2`，`TargetLockEnv` + 随机动作，每次 100 环境步：

| arenas | total steps | elapsed | steps/s | per-env steps/s | vs N=1 |
|---:|---:|---:|---:|---:|---:|
| 1 | 100 | 49.73s | 2.01 | 2.01 | 1.00× |
| **2** | **200** | **59.88s** | **3.34** | 1.67 | **1.66×** |
| 3 | 300 | 128.51s | 2.33 | 0.78 | 1.16× |
| 4 | 400 | 263.31s | 1.52 | 0.38 | 0.76× |

结论：**同一 server 上 2 arena 最优；3/4 arena 受 server tick/CPU 限制，反而更慢**。不要默认开 4+。

### 多 server 扩展（每个 server 1 arena）

| servers × arenas/server | envs | elapsed | steps/s | vs 单 server 1 arena |
|---|---:|---:|---:|---:|
| 1 × 1 | 1 | 49.73s | 2.01 | 1.00× |
| 1 × 2 | 2 | 59.88s | 3.34 | 1.66× |
| 2 × 1 | 2 | 45.60s | 4.39 | 2.18× |
| 3 × 1 | 3 | 59.25s | 5.06 | 2.52× |
| 4 × 1 | 4 | 67.27s | 5.95 | 2.96× |
| 5 × 1 | 5 | 56.91–63.68s | 7.85–8.79 | 3.9–4.4× |
| **2 × 2** | 4 | 129.55s | **3.09** | **1.54×（反而差）** |

- **多 server 的最佳配法是每 server 1 arena**；2×2 把每个 server 压到 2 个 arena，吞吐反而低于 2×1。
- 5 server 已接近本机 CPU/内存上限，数字有波动；常规推荐 **2 server ×1 arena（4.39）** 或单 server ×2 arena（3.34）。
- 5 server 需要 5 个 Java 服（各 1.5G heap）+ 5 个 bridge；内存不够时退回 2 server。

PPO 实测（task outcome，2,048 步，seed45）：

- 2 env：706s，约 **2.9 steps/s**；
- 单 env：约 1,111s，约 **1.84 steps/s**；
- 训练加速约 **1.57×**。

## 已验证

- 2 arena 独立 reset、独立 target、独立 bot/ally；
- 4 个玩家同时在线（2 bot + 2 ally）；
- obs 不再含绝对 x 越界；
- per-arena tag 不会互杀 target；
- 50 种子评估 seed45：47/50、target 93.52%、masked42、友伤68、HP12.14（单 seed，仅记录）。

## 限制/注意

1. **一个 server 最多 20 玩家**；每个 arena 2 个玩家（bot+ally），4 arena 已 8 人；目标 mob 不计入玩家上限。
2. **N>2 会慢**：不是代码限制，是 server tick/CPU/进程调度；要更高吞吐应多 server（之前 2 server 方案约 2×），但会占更多内存/端口。
3. **arena 间距必须 1000**（`x=i*1000`），不要重叠；否则地面/目标/tag 会互相污染。
4. **不要全局 `kill @e[tag=mm_target]`**；会杀别的 arena。只 kill `mm_a{i}_t*`。
5. **观察不能用绝对 x**；bridge 已改 local，worker 不要绕过 bridge 自己算。
6. bridge 长跑仍可能 keepalive 超时；训练 checkpoint/评估分批，必要时重启 pool。
7. 这是训练/模拟 pipeline；真实 1.21.6 专服验收仍按原规则，需 code+tests 通过并取得用户确认。

## 复用检查清单

- [ ] `.server-rl2` 启动，25568 可连；
- [ ] `ARENA_COUNT=2` pool 启动，8912/8913 可连；
- [ ] `rcon list` 看到 2 bot + 2 ally；
- [ ] 每个 arena 独立 `reset` 成功，targets 2 个、ally 1 个；
- [ ] 训练 `--num-envs 2 --port 8912`；
- [ ] 评估按 arena 分开跑，合并时用相同种子集；
- [ ] 结束 kill pool 和 server，确认 25568/8912/8913 关闭。
