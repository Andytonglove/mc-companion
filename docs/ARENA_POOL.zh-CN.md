# 多 Arena 并行擂台采集

## 架构

```text
Minecraft 1.21.6 dedicated server (:25568, RCON :25577)
  ├─ arena 0  x=0      SelfPlayA0 / SelfPlayB0  → bridge :8899
  ├─ arena 1  x=1000   SelfPlayA1 / SelfPlayB1  → bridge :8900
  ├─ arena 2  x=2000   SelfPlayA2 / SelfPlayB2  → bridge :8901
  └─ arena 3  x=3000   SelfPlayA3 / SelfPlayB3  → bridge :8902
```

每个 arena 2 个 bot；4 arena = 8 bots。  
每个 bridge 独立 TCP，可并行 step。

## 启动

```bash
# 1) server
MC_RL_SERVER_DIR=.server-rl2 node tools/start-rl-server.mjs

# 2) 4 个 arena / 8 bots
ARENA_COUNT=4 node tools/start-arena-pool.mjs

# 3) 并行擂台采集
cd rl
.venv/bin/python -B -m mc_rl.run_tournament \
  --ports 8899,8900,8901,8902 \
  --steps 3000 \
  --out runs/tournament
```

## 擂台规则

- 每个 arena 一场 1v1；
- 胜者留在原 side；
- 败者被策略池中的下一个 challenger 替换；
- 超时/双死则双方替换；
- 对手池：`teacher`、`dagger`、`p0`、`p1`、`random`。

## 数据

输出：

```text
runs/tournament/data.npz
runs/tournament/stats.json
```

`data.npz`：

```text
obsA (N,40)
actA (N,9)
rewA (N,)
obsB (N,40)
actB (N,9)
rewB (N,)
done (N,)
aPolicy (N,)
bPolicy (N,)
```

`stats.json`：步数、比赛数、错误数、steps/s、各策略胜场。

## 实测

| arena 数 | bots | steps/s | 状态 |
|---:|---:|---:|---|
| 1 | 2 | ~16 | 稳定 |
| 3 | 6 | 27.5 | 稳定 |
| 4 | 8 | 32–35 | 短/中期稳定 |
| 8 | 16 | — | 过载，RCON timeout |

3000 步 / 4 arena：

```text
32.1 steps/s
30 matches
0 errors
0 bot timeouts
```

## 限制

- 只验证 arena 0–3；4–7 数据包存在但未做长跑验证；
- 当前只支持 2 bots/arena；
- bot 掉线不会自动重连；`start-arena-pool` 只在 bridge 进程退出时重启；
- 长时间运行仍建议每 10–15 分钟检查一次 `list`；
- 采集数据尚未接入训练循环，目前是离线 `data.npz`。
