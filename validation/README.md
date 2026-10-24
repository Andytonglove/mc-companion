# validation/ — 证据说明

这里的文件是**在某台机器上实际执行**得到的证据，不是质量保证书。重跑可能得到不同数字；
没有重跑的结论一律标"未验证"。

| 文件 | 生成方式 | 覆盖范围 |
|---|---|---|
| `verification-summary.json` | `node scripts/verify-all.mjs` | executor 类型检查/构建/编译产物测试、planner pytest、rl unittest、tools 自测；含退出码、耗时、可解析的测试计数与 git 提交 |
| `live-skill-acceptance.json` | `node scripts/live-acceptance.mjs` | 真实 Minecraft 1.21.6 专服 + 运行中的 executor：health/技能目录/RCON 场景搭建/合成链/放置/装备回读/采矿双证/采集/同实体击杀/68 格小屋。**bot-only**：不需要主人账号 |
| `advanced-live-results.json` | `node tools/verify-advanced-live.mjs` | 只读 HTTP 验收：health、13 技能、observation、candidates、一次独立 inventory 计划。默认不发 cancel/fault |
| `rl-live-verification.json` | `node tools/verify-rl-live.mjs --allow-rcon-kill` | RL 桥协议（401/409/重复步/致死/重置）。本次未运行（需要 RL 专服与训练桥） |

## 本地实服验收的前置条件

- `.server/` 已执行 `node tools/setup-server.mjs --accept-eula`（JAR SHA1/size 校验通过）；
- 专服已启动（`MC_JAVA=/path/to/jdk21/bin/java node tools/start-server.mjs`）；
- executor 已连上专服并在 8766 提供服务（技能验收可用 `MC_DISABLE_REFLEX=1` 关闭反射，
  避免战斗计划被优先级 0 的自卫反射抢占；这是测试专用开关）；
- RCON 密码在 `.server/server.properties`，脚本只从该文件读取，不打印值。

## 不要做的事

- 不要把 `rl/runs/`、`planner/runs/` 里的 checkpoint/token/NPZ 当源码提交（已 ignore）。
- 不要把历史训练成绩当成本次重建的成绩；本次没有跑真实训练。
- 不要用"HTTP 202"或"计划被接受"当作动作完成；完成事实看 TaskResult 的 `data`/`metrics` 与世界/库存核验。
