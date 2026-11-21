# B1 装备矩阵筛查（2026-11-21）

## 结果

B1 adapter（2v2，10 局筛查）：

| B gear | 结果 |
|---|---:|
| none | **10/10** |
| leather | **10/10** |
| iron | **0/10** |
| diamond | 未测 |

## 关键：iron 场景不合法

teacher 在 1v2 B12 standard + iron 下：

```text
0/10
```

说明 iron 这一档**不是模型能力问题，而是场景失衡**：

- scripted teacher 都赢不了；
- 2v2 两个 iron B 更不可能公平；
- 不能把 0/10 当作 B1 的装备泛化失败。

## 结论

1. B1 对 **none / leather** 装备没有明显掉点；
2. iron/diamond 当前不是有效评测目标；
3. 想测高装备，需要先让 A 队也升级（铁甲/药水）或减少 B 数量；
4. 在公平装备条件下再谈 gear-conditioned BC/DAgger；
5. 现在不做 iron/diamond 微调。

## 下一步

- 用 `tools/multi-mob-bridge.mjs` 作为参考，接入 NvN mob；
- 先做 1v1 zombie / skeleton / creeper；
- 再做 1v2 mixed；
- 高装备场景等 A 队装备/消耗品可配置后再测。
