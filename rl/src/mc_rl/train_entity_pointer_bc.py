"""Behavior-cloning smoke for the entity-attention + pointer policy.

This proves the new architecture can consume the real 334-d typed demos and
learn the scripted target/action labels.  It is not a PPO/NvN training result.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mc_rl.entity_pointer import K_ENTITIES, EntityPointerPolicy, masks_from_slot, obs_to_tokens


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-entities", type=int, default=4)
    p.add_argument("--forward-weight", type=float, default=1.0)
    p.add_argument("--attack-weight", type=float, default=1.0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    data = np.load(a.dataset)
    obs = torch.as_tensor(data["observations"], dtype=torch.float32)
    acts = torch.as_tensor(data["actions"], dtype=torch.long)
    n = len(obs)
    idx = torch.randperm(n)
    split = int(n * 0.8)
    train_idx, val_idx = idx[:split], idx[split:]
    model = EntityPointerPolicy(hidden=a.hidden, heads=4)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    ce = nn.CrossEntropyLoss()
    def run(indices, train):
        total = 0.0; correct = 0; total_n = 0; head_correct = [0]*8
        for start in range(0, len(indices), a.batch_size):
            batch = indices[start:start + a.batch_size]
            x = obs[batch]; y = acts[batch]
            s, slot, team, types = obs_to_tokens(x, a.max_entities)
            mask = masks_from_slot(slot)
            tmask = masks_from_slot(slot, target_only=True)
            if train: opt.zero_grad()
            out = model(s, slot, team, types, mask, tmask)
            loss = 2.0 * ce(out.target_logits, y[:, 0])
            for i, logits in enumerate(out.action_logits):
                weight = 1.0
                if i == 0: weight = a.forward_weight
                if i == 3: weight = a.attack_weight
                loss = loss + weight * ce(logits, y[:, i + 1])
            if train:
                loss.backward(); opt.step()
            elif not torch.isfinite(loss):
                raise RuntimeError("non-finite eval loss")
            total += float(loss) * len(batch); total_n += len(batch)
            correct += int((out.target_logits.argmax(-1) == y[:, 0]).sum())
            head_correct[0] += int((out.target_logits.argmax(-1) == y[:, 0]).sum())
            for i, logits in enumerate(out.action_logits):
                head_correct[i+1] += int((logits.argmax(-1) == y[:, i+1]).sum())
        return total / max(total_n, 1), correct / max(total_n, 1), [c / max(total_n, 1) for c in head_correct]
    for epoch in range(a.epochs):
        tr_loss, tr_acc, tr_heads = run(train_idx, True)
        va_loss, va_acc, va_heads = run(val_idx, False)
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch}/{a.epochs} train_loss={tr_loss:.4f} train_target={tr_acc:.3f} val_loss={va_loss:.4f} val_target={va_acc:.3f} val_forward={va_heads[1]:.3f} val_attack={va_heads[4]:.3f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": a.hidden, "max_entities": a.max_entities}, out / "entity_pointer_bc.pt")
    (out / "metrics.json").write_text(json.dumps({"train_loss": tr_loss, "train_target_acc": tr_acc, "val_loss": va_loss, "val_target_acc": va_acc, "samples": n, "max_entities": a.max_entities}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
