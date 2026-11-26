"""BC warm-start for a shared A1/A2 actor from scripted teacher demos."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy

ID1 = torch.tensor([1.0, 0.0]); ID2 = torch.tensor([0.0, 1.0])


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--init", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--a2-adapter-only", action="store_true")
    p.add_argument("--ego-centric", action="store_true")
    a = p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    d = np.load(a.dataset)
    o1 = torch.as_tensor(d["obs1"], dtype=torch.float32); o2 = torch.as_tensor(d["obs2"], dtype=torch.float32)
    a1 = torch.as_tensor(d["act1"], dtype=torch.long); a2 = torch.as_tensor(d["act2"], dtype=torch.long)
    ep_ids = d["episodeIds"]
    episodes = [np.where(ep_ids == e)[0] for e in np.unique(ep_ids)]
    model = RecurrentEntityPointerPolicy(hidden=128, heads=4, obs_v2=True, identity_size=2,
                                         a2_adapter=a.a2_adapter_only)
    if a.init:
        ck = torch.load(a.init, map_location="cpu"); model.load_state_dict(ck.get("state_dict", ck), strict=False)
    if a.a2_adapter_only:
        for name, param in model.named_parameters():
            param.requires_grad = "a2_adapter" in name
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=a.lr); ce = nn.CrossEntropyLoss()
    for epoch in range(a.epochs):
        total = 0.0; n = 0; correct = 0
        order = np.random.permutation(len(episodes))
        for ei in order:
            ep = episodes[ei]
            h1 = h2 = None
            for idx in ep:
                slots = ((o2, a2, ID2),) if a.a2_adapter_only else ((o1, a1, ID1), (o2, a2, ID2))
                for slot, (obs, target, ident) in enumerate(slots):
                    if a.a2_adapter_only:
                        slot = 1
                    hidden = h1 if slot == 0 else h2
                    out = model.forward_obs(obs[idx], max_entities=7, hidden=hidden, identity=ident)
                    loss = ce(out.target_logits, target[idx, 0:1])
                    for j, head in enumerate(out.action_logits):
                        loss = loss + ce(head, target[idx, j + 1:j + 2])
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
                    if slot == 0: h1 = (out.hidden[0].detach(), out.hidden[1].detach())
                    else: h2 = (out.hidden[0].detach(), out.hidden[1].detach())
                    total += float(loss); n += 1
                    correct += int((out.target_logits.argmax(-1) == target[idx, 0]).sum())
        print(f"epoch {epoch} loss={total/max(n,1):.3f} target_acc={correct/max(n,1):.3f}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hidden": 128, "obs_v2": True,
                "ego_centric": bool(a.ego_centric),
                "identity_size": 2, "a2_adapter": a.a2_adapter_only}, out / "policy.pt")
    (out / "metrics.json").write_text(json.dumps({"samples": int(n), "target_acc": correct / max(n, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
