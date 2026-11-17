"""Recurrent behavior cloning for entity-attention + pointer (episode sequences)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mc_rl.entity_pointer import RecurrentEntityPointerPolicy, FlatRecurrentPointerPolicy

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--hidden',type=int,default=128)
    p.add_argument('--max-entities',type=int,default=7)
    p.add_argument('--forward-weight',type=float,default=4.0)
    p.add_argument('--attack-weight',type=float,default=2.0)
    p.add_argument('--seed',type=int,default=12)
    p.add_argument('--truncate',type=int,default=16)
    p.add_argument('--flat',action='store_true')
    p.add_argument('--init',default='')
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--target-n',type=int,default=5)
    p.add_argument('--obs-size',type=int,default=334)
    a=p.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    d=np.load(a.dataset); obs=torch.as_tensor(d['observations'],dtype=torch.float32)
    acts=torch.as_tensor(d['actions'],dtype=torch.long); ep_ids=d['episodeIds']
    episodes=[np.where(ep_ids==e)[0] for e in np.unique(ep_ids)]
    rng=np.random.default_rng(a.seed); rng.shuffle(episodes)
    split=max(1,int(len(episodes)*0.8)); train_eps=episodes[:split]; val_eps=episodes[split:]
    cls=FlatRecurrentPointerPolicy if a.flat else RecurrentEntityPointerPolicy
    model=cls(hidden=a.hidden,heads=4,obs_size=a.obs_size,target_n=a.target_n) if a.flat else cls(hidden=a.hidden,heads=4)
    if a.init:
        ck=torch.load(a.init,map_location='cpu'); model.load_state_dict(ck['state_dict'] if 'state_dict' in ck else ck)
    opt=torch.optim.Adam(model.parameters(),lr=a.lr); ce=nn.CrossEntropyLoss()
    def run(eps, train):
        total=0.0; n=0; correct=0; hc=[0]*8
        for ep in eps:
            hidden=None; loss_seg=torch.zeros(())
            for t,idx in enumerate(ep):
                x=obs[idx].unsqueeze(0); y=acts[idx]
                out=model.forward_obs(x,a.max_entities,hidden)
                loss=2.0*ce(out.target_logits,y[0:1])
                for i,logits in enumerate(out.action_logits):
                    w=a.forward_weight if i==0 else (a.attack_weight if i==3 else 1.0)
                    loss=loss+w*ce(logits,y[i+1:i+2])
                if train:
                    # Keep the graph across the segment so the LSTM gets real
                    # BPTT; only detach at the truncation boundary.
                    loss_seg = loss_seg + loss
                    boundary = (t+1) % a.truncate == 0 or t == len(ep)-1
                    if boundary:
                        (loss_seg / max(len(ep),1)).backward()
                        nn.utils.clip_grad_norm_(model.parameters(),0.5); opt.step(); opt.zero_grad()
                        loss_seg = torch.zeros(())
                        hidden=(out.hidden[0].detach(),out.hidden[1].detach())
                    else:
                        hidden=out.hidden
                else:
                    hidden=out.hidden
                total+=float(loss); n+=1
                correct+=int((out.target_logits.argmax(-1)==y[0]).sum())
                hc[0]+=int((out.target_logits.argmax(-1)==y[0]).sum())
                for i,logits in enumerate(out.action_logits):
                    hc[i+1]+=int((logits.argmax(-1)==y[i+1]).sum())
        return total/max(n,1), correct/max(n,1), [c/max(n,1) for c in hc]
    for epoch in range(a.epochs):
        tr=run(train_eps,True); va=run(val_eps,False)
        if epoch%10==0 or epoch==a.epochs-1:
            print(f"epoch {epoch}/{a.epochs} train={tr[0]:.3f} target={tr[1]:.3f} val={va[0]:.3f} target={va[1]:.3f} forward={va[2][1]:.3f} attack={va[2][4]:.3f}",flush=True)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'hidden':a.hidden,'max_entities':a.max_entities,'obs_size':a.obs_size,'target_n':a.target_n},out/'rnn_bc.pt')
    (out/'metrics.json').write_text(json.dumps({'train_target':tr[1],'val_target':va[1],'val_forward':va[2][1],'val_attack':va[2][4],'episodes':len(episodes)},indent=2))
    return 0

if __name__=='__main__': raise SystemExit(main())
