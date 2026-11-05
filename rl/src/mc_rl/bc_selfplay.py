"""Collect teacher data on the 40-dim self-play bridge and train a PPO-shaped BC policy."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from mc_rl.selfplay_env import SelfPlayEnv
from mc_rl.teacher40 import teacher_action40

OUT=Path('runs/bc-selfplay');OUT.mkdir(parents=True,exist_ok=True)
H=240

def collect():
    obs=[]; acts=[]; ep_meta=[]
    env=SelfPlayEnv(port=8899)
    for op,nseed in [(0,30),(1,10),(2,10)]:
        for seed in range(179400,179400+nseed):
            o,info=env.reset(seed=seed,options={'opponent':op,'max_steps':H});done=False;n=0;ep_obs=[];ep_act=[]
            while not done and n<260:
                a=teacher_action40(o);ep_obs.append(o.copy());ep_act.append(a.copy())
                o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1
            obs.extend(ep_obs);acts.extend(ep_act);ep_meta.append({'op':op,'seed':seed,'steps':n,'bDied':bool(info.get('bDied'))})
            print('collect',op,seed,n,'win',info.get('bDied'),flush=True)
    env.close()
    O=np.asarray(obs,dtype=np.float32);A=np.asarray(acts,dtype=np.int64)
    np.savez_compressed(OUT/'teacher_data.npz',obs=O,actions=A,meta=np.array(ep_meta,dtype=object))
    return O,A,ep_meta

def build_model():
    env=DummyVecEnv([lambda: SelfPlayEnv(port=8899)])
    model=PPO('MlpPolicy',env,device='cpu',seed=21)
    return model,env

def train_bc(O,A,epochs=200,init_path=None,save_path=None):
    if init_path:
        model=PPO.load(init_path,device='cpu'); env=DummyVecEnv([lambda: SelfPlayEnv(port=8899)]); model.set_env(env)
    else:
        model,env=build_model()
    nvec=np.asarray(model.action_space.nvec,dtype=np.int64)
    n=len(O);idx=np.random.RandomState(42).permutation(n);cut=int(n*0.8);tr=idx[:cut];va=idx[cut:]
    opt=th.optim.Adam(model.policy.parameters(),lr=1e-3)
    metrics=[]
    for ep in range(epochs):
        model.policy.train();perm=np.random.permutation(tr);tot=0;count=0
        for i in range(0,len(perm),64):
            b=perm[i:i+64];ob=th.as_tensor(O[b],dtype=th.float32);ac=th.as_tensor(A[b],dtype=th.long)
            feats=model.policy.extract_features(ob);lat=model.policy.mlp_extractor.forward_actor(feats);logits=model.policy.action_net(lat)
            loss=0.0;start=0
            for h,size in enumerate(nvec):
                loss=loss+F.cross_entropy(logits[:,start:start+size],ac[:,h]);start+=int(size)
            opt.zero_grad();loss.backward();opt.step();tot+=float(loss.detach())*len(b);count+=len(b)
        if ep%20==0 or ep==epochs-1:
            model.policy.eval();ce=0.0;correct=0;totn=0
            with th.no_grad():
                ob=th.as_tensor(O[va],dtype=th.float32);ac=th.as_tensor(A[va],dtype=th.long)
                feats=model.policy.extract_features(ob);lat=model.policy.mlp_extractor.forward_actor(feats);logits=model.policy.action_net(lat)
                start=0;loss=0.0
                for h,size in enumerate(nvec):
                    l=logits[:,start:start+size];loss=loss+F.cross_entropy(l,ac[:,h]);correct+=(l.argmax(1)==ac[:,h]).sum().item();start+=int(size)
                ce=float(loss)/len(nvec);acc=correct/(len(va)*len(nvec))
            metrics.append({'epoch':ep,'train_ce':round(tot/max(count,1),4),'val_ce':round(ce,4),'val_acc':round(acc,4)})
            print(metrics[-1],flush=True)
            (OUT/'metrics.json').write_text(json.dumps(metrics,indent=2))
    model.save(save_path or (OUT/'bc_policy.zip'));env.close()
    return model

def evaluate(model):
    res={}
    for op,nseed in [(0,10),(1,5),(2,5)]:
        w=0;ds=[];ts=[];ss=[];cb=[0]*9;steps=0;env=SelfPlayEnv(port=8899)
        for seed in range(179600,179600+nseed):
            o,info=env.reset(seed=seed,options={'opponent':op,'max_steps':H});done=False;n=0;cd=0;ct=0
            while not done and n<260:
                a,_=model.predict(o,deterministic=True);a=np.asarray(a).reshape(-1)
                for i,x in enumerate(a[:9]): cb[i]+=int(x)
                o,r,term,trunc,info=env.step(a);done=term or trunc;n+=1;steps+=1;cd+=float(info.get('dmgOpp',0));ct+=float(info.get('dmgSelf',0))
            w+=int(bool(info.get('bDied')));ds.append(cd);ts.append(ct);ss.append(n)
        res[str(op)]={'wins':w,'n':nseed,'dealt':round(float(np.mean(ds)),2),'taken':round(float(np.mean(ts)),2),'steps':round(float(np.mean(ss)),1),'heads':cb}
        print(op,res[str(op)],flush=True);env.close()
    return res

if __name__=='__main__':
    O,A,meta=collect()
    model=train_bc(O,A)
    ev=evaluate(model)
    (OUT/'eval.json').write_text(json.dumps({'eval':ev},indent=2))
