"""PPO on PvP with a BC auxiliary update after every rollout."""
from __future__ import annotations
import argparse, numpy as np, torch
from pathlib import Path
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.callbacks import BaseCallback
from mc_rl.typed_envs import TypedSelfPlayEnv

p=argparse.ArgumentParser();p.add_argument('--timesteps',type=int,default=2000);p.add_argument('--bc-data',default='runs/typed-pvp-full-rule-demos/demonstrations.npz');a=p.parse_args()
data=np.load(a.bc_data,allow_pickle=True);X=torch.as_tensor(data['observations'],dtype=torch.float32);Y=torch.as_tensor(data['actions'],dtype=torch.int64)
env=TypedSelfPlayEnv(port=8899)
model=RecurrentPPO.load('runs/typed-pvp-bc-full/rnn_bc.zip',device='cpu',learning_rate=3e-5,n_epochs=1,target_kl=0.01,clip_range=0.1,ent_coef=0.0,n_steps=512)
model.set_env(env);model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
z=(torch.zeros(1,1,64),torch.zeros(1,1,64));model._last_lstm_states=RNNStates(pi=z,vf=z)
bc_opt=torch.optim.Adam(model.policy.parameters(),lr=5e-5)
def bc_step():
 idx=torch.randint(0,len(X),(64,))
 obs=X[idx].unsqueeze(0);act=Y[idx]
 starts=torch.zeros((1,64));starts[0,0]=1
 states=(torch.zeros(1,1,64),torch.zeros(1,1,64))
 feats=model.policy.extract_features(obs)
 latent,_=model.policy._process_sequence(feats,states,starts,model.policy.lstm_actor)
 latent=model.policy.mlp_extractor.forward_actor(latent)
 dist=model.policy._get_action_dist_from_latent(latent)
 loss=-dist.log_prob(act).mean()
 bc_opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.policy.parameters(),0.5);bc_opt.step()
orig_train=model.train
def anchored_train(gradient_steps=None,batch_size=64):
 out=orig_train()
 for _ in range(4): bc_step()
 return out
model.train=anchored_train
model.learn(total_timesteps=a.timesteps)
try:
 del model.train
except AttributeError:
 pass
out=Path(f'runs/typed-pvp-ppo-bc-{a.timesteps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(150601,150611):
 o,info=env.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=env.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True)
print('wins',w,'/10');(out/'eval.txt').write_text(f'wins {w}/10\n');env.close()
