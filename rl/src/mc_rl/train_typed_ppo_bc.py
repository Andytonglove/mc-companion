"""BC warm-start + PPO fine-tune on the 170-dim typed skeleton."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from mc_rl.selfplay_bc import Policy
from mc_rl.typed_envs import TypedCombatEnv
LOAD={"weapon":"iron_sword","shield":False,"armor":"none"}

def main():
 ap=argparse.ArgumentParser();ap.add_argument("--timesteps",type=int,default=8000);ap.add_argument("--urls",default="http://127.0.0.1:8890,http://127.0.0.1:8891,http://127.0.0.1:8892,http://127.0.0.1:8893");ap.add_argument("--bc",default="runs/typed-bc-rule.pt");args=ap.parse_args()
 urls=[u.strip() for u in args.urls.split(",") if u.strip()]
 env=SubprocVecEnv([lambda u=u: TypedCombatEnv(u,task="combat",loadout=LOAD,opponent="skeleton") for u in urls])
 model=PPO("MlpPolicy",env,n_steps=256,batch_size=64,n_epochs=4,learning_rate=3e-4,
  gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.01,
  policy_kwargs=dict(net_arch=[128,128]),verbose=1)
 bc=Policy(obs_dim=170);bc.load_state_dict(torch.load(args.bc,map_location="cpu"));bc.eval()
 # copy BC trunk/action heads into SB3 MLP policy
 with torch.no_grad():
  pe=model.policy.mlp_extractor.policy_net; fe=model.policy.mlp_extractor.value_net
  pe[0].weight.copy_(bc.body[0].weight);pe[0].bias.copy_(bc.body[0].bias)
  pe[2].weight.copy_(bc.body[2].weight);pe[2].bias.copy_(bc.body[2].bias)
  # value net first layer reuse trunk, last random
  fe[0].weight.copy_(bc.body[0].weight);fe[0].bias.copy_(bc.body[0].bias)
  W=torch.cat([h.weight for h in bc.heads],dim=0);b=torch.cat([h.bias for h in bc.heads],dim=0)
  model.policy.action_net.weight.copy_(W);model.policy.action_net.bias.copy_(b)
 print("bc copied",flush=True)
 model.learn(total_timesteps=args.timesteps)
 out=Path(f"runs/typed-ppo-bc-{args.timesteps}");out.mkdir(parents=True,exist_ok=True);model.save(out/"policy.zip")
 env.close()
 ev=TypedCombatEnv(urls[0],task="combat",loadout=LOAD,opponent="skeleton");w=0
 for seed in (40001,40002,40003,40004,40005):
  o,info=ev.reset(seed=seed,options={"task":"combat","opponent":"skeleton"});st=None;start=np.ones((1,),dtype=bool);done=False;n=0
  while not done and n<100:
   a,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
   o,r,term,trunc,info=ev.step(a);done=term or trunc;n+=1
  k=info.get("targetHealth",20)<=0 or info.get("killConfirmed");w+=int(k);print(seed,n,info.get("targetHealth"),info.get("selfHealth"),k,flush=True)
 print("wins",w,"/5");(out/"eval.txt").write_text(f"wins {w}/5\n");ev.close()
if __name__=="__main__":main()
