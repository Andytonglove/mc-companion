"""5k-step typed RecurrentPPO probe on the skeleton."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from mc_rl.typed_envs import TypedCombatEnv

LOAD={"weapon":"iron_sword","shield":False,"armor":"none"}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--timesteps",type=int,default=5000);ap.add_argument("--opponent",default="skeleton");ap.add_argument("--seed",type=int,default=1);ap.add_argument("--urls",default="http://127.0.0.1:8890");args=ap.parse_args()
    urls=[u.strip() for u in args.urls.split(",") if u.strip()]
    factories=[lambda u=u: TypedCombatEnv(u,task="combat",loadout=LOAD,opponent=args.opponent) for u in urls]
    env=SubprocVecEnv(factories) if len(factories)>1 else DummyVecEnv(factories)
    model=RecurrentPPO("MlpLstmPolicy",env,n_steps=256,batch_size=64,n_epochs=4,
        learning_rate=3e-4,gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.01,
        policy_kwargs=dict(lstm_hidden_size=128,n_lstm_layers=1),seed=args.seed,verbose=1)
    model.learn(total_timesteps=args.timesteps)
    out=Path(f"runs/typed-rnn-{args.opponent}-{args.timesteps}-{len(urls)}env");out.mkdir(parents=True,exist_ok=True)
    model.save(out/"policy.zip")
    wins=0
    eval_env=TypedCombatEnv(urls[0],task="combat",loadout=LOAD,opponent=args.opponent)
    for seed in (40001,40002,40003,40004,40005):
        obs,info=eval_env.reset(seed=seed,options={"task":"combat","opponent":args.opponent});state=None;start=np.ones((1,),dtype=bool);done=False;n=0
        while not done and n<100:
            act,state=model.predict(obs,state=state,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
            obs,r,term,trunc,info=eval_env.step(act);done=term or trunc;n+=1
        k=info.get("targetHealth",20)<=0 or info.get("killConfirmed");wins+=int(k);print("eval",seed,n,info.get("targetHealth"),info.get("selfHealth"),k,flush=True)
    print("wins",wins,"/5")
    (out/"eval.txt").write_text(f"wins {wins}/5\n")
    eval_env.close()
    env.close()

if __name__=="__main__": main()
