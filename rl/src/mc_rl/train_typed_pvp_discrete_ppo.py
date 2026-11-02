from __future__ import annotations
import argparse, numpy as np, torch as th
from pathlib import Path
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common.utils import explained_variance
from mc_rl.typed_envs import TypedSelfPlayEnv
from mc_rl.discrete_actions import DiscreteCombatEnv

class BCPPO(RecurrentPPO):
    bc_coef: float = 1.0
    def set_bc(self, x, y, ids):
        self.bc_x = th.as_tensor(x, dtype=th.float32, device=self.device)
        self.bc_y = th.as_tensor(y, dtype=th.int64, device=self.device)
        self.bc_eps = sorted(set(ids.tolist()))
        self.bc_ep_idx = {e: np.where(ids == e)[0] for e in self.bc_eps}

    def _bc_loss(self):
        ep = np.random.choice(self.bc_eps)
        idx = th.as_tensor(self.bc_ep_idx[ep], dtype=th.long, device=self.device)
        obs = self.bc_x[idx].unsqueeze(0)
        act = self.bc_y[idx]
        starts = th.zeros((1, len(idx)), device=self.device); starts[0, 0] = 1
        states = (th.zeros(1, 1, 64, device=self.device), th.zeros(1, 1, 64, device=self.device))
        feats = self.policy.extract_features(obs)
        latent, _ = self.policy._process_sequence(feats, states, starts, self.policy.lstm_actor)
        latent = self.policy.mlp_extractor.forward_actor(latent)
        dist = self.policy._get_action_dist_from_latent(latent)
        return -dist.log_prob(act).mean()

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = self.clip_range_vf(self._current_progress_remaining) if self.clip_range_vf is not None else None
        entropy_losses, pg_losses, value_losses, clip_fractions, bc_losses = [], [], [], [], []
        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                mask = rollout_data.mask > 1e-8
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions, rollout_data.lstm_states, rollout_data.episode_starts)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages[mask].mean()) / (advantages[mask].std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -th.mean(th.min(advantages * ratio, advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range))[mask])
                pg_losses.append(policy_loss.item())
                clip_fractions.append(th.mean((th.abs(ratio - 1) > clip_range).float()[mask]).item())
                if clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(values - rollout_data.old_values, -clip_range_vf, clip_range_vf)
                value_loss = th.mean(((rollout_data.returns - values_pred) ** 2)[mask])
                value_losses.append(value_loss.item())
                entropy_loss = -th.mean(-log_prob[mask]) if entropy is None else -th.mean(entropy[mask])
                entropy_losses.append(entropy_loss.item())
                bc_loss = self._bc_loss(); bc_losses.append(bc_loss.item())
                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.bc_coef * bc_loss
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean(((th.exp(log_ratio) - 1) - log_ratio)[mask]).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    break
                self.policy.optimizer.zero_grad(); loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training: break
        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())
        self.logger.record('train/entropy_loss', np.mean(entropy_losses))
        self.logger.record('train/policy_gradient_loss', np.mean(pg_losses))
        self.logger.record('train/value_loss', np.mean(value_losses))
        self.logger.record('train/bc_loss', np.mean(bc_losses))
        self.logger.record('train/approx_kl', np.mean(approx_kl_divs))
        self.logger.record('train/clip_fraction', np.mean(clip_fractions))
        self.logger.record('train/loss', loss.item())
        self.logger.record('train/explained_variance', explained_var)
        self.logger.record('train/n_updates', self._n_updates, exclude='tensorboard')

p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2000);p.add_argument('--coef',type=float,default=1.0);a=p.parse_args()
d=np.load('runs/typed-pvp-passive-discrete-demos/demonstrations.npz')
env=DiscreteCombatEnv(TypedSelfPlayEnv(port=8899))
model=BCPPO.load('runs/typed-pvp-bc-discrete-passive/rnn_bc.zip',env=env,device='cpu',learning_rate=3e-5,n_epochs=1,target_kl=0.01,clip_range=0.1,ent_coef=0.0)
model.bc_coef=a.coef;model.set_bc(d['observations'],d['actions'],d['episodeIds'])
model._last_obs=None;model._last_episode_starts=np.ones((1,),dtype=np.float32)
z=(th.zeros(1,1,64),th.zeros(1,1,64));model._last_lstm_states=RNNStates(pi=z,vf=z)
model.learn(total_timesteps=a.steps)
out=Path(f'runs/typed-pvp-bc-inloss-{a.steps}');out.mkdir(parents=True,exist_ok=True);model.save(out/'policy.zip')
w=0
for seed in range(164201,164211):
 e=TypedSelfPlayEnv(port=8899);o,info=e.reset(seed=seed);st=None;start=np.ones((1,),dtype=bool);done=False;n=0
 while not done and n<100:
  act,st=model.predict(o,state=st,episode_start=start,deterministic=True);start=np.zeros((1,),dtype=bool)
  o,r,term,trunc,info=e.step(act);done=term or trunc;n+=1
 k=bool(info.get('bDied')) or info.get('oppHealth',20)<=0;w+=int(k);print(seed,n,info.get('oppHealth'),info.get('bDied'),k,flush=True);e.close()
print('wins',w,'/10');(out/'eval.txt').write_text(f'wins {w}/10\n');env.close()
