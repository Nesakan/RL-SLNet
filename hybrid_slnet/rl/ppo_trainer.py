import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


class PPOTrainer:
    """
    Proximal Policy Optimization (PPO) Trainer for the Hybrid-SLNet Controller.
    """
    def __init__(self, hybrid_model, env, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5,
                 ppo_epochs=4, mini_batch_size=64):
        self.hybrid_model = hybrid_model
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.mini_batch_size = mini_batch_size

        # Only optimize the RL policy parameters, keeping the backbone frozen during RL phase
        self.optimizer = torch.optim.Adam(
            self.hybrid_model.policy.parameters(),
            lr=lr,
            eps=1e-5
        )

    def train_step(self, batch_data, device='cuda', missing_ratio=0.0):
        """
        Executes one PPO rollout and update cycle on a batch of data.
        """
        self.hybrid_model.eval()  # Backbone in eval
        self.hybrid_model.policy.train()

        input_x = batch_data['seq_full'].float().to(device)
        gt = batch_data['ground_truth'].float().to(device)

        # 1. Rollout with current policy (no gradients for rollout collection)
        with torch.no_grad():
            outputs = self.hybrid_model(input_x, GT=gt, missing_ratio=missing_ratio,
                                         use_rl=True, deterministic=False)
            pred = outputs['pred']
            conf = outputs['confidence']
            base_pred = outputs['base_pred']
            delta = outputs['delta']
            state = outputs['state']         # [B, h, V, state_dim]
            action = outputs['action']       # [B, h, V, 2]
            log_prob = outputs['log_prob']   # [B, h, V, 1]
            value = outputs['value']         # [B, h, V, 1]

            # Compute step-wise reward
            reward, reward_stats = self.env.compute_reward(
                pred_refined=pred,
                conf_calibrated=conf,
                ground_truth=gt,
                delta=delta,
                base_pred=base_pred
            )  # [B, h, V]
            reward = reward.unsqueeze(-1)  # [B, h, V, 1]

            # GAE Advantage calculation
            advantages = reward - value
            returns = reward

            # Flatten batch and horizon dimensions for PPO mini-batch updates
            flat_state = state.reshape(-1, self.hybrid_model.state_dim)
            flat_action = action.reshape(-1, 2)
            flat_old_log_prob = log_prob.reshape(-1, 1)
            flat_advantages = (advantages.reshape(-1, 1) - advantages.mean()) / (advantages.std() + 1e-8)
            flat_returns = returns.reshape(-1, 1)

        dataset = TensorDataset(flat_state, flat_action, flat_old_log_prob, flat_advantages, flat_returns)
        loader = DataLoader(dataset, batch_size=self.mini_batch_size, shuffle=True)

        total_policy_loss = 0.0
        total_val_loss = 0.0
        total_entropy = 0.0
        updates = 0

        # 2. PPO Optimization Epochs
        for _ in range(self.ppo_epochs):
            for s, a, old_lp, adv, ret in loader:
                new_val, new_lp, entropy = self.hybrid_model.policy.evaluate_actions(s, a)

                # Ratio: r(theta) = exp(new_log_prob - old_log_prob)
                ratio = torch.exp(new_lp - old_lp)

                # Clipped surrogate loss
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                val_loss = 0.5 * ((new_val - ret) ** 2).mean()

                # Entropy bonus
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.vf_coef * val_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.hybrid_model.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_val_loss += val_loss.item()
                total_entropy += entropy.mean().item()
                updates += 1

        stats = {
            'policy_loss': total_policy_loss / max(updates, 1),
            'value_loss': total_val_loss / max(updates, 1),
            'entropy': total_entropy / max(updates, 1),
            'reward': reward.mean().item(),
            **reward_stats
        }
        return stats
