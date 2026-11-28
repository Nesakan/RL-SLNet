import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal


class ActorCriticPolicy(nn.Module):
    """
    Actor-Critic Network for continuous trajectory refinement and confidence calibration.
    
    Actor outputs:
      1. delta (residual correction to point forecast)
      2. kappa (continuous calibration delta to smooth and re-align discrete token confidence)
    
    Critic outputs:
      State-value estimate V(s)
    """
    def __init__(self, state_dim, hidden_dim=64, delta_scale=0.5):
        super(ActorCriticPolicy, self).__init__()
        self.state_dim = state_dim
        self.delta_scale = delta_scale

        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU()
        )

        # Actor head: mean for delta (residual) and kappa (confidence adjustment)
        # Action dim = 2 (delta, kappa)
        self.actor_mean = nn.Linear(hidden_dim, 2)
        # Learnable log standard deviation
        self.actor_logstd = nn.Parameter(torch.zeros(1, 2) - 0.5)

        # Critic head
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, state):
        features = self.shared_net(state)
        raw_mean = self.actor_mean(features)
        
        # Mean delta bounded by delta_scale, mean kappa bounded in [-0.5, 0.5]
        mean_delta = torch.tanh(raw_mean[..., 0:1]) * self.delta_scale
        mean_kappa = torch.tanh(raw_mean[..., 1:2]) * 0.5
        mean = torch.cat([mean_delta, mean_kappa], dim=-1)

        logstd = torch.clamp(self.actor_logstd, min=-2.0, max=1.0)
        std = torch.exp(logstd).expand_as(mean)

        value = self.critic_head(features)
        return mean, std, value

    def get_action(self, state, deterministic=False):
        mean, std, value = self.forward(state)
        dist = Normal(mean, std)

        if deterministic:
            action = mean
        else:
            action = dist.rsample()

        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob, value

    def evaluate_actions(self, state, actions):
        mean, std, value = self.forward(state)
        dist = Normal(mean, std)

        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return value, log_prob, entropy
