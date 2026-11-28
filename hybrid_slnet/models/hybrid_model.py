import torch
import torch.nn as nn
from hybrid_slnet.models.slnet_backbone import SLNetBackbone
from hybrid_slnet.models.rl_agent import ActorCriticPolicy


class HybridSLNet(nn.Module):
    """
    RL-SLNet: Hybrid Deep Reinforcement Learning Architecture for Time Series Forecasting.
    Combines SLNet's Super-Long Input Sequence representation learning with an
    Actor-Critic Policy Controller for dynamic trajectory residual refinement and uncertainty calibration.
    """
    def __init__(self, pred_len, layer_num, basic_input, patch_size, boundary,
                 bins=100, d_model=32, dropout=0.05, rl_hidden_dim=64, delta_scale=0.5):
        super(HybridSLNet, self).__init__()
        self.pred_len = pred_len
        self.d_model = d_model
        self.layer_num = layer_num
        self.dec_d_model = d_model // (2 ** (layer_num - 1))

        # SLNet Deep Learning Backbone
        self.backbone = SLNetBackbone(
            pred_len=pred_len,
            layer_num=layer_num,
            basic_input=basic_input,
            patch_size=patch_size,
            boundary=boundary,
            bins=bins,
            d_model=d_model,
            dropout=dropout
        )

        # State dim: D_dec (latent representation) + 1 (pred) + 1 (confidence) + 1 (missing_rate) + 1 (norm_time)
        self.state_dim = self.dec_d_model + 4

        # RL Policy Network
        self.policy = ActorCriticPolicy(
            state_dim=self.state_dim,
            hidden_dim=rl_hidden_dim,
            delta_scale=delta_scale
        )

    def construct_state(self, y_repr, pred, confidence, missing_ratio=0.0):
        """
        Builds state tensor for the RL policy.
        :param y_repr: [B, V, h, D_dec]
        :param pred: [B, h, V]
        :param confidence: [B, h, V]
        :param missing_ratio: float or tensor [B, 1]
        :return: state tensor [B, h, V, state_dim]
        """
        B, V, h, D_dec = y_repr.shape
        device = y_repr.device

        # Transpose latent representation to [B, h, V, D_dec]
        z = y_repr.permute(0, 2, 1, 3)

        # Expand scalars / vectors
        pred_feat = pred.unsqueeze(-1)  # [B, h, V, 1]
        conf_feat = confidence.unsqueeze(-1)  # [B, h, V, 1]

        # Normalized horizon index tau in [0, 1]
        tau = torch.linspace(0.0, 1.0, steps=h, device=device).view(1, h, 1, 1).expand(B, h, V, 1)

        # Missing ratio feature
        if isinstance(missing_ratio, (float, int)):
            m_feat = torch.full((B, h, V, 1), float(missing_ratio), device=device)
        else:
            m_feat = missing_ratio.view(B, 1, 1, 1).expand(B, h, V, 1)

        state = torch.cat([z, pred_feat, conf_feat, m_feat, tau], dim=-1)
        return state

    def forward(self, x, GT=None, missing_ratio=0.0, use_rl=True, deterministic=True):
        """
        End-to-end forward pass.
        """
        backbone_out = self.backbone(x, GT=GT)

        base_pred = backbone_out['pred']
        base_conf = backbone_out['confidence']
        y_repr = backbone_out['y_repr']

        if not use_rl:
            return {
                'pred': base_pred,
                'confidence': base_conf,
                'base_pred': base_pred,
                'base_conf': base_conf,
                'backbone_out': backbone_out
            }

        # Construct RL state
        state = self.construct_state(y_repr, base_pred, base_conf, missing_ratio)

        # Policy step
        action, log_prob, value = self.policy.get_action(state, deterministic=deterministic)

        delta = action[..., 0]  # Residual [B, h, V]
        kappa = action[..., 1]  # Calibration offset [B, h, V]

        refined_pred = base_pred + delta
        calibrated_conf = torch.clamp(base_conf + kappa, min=0.0, max=1.0)

        return {
            'pred': refined_pred,
            'confidence': calibrated_conf,
            'base_pred': base_pred,
            'base_conf': base_conf,
            'delta': delta,
            'kappa': kappa,
            'state': state,
            'action': action,
            'log_prob': log_prob,
            'value': value,
            'backbone_out': backbone_out
        }
