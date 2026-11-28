import torch
import torch.nn as nn
import numpy as np


class TimeSeriesForecastEnv:
    """
    Environment simulating long-term forecasting trajectory refinement for RL policy training.
    """
    def __init__(self, hybrid_model, lambda_acc=1.0, lambda_cal=0.5, lambda_smooth=0.1, gamma_err=2.0):
        self.hybrid_model = hybrid_model
        self.lambda_acc = lambda_acc
        self.lambda_cal = lambda_cal
        self.lambda_smooth = lambda_smooth
        self.gamma_err = gamma_err

    def compute_reward(self, pred_refined, conf_calibrated, ground_truth, delta, base_pred=None):
        """
        Computes multi-objective reward:
        1. Accuracy improvement (reduced MSE / MAE relative to ground truth).
        2. Calibration alignment (confidence reliably tracking true error).
        3. Smoothness (penalizing jerky / noisy residual adjustments).
        """
        # Absolute error per element: [B, h, V]
        abs_err = torch.abs(pred_refined - ground_truth)
        sq_err = (pred_refined - ground_truth) ** 2

        # 1. Accuracy reward
        r_acc = -(sq_err + abs_err)

        if base_pred is not None:
            # Add relative improvement bonus if refined prediction is closer to GT than base
            base_sq_err = (base_pred - ground_truth) ** 2
            improvement_bonus = torch.clamp(base_sq_err - sq_err, min=-1.0, max=1.0)
            r_acc = r_acc + 0.5 * improvement_bonus

        # 2. Calibration alignment reward
        # Map error to ideal confidence target: high error -> low confidence, low error -> high confidence
        with torch.no_grad():
            err_max = torch.amax(abs_err, dim=(1, 2), keepdim=True) + 1e-6
            norm_err = abs_err / err_max
            target_conf = torch.exp(-self.gamma_err * norm_err)

        r_cal = -torch.abs(conf_calibrated - target_conf)

        # 3. Smoothness reward along temporal horizon dimension (dim=1)
        if pred_refined.shape[1] > 1:
            delta_diff = delta[:, 1:, :] - delta[:, :-1, :]
            smooth_penalty = delta_diff ** 2
            # Pad first step to maintain shape [B, h, V]
            smooth_penalty = torch.cat([smooth_penalty[:, :1, :], smooth_penalty], dim=1)
            r_smooth = -smooth_penalty
        else:
            r_smooth = torch.zeros_like(r_acc)

        total_reward = (
            self.lambda_acc * r_acc +
            self.lambda_cal * r_cal +
            self.lambda_smooth * r_smooth
        )

        return total_reward, {
            'r_acc': r_acc.mean().item(),
            'r_cal': r_cal.mean().item(),
            'r_smooth': r_smooth.mean().item()
        }
