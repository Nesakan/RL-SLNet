import unittest
import torch
import numpy as np

from hybrid_slnet.models.slnet_backbone import SLNetBackbone
from hybrid_slnet.models.rl_agent import ActorCriticPolicy
from hybrid_slnet.models.hybrid_model import HybridSLNet
from hybrid_slnet.rl.ts_env import TimeSeriesForecastEnv
from hybrid_slnet.utils.metrics import all_metrics, KStest, ExpectedCalibrationError


class TestHybridSLNet(unittest.TestCase):
    def setUp(self):
        self.B = 2
        self.L_in = 720
        self.pred_len = 96
        self.V = 7
        self.d_model = 32
        self.layer_num = 3
        self.patch_size = [6, 24, 168]
        self.boundary = [48, 336]

    def test_backbone_forward(self):
        backbone = SLNetBackbone(
            pred_len=self.pred_len,
            layer_num=self.layer_num,
            basic_input=336,
            patch_size=self.patch_size,
            boundary=self.boundary,
            bins=100,
            d_model=self.d_model
        )
        x = torch.randn(self.B, self.L_in, self.V)
        gt = torch.randn(self.B, self.pred_len, self.V)

        out = backbone(x, GT=gt)
        self.assertEqual(out['pred'].shape, (self.B, self.pred_len, self.V))
        self.assertEqual(out['confidence'].shape, (self.B, self.pred_len, self.V))
        self.assertEqual(out['match_probs'].shape, (self.B, self.pred_len, self.V, 101))
        self.assertEqual(out['gt_quant'].shape, (self.B, self.V, self.pred_len))

    def test_policy_forward(self):
        state_dim = 12
        policy = ActorCriticPolicy(state_dim=state_dim, hidden_dim=32, delta_scale=0.5)
        state = torch.randn(self.B, self.pred_len, self.V, state_dim)

        action, log_prob, value = policy.get_action(state)
        self.assertEqual(action.shape, (self.B, self.pred_len, self.V, 2))
        self.assertEqual(log_prob.shape, (self.B, self.pred_len, self.V, 1))
        self.assertEqual(value.shape, (self.B, self.pred_len, self.V, 1))

        # Test evaluate_actions
        val, lp, ent = policy.evaluate_actions(state, action)
        self.assertEqual(val.shape, (self.B, self.pred_len, self.V, 1))
        self.assertEqual(lp.shape, (self.B, self.pred_len, self.V, 1))
        self.assertEqual(ent.shape, (self.B, self.pred_len, self.V, 1))

    def test_hybrid_model_end_to_end(self):
        hybrid = HybridSLNet(
            pred_len=self.pred_len,
            layer_num=self.layer_num,
            basic_input=336,
            patch_size=self.patch_size,
            boundary=self.boundary,
            bins=100,
            d_model=self.d_model
        )
        x = torch.randn(self.B, self.L_in, self.V)
        gt = torch.randn(self.B, self.pred_len, self.V)

        # 1. Base inference mode
        base_out = hybrid(x, GT=gt, use_rl=False)
        self.assertEqual(base_out['pred'].shape, (self.B, self.pred_len, self.V))

        # 2. Hybrid RL inference mode
        hyb_out = hybrid(x, GT=gt, missing_ratio=0.3, use_rl=True, deterministic=True)
        self.assertEqual(hyb_out['pred'].shape, (self.B, self.pred_len, self.V))
        self.assertEqual(hyb_out['confidence'].shape, (self.B, self.pred_len, self.V))
        self.assertEqual(hyb_out['delta'].shape, (self.B, self.pred_len, self.V))
        self.assertEqual(hyb_out['kappa'].shape, (self.B, self.pred_len, self.V))

    def test_env_rewards(self):
        hybrid = HybridSLNet(
            pred_len=self.pred_len,
            layer_num=self.layer_num,
            basic_input=336,
            patch_size=self.patch_size,
            boundary=self.boundary,
            bins=100,
            d_model=self.d_model
        )
        env = TimeSeriesForecastEnv(hybrid)

        pred_refined = torch.randn(self.B, self.pred_len, self.V)
        conf_calibrated = torch.rand(self.B, self.pred_len, self.V)
        gt = torch.randn(self.B, self.pred_len, self.V)
        delta = torch.randn(self.B, self.pred_len, self.V)

        reward, stats = env.compute_reward(pred_refined, conf_calibrated, gt, delta)
        self.assertEqual(reward.shape, (self.B, self.pred_len, self.V))
        self.assertIn('r_acc', stats)
        self.assertIn('r_cal', stats)
        self.assertIn('r_smooth', stats)

    def test_metrics(self):
        pred = np.array([[1.0, 2.0], [3.0, 4.0]])
        true = np.array([[1.1, 1.9], [3.2, 3.8]])
        conf = np.array([[0.9, 0.8], [0.85, 0.95]])

        m = all_metrics(pred, true, conf)
        self.assertGreater(m['mse'], 0.0)
        self.assertGreater(m['mae'], 0.0)
        self.assertGreater(m['smape'], 0.0)
        self.assertIn('ks_pvalue', m)
        self.assertIn('ece', m)


if __name__ == '__main__':
    unittest.main()
