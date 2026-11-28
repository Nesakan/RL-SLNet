"""
Master Experiment Runner for RL-SLNet (Hybrid Deep Reinforcement Learning for Super-Long Time Series Forecasting)
Runs:
  1. Backbone training (SLNet representation learning)
  2. RL Policy training (PPO trajectory refinement & calibration)
  3. Comparative evaluation across metrics: MSE, MAE, SMAPE, KS-test P-value, ECE, and Latency
"""
import os
import sys
import argparse
import pandas as pd

from hybrid_slnet.experiments.train_backbone import train_backbone
from hybrid_slnet.experiments.train_hybrid_rl import train_hybrid_rl
from hybrid_slnet.experiments.evaluate_comparison import evaluate_comparison


def run_pipeline(args):
    print("=" * 80)
    print("      LAUNCHING RL-SLNet FULL RESEARCH PIPELINE      ")
    print("=" * 80)

    # 1. Train or load backbone
    if args.skip_backbone_train and args.backbone_ckpt and os.path.exists(args.backbone_ckpt):
        print(f"[Phase 1] Using existing backbone checkpoint: {args.backbone_ckpt}")
        backbone_ckpt = args.backbone_ckpt
    else:
        print("\n[Phase 1] Pretraining SLNet Deep Learning Backbone...")
        backbone_ckpt = train_backbone(args)

    # 2. Train RL Policy
    args.backbone_ckpt = backbone_ckpt
    print("\n[Phase 2] Training Actor-Critic Policy with PPO...")
    hybrid_ckpt = train_hybrid_rl(args)

    # 3. Comprehensive Evaluation
    args.checkpoint = hybrid_ckpt
    print("\n[Phase 3] Running Comprehensive Comparative Benchmarking...")
    results_df = evaluate_comparison(args)

    print("\n" + "=" * 80)
    print("      PIPELINE COMPLETED SUCCESSFULLY!      ")
    print("=" * 80)
    return results_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="RL-SLNet Master Pipeline")
    parser.add_argument('--root_path', type=str, default='./SLNet/data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--basic_input', type=int, default=336)
    parser.add_argument('--buffer_len', type=int, default=2688)
    parser.add_argument('--layer_num', type=int, default=3)
    parser.add_argument('--patch_size', type=int, nargs='+', default=[6, 24, 168])
    parser.add_argument('--boundary', type=int, nargs='+', default=[48, 336])
    parser.add_argument('--bins', type=int, default=100)
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--lambda_ce', type=float, default=0.1)
    parser.add_argument('--learning_rate', type=float, default=0.0003)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--missing_ratio', type=float, default=0.30)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints_hybrid')

    # RL params
    parser.add_argument('--backbone_ckpt', type=str, default=None)
    parser.add_argument('--skip_backbone_train', action='store_true', default=False)
    parser.add_argument('--rl_hidden_dim', type=int, default=64)
    parser.add_argument('--delta_scale', type=float, default=0.3)
    parser.add_argument('--lambda_acc', type=float, default=1.0)
    parser.add_argument('--lambda_cal', type=float, default=0.5)
    parser.add_argument('--lambda_smooth', type=float, default=0.1)
    parser.add_argument('--gamma_err', type=float, default=2.0)
    parser.add_argument('--rl_lr', type=float, default=0.0003)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--clip_eps', type=float, default=0.2)
    parser.add_argument('--vf_coef', type=float, default=0.5)
    parser.add_argument('--ent_coef', type=float, default=0.01)
    parser.add_argument('--ppo_epochs', type=int, default=3)
    parser.add_argument('--mini_batch_size', type=int, default=64)
    parser.add_argument('--rl_epochs', type=int, default=3)
    parser.add_argument('--max_steps_per_epoch', type=int, default=100)

    # Eval params
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--results_dir', type=str, default='./results_hybrid')
    parser.add_argument('--max_test_samples', type=int, default=500)

    args = parser.parse_args()
    run_pipeline(args)
