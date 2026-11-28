import os
import time
import argparse
import numpy as np
import torch
from hybrid_slnet.models.hybrid_model import HybridSLNet
from hybrid_slnet.rl.ts_env import TimeSeriesForecastEnv
from hybrid_slnet.rl.ppo_trainer import PPOTrainer
from hybrid_slnet.utils.data_factory import get_data_loader
from hybrid_slnet.utils.metrics import all_metrics


def train_hybrid_rl(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    print(f"[Hybrid RL-SLNet] Training on device: {device}")

    # Data loaders
    train_dataset, train_loader = get_data_loader(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='train',
        batch_size=args.batch_size,
        basic_input=args.basic_input,
        pred_len=args.pred_len,
        missing_ratio=args.missing_ratio,
        buffer_len=args.buffer_len
    )

    val_dataset, val_loader = get_data_loader(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='val',
        batch_size=args.batch_size,
        basic_input=args.basic_input,
        pred_len=args.pred_len,
        missing_ratio=args.missing_ratio,
        buffer_len=args.buffer_len
    )

    # Initialize Hybrid Model
    model = HybridSLNet(
        pred_len=args.pred_len,
        layer_num=args.layer_num,
        basic_input=args.basic_input,
        patch_size=args.patch_size,
        boundary=args.boundary,
        bins=args.bins,
        d_model=args.d_model,
        dropout=args.dropout,
        rl_hidden_dim=args.rl_hidden_dim,
        delta_scale=args.delta_scale
    ).to(device)

    # Load pretrained backbone if provided
    if args.backbone_ckpt and os.path.exists(args.backbone_ckpt):
        print(f"Loading pretrained SLNet backbone weights from: {args.backbone_ckpt}")
        model.backbone.load_state_dict(torch.load(args.backbone_ckpt, map_location=device))
    else:
        print("Warning: Training RL policy without pretrained backbone checkpoint!")

    # RL Environment and PPO Trainer
    env = TimeSeriesForecastEnv(
        hybrid_model=model,
        lambda_acc=args.lambda_acc,
        lambda_cal=args.lambda_cal,
        lambda_smooth=args.lambda_smooth,
        gamma_err=args.gamma_err
    )

    trainer = PPOTrainer(
        hybrid_model=model,
        env=env,
        lr=args.rl_lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        ppo_epochs=args.ppo_epochs,
        mini_batch_size=args.mini_batch_size
    )

    os.makedirs(args.save_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.save_dir, f'hybrid_rl_slnet_{args.data_path}_pl{args.pred_len}_ms{args.missing_ratio}.pth')
    best_val_score = float('-inf')

    print(f"Starting PPO Policy Training for {args.rl_epochs} epochs...")

    for epoch in range(args.rl_epochs):
        t0 = time.time()
        train_rewards = []
        train_policy_losses = []
        train_val_losses = []

        for step, batch in enumerate(train_loader):
            if args.max_steps_per_epoch is not None and step >= args.max_steps_per_epoch:
                break
            stats = trainer.train_step(batch, device=device, missing_ratio=args.missing_ratio)
            train_rewards.append(stats['reward'])
            train_policy_losses.append(stats['policy_loss'])
            train_val_losses.append(stats['value_loss'])

            if (step + 1) % 25 == 0 or (step + 1) == len(train_loader) or (args.max_steps_per_epoch and (step + 1) == args.max_steps_per_epoch):
                print(f"Epoch [{epoch+1}/{args.rl_epochs}] Step [{step+1}/{len(train_loader) if not args.max_steps_per_epoch else args.max_steps_per_epoch}] | "
                      f"Reward: {np.mean(train_rewards[-20:]):.4f} | "
                      f"Pi Loss: {np.mean(train_policy_losses[-20:]):.4f} | "
                      f"V Loss: {np.mean(train_val_losses[-20:]):.4f}", flush=True)

        # Validation on Hybrid Model
        model.eval()
        base_mses, hybrid_mses = [], []
        base_maes, hybrid_maes = [], []
        cal_pvalues = []

        with torch.no_grad():
            for batch in val_loader:
                input_x = batch['seq_full'].to(device)
                gt = batch['ground_truth'].to(device)

                # Standalone baseline
                base_res = model(input_x, GT=gt, missing_ratio=args.missing_ratio, use_rl=False)
                # Hybrid refined
                hybrid_res = model(input_x, GT=gt, missing_ratio=args.missing_ratio, use_rl=True, deterministic=True)

                p_base = base_res['pred'].cpu().numpy()
                p_hyb = hybrid_res['pred'].cpu().numpy()
                c_hyb = hybrid_res['confidence'].cpu().numpy()
                y_true = gt.cpu().numpy()

                base_mses.append(np.mean((p_base - y_true) ** 2))
                hybrid_mses.append(np.mean((p_hyb - y_true) ** 2))
                base_maes.append(np.mean(np.abs(p_base - y_true)))
                hybrid_maes.append(np.mean(np.abs(p_hyb - y_true)))

        mean_base_mse = np.mean(base_mses)
        mean_hyb_mse = np.mean(hybrid_mses)
        mean_base_mae = np.mean(base_maes)
        mean_hyb_mae = np.mean(hybrid_maes)
        improvement = ((mean_base_mse - mean_hyb_mse) / mean_base_mse) * 100.0

        print(f"\n--- Validation Epoch [{epoch+1}/{args.rl_epochs}] ({time.time()-t0:.2f}s) ---")
        print(f"Base SLNet MSE:   {mean_base_mse:.5f} | MAE: {mean_base_mae:.5f}")
        print(f"Hybrid RL-SLNet:  {mean_hyb_mse:.5f} | MAE: {mean_hyb_mae:.5f} | MSE Reduction: {improvement:+.2f}%\n")

        # Optimization score balances MSE reduction with positive reward
        val_score = -mean_hyb_mse
        if val_score > best_val_score:
            best_val_score = val_score
            torch.save({
                'model_state_dict': model.state_dict(),
                'policy_state_dict': model.policy.state_dict(),
                'backbone_state_dict': model.backbone.state_dict(),
                'best_hyb_mse': mean_hyb_mse,
                'improvement': improvement
            }, best_ckpt_path)
            print(f"  >>> Best Hybrid RL-SLNet model saved to {best_ckpt_path}!\n")

    return best_ckpt_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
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
    parser.add_argument('--missing_ratio', type=float, default=0.30)
    parser.add_argument('--backbone_ckpt', type=str, default=None)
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
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--rl_epochs', type=int, default=5)
    parser.add_argument('--max_steps_per_epoch', type=int, default=100)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints_hybrid')

    args = parser.parse_args()
    train_hybrid_rl(args)
