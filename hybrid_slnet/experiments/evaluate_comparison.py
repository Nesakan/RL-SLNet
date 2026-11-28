import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from hybrid_slnet.models.hybrid_model import HybridSLNet
from hybrid_slnet.utils.data_factory import get_data_loader
from hybrid_slnet.utils.metrics import all_metrics, KStest, ExpectedCalibrationError


def heuristic_smooth(pred, window=3):
    """
    Applies moving average heuristic smoothing along time horizon dimension.
    """
    if window <= 1:
        return pred
    kernel = np.ones(window) / window
    smoothed = np.empty_like(pred)
    # pred shape: [h, V]
    for v in range(pred.shape[1]):
        smoothed[:, v] = np.convolve(pred[:, v], kernel, mode='same')
    return smoothed


def evaluate_comparison(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    print(f"\n========================================================")
    print(f"   RL-SLNet Comprehensive Comparative Evaluation        ")
    print(f"   Dataset: {args.data_path} | Pred Length: {args.pred_len} | Missing Ratio: {args.missing_ratio}")
    print(f"========================================================\n")

    test_dataset, test_loader = get_data_loader(
        root_path=args.root_path,
        data_path=args.data_path,
        flag='test',
        batch_size=1,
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

    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Loading checkpoint from: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
    else:
        print(f"Warning: Checkpoint not found at {args.checkpoint}! Evaluating randomly initialized model.")

    model.eval()

    # Track metrics
    methods = ['Base SLNet (Paper)', 'SLNet + Smoothing', 'Proposed RL-SLNet']
    metrics = {m: {'mse': [], 'mae': [], 'smape': [], 'ks_pvalue': [], 'ece': [], 'latency_ms': []} for m in methods}

    max_samples = getattr(args, 'max_test_samples', None)
    eval_limit = max_samples if max_samples else len(test_loader)
    print(f"Evaluating {eval_limit} test instances...")

    with torch.no_grad():
        for step, batch in enumerate(test_loader):
            if max_samples and step >= max_samples:
                break
            input_x = batch['seq_full'].to(device)
            gt = batch['ground_truth'].to(device)
            y_true = gt.squeeze(0).cpu().numpy()

            # 1. Base SLNet
            t0 = time.time()
            base_out = model(input_x, GT=gt, missing_ratio=args.missing_ratio, use_rl=False)
            t_base = (time.time() - t0) * 1000.0

            p_base = base_out['pred'].squeeze(0).cpu().numpy()
            c_base = base_out['confidence'].squeeze(0).cpu().numpy()

            m_base = all_metrics(p_base, y_true, c_base)
            metrics['Base SLNet (Paper)']['mse'].append(m_base['mse'])
            metrics['Base SLNet (Paper)']['mae'].append(m_base['mae'])
            metrics['Base SLNet (Paper)']['smape'].append(m_base['smape'])
            metrics['Base SLNet (Paper)']['ks_pvalue'].append(m_base['ks_pvalue'])
            metrics['Base SLNet (Paper)']['ece'].append(m_base['ece'])
            metrics['Base SLNet (Paper)']['latency_ms'].append(t_base)

            # 2. Heuristic Smoothing
            t0 = time.time()
            p_smooth = heuristic_smooth(p_base, window=3)
            t_smooth = t_base + (time.time() - t0) * 1000.0

            m_smooth = all_metrics(p_smooth, y_true, c_base)
            metrics['SLNet + Smoothing']['mse'].append(m_smooth['mse'])
            metrics['SLNet + Smoothing']['mae'].append(m_smooth['mae'])
            metrics['SLNet + Smoothing']['smape'].append(m_smooth['smape'])
            metrics['SLNet + Smoothing']['ks_pvalue'].append(m_smooth['ks_pvalue'])
            metrics['SLNet + Smoothing']['ece'].append(m_smooth['ece'])
            metrics['SLNet + Smoothing']['latency_ms'].append(t_smooth)

            # 3. Proposed RL-SLNet
            t0 = time.time()
            hyb_out = model(input_x, GT=gt, missing_ratio=args.missing_ratio, use_rl=True, deterministic=True)
            t_hyb = (time.time() - t0) * 1000.0

            p_hyb = hyb_out['pred'].squeeze(0).cpu().numpy()
            c_hyb = hyb_out['confidence'].squeeze(0).cpu().numpy()

            m_hyb = all_metrics(p_hyb, y_true, c_hyb)
            metrics['Proposed RL-SLNet']['mse'].append(m_hyb['mse'])
            metrics['Proposed RL-SLNet']['mae'].append(m_hyb['mae'])
            metrics['Proposed RL-SLNet']['smape'].append(m_hyb['smape'])
            metrics['Proposed RL-SLNet']['ks_pvalue'].append(m_hyb['ks_pvalue'])
            metrics['Proposed RL-SLNet']['ece'].append(m_hyb['ece'])
            metrics['Proposed RL-SLNet']['latency_ms'].append(t_hyb)

            if (step + 1) % 500 == 0 or (step + 1) == len(test_loader):
                print(f"  Processed [{step+1}/{len(test_loader)}] samples...")

    # Aggregate summaries
    summary_rows = []
    print("\n" + "=" * 80)
    print(f"{'Method':<24} | {'MSE':<8} | {'MAE':<8} | {'SMAPE (%)':<10} | {'KS P-value':<10} | {'ECE':<8} | {'Latency':<8}")
    print("-" * 80)

    for m in methods:
        mean_mse = np.mean(metrics[m]['mse'])
        mean_mae = np.mean(metrics[m]['mae'])
        mean_smape = np.mean(metrics[m]['smape'])
        mean_ks = np.mean(metrics[m]['ks_pvalue'])
        mean_ece = np.mean(metrics[m]['ece'])
        mean_lat = np.mean(metrics[m]['latency_ms'])

        summary_rows.append({
            'Method': m,
            'Dataset': args.data_path,
            'Pred_Len': args.pred_len,
            'Missing_Ratio': args.missing_ratio,
            'MSE': mean_mse,
            'MAE': mean_mae,
            'SMAPE': mean_smape,
            'KS_Pvalue': mean_ks,
            'ECE': mean_ece,
            'Latency_ms': mean_lat
        })

        print(f"{m:<24} | {mean_mse:<8.4f} | {mean_mae:<8.4f} | {mean_smape:<10.2f} | {mean_ks:<10.4f} | {mean_ece:<8.4f} | {mean_lat:<8.2f} ms")

    print("=" * 80 + "\n")

    # Save summary
    os.makedirs(args.results_dir, exist_ok=True)
    df = pd.DataFrame(summary_rows)
    csv_file = os.path.join(args.results_dir, f'comparison_{args.data_path}_pl{args.pred_len}_ms{args.missing_ratio}.csv')
    df.to_csv(csv_file, index=False)
    print(f"Detailed comparison saved to: {csv_file}")

    return df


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
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--rl_hidden_dim', type=int, default=64)
    parser.add_argument('--delta_scale', type=float, default=0.3)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--results_dir', type=str, default='./results_hybrid')
    parser.add_argument('--max_test_samples', type=int, default=500)

    args = parser.parse_args()
    evaluate_comparison(args)
