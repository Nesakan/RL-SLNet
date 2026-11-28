"""
Comprehensive Benchmark Runner & Table Generator for RL-SLNet
Executes single or multi-dimensional experiments across:
  - Prediction horizons: h in [96, 192, 336, 720]
  - Missingness ratios: alpha in [0.15, 0.30, 0.45, 0.60]
  - Datasets: ETTh1, etc.
Compiles all metrics into unified CSV, Markdown, and LaTeX tables for the paper.
"""
import os
import sys
import glob
import argparse
import pandas as pd
import numpy as np

from hybrid_slnet.experiments.train_backbone import train_backbone
from hybrid_slnet.experiments.train_hybrid_rl import train_hybrid_rl
from hybrid_slnet.experiments.evaluate_comparison import evaluate_comparison


def compile_summary_table(results_dir):
    """
    Scans results_dir for all comparison CSVs and compiles a master table.
    """
    csv_files = glob.glob(os.path.join(results_dir, "comparison_*.csv"))
    if not csv_files:
        print("[Summary] No individual comparison CSVs found yet.")
        return None

    dfs = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    if not dfs:
        return None

    master_df = pd.concat(dfs, ignore_index=True)
    # Deduplicate keeping latest
    master_df = master_df.drop_duplicates(subset=['Method', 'Dataset', 'Pred_Len', 'Missing_Ratio'], keep='last')
    master_df = master_df.sort_values(by=['Dataset', 'Missing_Ratio', 'Pred_Len', 'Method'])

    master_csv = os.path.join(results_dir, "master_paper_benchmark.csv")
    master_df.to_csv(master_csv, index=False)
    print(f"\n[Master Benchmark Compiled] Saved to: {master_csv}")

    # Generate Markdown Table
    md_file = os.path.join(results_dir, "MASTER_BENCHMARK_TABLE.md")
    with open(md_file, "w", encoding="utf-8") as fp:
        fp.write("# RL-SLNet Master Benchmark Results Table\n\n")
        fp.write("| Dataset | Missing Rate | Horizon | Method | MSE ↓ | MAE ↓ | SMAPE (%) ↓ | ECE ↓ | Latency (ms) |\n")
        fp.write("| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, row in master_df.iterrows():
            m_name = row['Method']
            is_ours = "RL-SLNet" in m_name
            bold = "**" if is_ours else ""
            fp.write(f"| {row['Dataset']} | {row['Missing_Ratio']:.2f} | {int(row['Pred_Len'])} | "
                     f"{bold}{m_name}{bold} | {bold}{row['MSE']:.4f}{bold} | {bold}{row['MAE']:.4f}{bold} | "
                     f"{bold}{row['SMAPE']:.2f}%{bold} | {bold}{row['ECE']:.4f}{bold} | {row['Latency_ms']:.2f} |\n")

    print(f"[Markdown Table Generated] Saved to: {md_file}")

    # Generate LaTeX Table for direct paper inclusion
    tex_file = os.path.join(results_dir, "benchmark_table.tex")
    with open(tex_file, "w", encoding="utf-8") as fp:
        fp.write("% Auto-generated LaTeX Benchmark Table for RL-SLNet Paper\n")
        fp.write("\\begin{table*}[t]\n\\centering\n\\small\n")
        fp.write("\\caption{Quantitative Comparative Evaluation of Base SLNet vs. Proposed RL-SLNet}\n")
        fp.write("\\label{tab:main_benchmark}\n")
        fp.write("\\begin{tabular}{lcccccccc}\n\\toprule\n")
        fp.write("Dataset & $\\alpha$ & Horizon $h$ & Method & MSE $\\downarrow$ & MAE $\\downarrow$ & SMAPE (\\%) $\\downarrow$ & ECE $\\downarrow$ & Latency (ms) \\\\\n\\midrule\n")
        for _, row in master_df.iterrows():
            m_name = row['Method']
            is_ours = "RL-SLNet" in m_name
            bold_start = "\\textbf{" if is_ours else ""
            bold_end = "}" if is_ours else ""
            fp.write(f"{row['Dataset']} & {row['Missing_Ratio']:.2f} & {int(row['Pred_Len'])} & "
                     f"{bold_start}{m_name}{bold_end} & {bold_start}{row['MSE']:.4f}{bold_end} & "
                     f"{bold_start}{row['MAE']:.4f}{bold_end} & {bold_start}{row['SMAPE']:.2f}\\%{bold_end} & "
                     f"{bold_start}{row['ECE']:.4f}{bold_end} & {row['Latency_ms']:.2f} \\\\\n")
        fp.write("\\bottomrule\n\\end{tabular}\n\\end{table*}\n")

    print(f"[LaTeX Table Generated] Saved to: {tex_file}")
    return master_df


def run_single_config(args, pred_len, missing_ratio):
    print("\n" + "=" * 80)
    print(f"   RUNNING BENCHMARK: Dataset={args.data_path} | Pred_Len={pred_len} | Missing_Ratio={missing_ratio}")
    print("=" * 80)

    # Set parameters for this run
    args.pred_len = pred_len
    args.missing_ratio = missing_ratio

    backbone_name = f'slnet_backbone_{args.data_path}_pl{pred_len}_ms{missing_ratio}.pth'
    hybrid_name = f'hybrid_rl_slnet_{args.data_path}_pl{pred_len}_ms{missing_ratio}.pth'

    backbone_path = os.path.join(args.save_dir, backbone_name)
    hybrid_path = os.path.join(args.save_dir, hybrid_name)

    # 1. Backbone Phase
    if os.path.exists(backbone_path) and not args.force_retrain:
        print(f"[Phase 1] Checkpoint exists: {backbone_path} (skipping backbone training)")
        backbone_ckpt = backbone_path
    else:
        print(f"\n[Phase 1] Pretraining SLNet Backbone for h={pred_len}, alpha={missing_ratio}...")
        backbone_ckpt = train_backbone(args)

    # 2. RL Policy Phase
    args.backbone_ckpt = backbone_ckpt
    if os.path.exists(hybrid_path) and not args.force_retrain:
        print(f"[Phase 2] Checkpoint exists: {hybrid_path} (skipping RL training)")
        hybrid_ckpt = hybrid_path
    else:
        print(f"\n[Phase 2] Training Actor-Critic PPO Policy for h={pred_len}, alpha={missing_ratio}...")
        hybrid_ckpt = train_hybrid_rl(args)

    # 3. Evaluation Phase
    args.checkpoint = hybrid_ckpt
    print(f"\n[Phase 3] Evaluating side-by-side comparison for h={pred_len}, alpha={missing_ratio}...")
    df = evaluate_comparison(args)
    return df


def main():
    parser = argparse.ArgumentParser(description="RL-SLNet Master Benchmark Suite")
    parser.add_argument('--root_path', type=str, default='./SLNet/data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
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
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./checkpoints_hybrid')
    parser.add_argument('--results_dir', type=str, default='./results_hybrid')

    # Sweep dimensions
    parser.add_argument('--horizons', type=int, nargs='+', default=[96])
    parser.add_argument('--missing_ratios', type=float, nargs='+', default=[0.30])
    parser.add_argument('--max_test_samples', type=int, default=500)
    parser.add_argument('--force_retrain', action='store_true', default=False)
    parser.add_argument('--eval_only', action='store_true', default=False)

    # RL params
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

    args = parser.parse_args()
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)

    if args.eval_only:
        print("[Mode] Running summary compilation over existing results...")
        compile_summary_table(args.results_dir)
        return

    for h in args.horizons:
        for mr in args.missing_ratios:
            run_single_config(args, pred_len=h, missing_ratio=mr)

    # Compile all runs into unified master table
    compile_summary_table(args.results_dir)


if __name__ == '__main__':
    main()
