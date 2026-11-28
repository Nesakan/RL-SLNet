"""
Ablation Study Runner for RL-SLNet (ETTh1, h=96, missing_ratio=0.30)
Reuses the pretrained SLNet backbone (slnet_backbone_ETTh1.csv_pl96_ms0.3.pth) and trains/evaluates:
  1. Base SLNet (No RL)
  2. RL-SLNet (w/o Residual Delta, delta_scale=0.0)
  3. RL-SLNet (w/o Calibration Reward, lambda_cal=0.0)
  4. RL-SLNet (w/o Smoothness Reward, lambda_smooth=0.0)
  5. Full RL-SLNet (All components enabled)
Compiles results into CSV, Markdown, and LaTeX tables in results_hybrid/.
"""
import os
import argparse
from types import SimpleNamespace
import pandas as pd

from hybrid_slnet.experiments.train_hybrid_rl import train_hybrid_rl
from hybrid_slnet.experiments.evaluate_comparison import evaluate_comparison


def make_args(save_dir, results_dir, lambda_acc=1.0, lambda_cal=0.5, lambda_smooth=0.1, delta_scale=0.3, rl_epochs=3):
    return SimpleNamespace(
        root_path="./SLNet/data/ETT/",
        data_path="ETTh1.csv",
        pred_len=96,
        basic_input=336,
        buffer_len=2688,
        layer_num=3,
        patch_size=[6, 24, 168],
        boundary=[48, 336],
        bins=100,
        d_model=32,
        dropout=0.05,
        missing_ratio=0.30,
        use_gpu=True,
        batch_size=16,
        backbone_ckpt="./checkpoints_hybrid/slnet_backbone_ETTh1.csv_pl96_ms0.3.pth",
        save_dir=save_dir,
        results_dir=results_dir,
        rl_hidden_dim=64,
        delta_scale=delta_scale,
        lambda_acc=lambda_acc,
        lambda_cal=lambda_cal,
        lambda_smooth=lambda_smooth,
        gamma_err=2.0,
        rl_lr=0.0003,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        vf_coef=0.5,
        ent_coef=0.01,
        ppo_epochs=3,
        mini_batch_size=64,
        rl_epochs=rl_epochs,
        max_steps_per_epoch=100,
        max_test_samples=500,
        checkpoint=None,
    )


def main():
    results_dir = "./results_hybrid"
    os.makedirs(results_dir, exist_ok=True)

    ablation_configs = [
        {
            "name": "w/o Residual (Calib. Only)",
            "tag": "no_delta",
            "lambda_cal": 0.5,
            "lambda_smooth": 0.1,
            "delta_scale": 0.0,
        },
        {
            "name": "w/o Calibration Reward",
            "tag": "no_cal",
            "lambda_cal": 0.0,
            "lambda_smooth": 0.1,
            "delta_scale": 0.3,
        },
        {
            "name": "w/o Smoothness Reward",
            "tag": "no_smooth",
            "lambda_cal": 0.5,
            "lambda_smooth": 0.0,
            "delta_scale": 0.3,
        },
    ]

    rows = []

    # Load existing Base SLNet and Full RL-SLNet results from pl96_ms0.3
    full_csv = os.path.join(results_dir, "comparison_ETTh1.csv_pl96_ms0.3.csv")
    if os.path.exists(full_csv):
        base_df = pd.read_csv(full_csv)
        for _, r in base_df.iterrows():
            if r["Method"] == "Base SLNet (Paper)":
                rows.append({
                    "Variant": "Base SLNet (No RL)",
                    "MSE": r["MSE"],
                    "MAE": r["MAE"],
                    "SMAPE": r["SMAPE"],
                    "KS_Pvalue": r["KS_Pvalue"],
                    "ECE": r["ECE"],
                    "Latency_ms": r["Latency_ms"],
                })
            elif r["Method"] == "Proposed RL-SLNet":
                full_row = {
                    "Variant": "Full RL-SLNet (Ours)",
                    "MSE": r["MSE"],
                    "MAE": r["MAE"],
                    "SMAPE": r["SMAPE"],
                    "KS_Pvalue": r["KS_Pvalue"],
                    "ECE": r["ECE"],
                    "Latency_ms": r["Latency_ms"],
                }
    else:
        full_row = None

    for cfg in ablation_configs:
        print("\n" + "=" * 80)
        print(f"   ABLATION VARIANT: {cfg['name']}")
        print("=" * 80)
        save_dir = os.path.join("./checkpoints_hybrid/ablations", cfg["tag"])
        eval_dir = os.path.join("./results_hybrid/ablations", cfg["tag"])
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(eval_dir, exist_ok=True)

        args = make_args(
            save_dir=save_dir,
            results_dir=eval_dir,
            lambda_cal=cfg["lambda_cal"],
            lambda_smooth=cfg["lambda_smooth"],
            delta_scale=cfg["delta_scale"],
        )

        ckpt_path = os.path.join(save_dir, "hybrid_rl_slnet_ETTh1.csv_pl96_ms0.3.pth")
        if os.path.exists(ckpt_path):
            print(f"Using existing ablation checkpoint: {ckpt_path}")
        else:
            ckpt_path = train_hybrid_rl(args)

        args.checkpoint = ckpt_path
        df = evaluate_comparison(args)
        rl_row = df[df["Method"] == "Proposed RL-SLNet"].iloc[0]
        rows.append({
            "Variant": cfg["name"],
            "MSE": rl_row["MSE"],
            "MAE": rl_row["MAE"],
            "SMAPE": rl_row["SMAPE"],
            "KS_Pvalue": rl_row["KS_Pvalue"],
            "ECE": rl_row["ECE"],
            "Latency_ms": rl_row["Latency_ms"],
        })

    if full_row is not None:
        rows.append(full_row)

    ablation_df = pd.DataFrame(rows)
    ablation_csv = os.path.join(results_dir, "ablation_study.csv")
    ablation_df.to_csv(ablation_csv, index=False)
    print(f"\n[Ablation CSV Saved] {ablation_csv}")

    # Write Markdown table
    md_path = os.path.join(results_dir, "ABLATION_TABLE.md")
    with open(md_path, "w", encoding="utf-8") as fp:
        fp.write("# RL-SLNet Ablation Study (ETTh1, h=96, alpha=0.30)\n\n")
        fp.write("| Variant | MSE ↓ | MAE ↓ | SMAPE (%) ↓ | KS P-value ↑ | ECE ↓ |\n")
        fp.write("| :--- | :---: | :---: | :---: | :---: | :---: |\n")
        for _, r in ablation_df.iterrows():
            is_full = "Full" in r["Variant"]
            b = "**" if is_full else ""
            fp.write(
                f"| {b}{r['Variant']}{b} | {b}{r['MSE']:.4f}{b} | {b}{r['MAE']:.4f}{b} | "
                f"{b}{r['SMAPE']:.2f}%{b} | {b}{r['KS_Pvalue']:.4f}{b} | {b}{r['ECE']:.4f}{b} |\n"
            )
    print(f"[Ablation Markdown Saved] {md_path}")

    # Write LaTeX table
    tex_path = os.path.join(results_dir, "ablation_table.tex")
    with open(tex_path, "w", encoding="utf-8") as fp:
        fp.write("% Auto-generated LaTeX Ablation Study Table\n")
        fp.write("\\begin{table}[t]\n\\centering\n\\small\n")
        fp.write("\\caption{Ablation Study of RL-SLNet Components on ETTh1 ($h=96, \\alpha=0.30$)}\n")
        fp.write("\\label{tab:ablation}\n")
        fp.write("\\begin{tabular}{lccccc}\n\\toprule\n")
        fp.write("Variant & MSE $\\downarrow$ & MAE $\\downarrow$ & SMAPE (\\%) $\\downarrow$ & KS $P$-val $\\uparrow$ & ECE $\\downarrow$ \\\\\n\\midrule\n")
        for _, r in ablation_df.iterrows():
            is_full = "Full" in r["Variant"]
            bs = "\\textbf{" if is_full else ""
            be = "}" if is_full else ""
            fp.write(
                f"{bs}{r['Variant']}{be} & {bs}{r['MSE']:.4f}{be} & {bs}{r['MAE']:.4f}{be} & "
                f"{bs}{r['SMAPE']:.2f}\\%{be} & {bs}{r['KS_Pvalue']:.4f}{be} & {bs}{r['ECE']:.4f}{be} \\\\\n"
            )
        fp.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    print(f"[Ablation LaTeX Saved] {tex_path}")


if __name__ == "__main__":
    main()
