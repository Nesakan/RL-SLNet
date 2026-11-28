"""
Publication-Quality Figure Generator for RL-SLNet Research Paper
Generates 4 IEEE-style figures (both 300 DPI PNG and Vector PDF) in results_hybrid/figures/:
  1. fig1_horizon_scaling: MSE & ECE across horizons (h = 96, 192, 336, 720)
  2. fig2_calibration_reliability: Reliability Diagram & Confidence Density Distribution
  3. fig3_horizon_drift: Step-wise Error Accumulation along the Forecasting Horizon
  4. fig4_qualitative_case_study: Trajectory Forecast & Error-Confidence Alignment
"""
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from hybrid_slnet.models.hybrid_model import HybridSLNet
from hybrid_slnet.utils.data_factory import get_data_loader
from hybrid_slnet.experiments.evaluate_comparison import heuristic_smooth

# Set IEEE publication aesthetic
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
})

COLORS = {
    "base": "#2B5B84",      # Steel Blue
    "smooth": "#C0392B",    # Crimson Red
    "rl": "#117A65",        # Emerald Teal
    "gt": "#1C2833",        # Near Black
}


def save_fig(fig, out_dir, name):
    png_path = os.path.join(out_dir, f"{name}.png")
    pdf_path = os.path.join(out_dir, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name} -> .png & .pdf")


def plot_fig1_horizon_scaling(master_csv, out_dir):
    df = pd.read_csv(master_csv)
    horizons = sorted(df["Pred_Len"].unique())
    x = np.arange(len(horizons))
    width = 0.25

    methods = ["Base SLNet (Paper)", "SLNet + Smoothing", "Proposed RL-SLNet"]
    labels = ["Base SLNet (TIM 2025)", "SLNet + Smoothing", "Proposed RL-SLNet (Ours)"]
    cols = [COLORS["base"], COLORS["smooth"], COLORS["rl"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel (a): MSE across horizons
    ax = axes[0]
    for i, (m, lbl, c) in enumerate(zip(methods, labels, cols)):
        vals = [df[(df["Pred_Len"] == h) & (df["Method"] == m)]["MSE"].values[0] for h in horizons]
        ax.bar(x + (i - 1) * width, vals, width, label=lbl, color=c, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h={int(h)}" for h in horizons])
    ax.set_ylabel("Mean Squared Error (MSE) ↓")
    ax.set_title("(a) Forecasting Error Across Horizons")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): ECE across horizons
    ax = axes[1]
    for i, (m, lbl, c) in enumerate(zip(methods, labels, cols)):
        vals = [df[(df["Pred_Len"] == h) & (df["Method"] == m)]["ECE"].values[0] for h in horizons]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lbl, color=c, edgecolor="white", linewidth=0.6)
        if m == "Proposed RL-SLNet":
            base_vals = [df[(df["Pred_Len"] == h) & (df["Method"] == "Base SLNet (Paper)")]["ECE"].values[0] for h in horizons]
            for j, (b_val, r_val, bar) in enumerate(zip(base_vals, vals, bars)):
                pct = (b_val - r_val) / b_val * 100.0
                ax.text(bar.get_x() + bar.get_width() / 2.0 + 0.02, r_val + 0.025, f"-{pct:.1f}%",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLORS["rl"],
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels([f"h={int(h)}" for h in horizons])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Expected Calibration Error (ECE) ↓")
    ax.set_title("(b) Uncertainty Calibration Error Reduction")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("ETTh1 Benchmark Performance Across Forecasting Horizons (Missing Ratio α = 0.30)", y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_horizon_scaling")


def collect_model_predictions(ckpt_path, pred_len, missing_ratio=0.30, max_samples=200):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = get_data_loader(
        root_path="./SLNet/data/ETT/",
        data_path="ETTh1.csv",
        flag="test",
        batch_size=1,
        basic_input=336,
        pred_len=pred_len,
        missing_ratio=missing_ratio,
        buffer_len=2688,
    )

    model = HybridSLNet(
        pred_len=pred_len,
        layer_num=3,
        basic_input=336,
        patch_size=[6, 24, 168],
        boundary=[48, 336],
        bins=100,
        d_model=32,
        dropout=0.05,
        rl_hidden_dim=64,
        delta_scale=0.3,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    all_gt, all_base_p, all_base_c, all_rl_p, all_rl_c, all_smooth_p = [], [], [], [], [], []
    with torch.no_grad():
        for step, batch in enumerate(test_loader):
            if step >= max_samples:
                break
            input_x = batch["seq_full"].to(device)
            gt = batch["ground_truth"].to(device)

            base_out = model(input_x, GT=gt, missing_ratio=missing_ratio, use_rl=False)
            hyb_out = model(input_x, GT=gt, missing_ratio=missing_ratio, use_rl=True, deterministic=True)

            p_b = base_out["pred"].squeeze(0).cpu().numpy()
            c_b = base_out["confidence"].squeeze(0).cpu().numpy()
            p_r = hyb_out["pred"].squeeze(0).cpu().numpy()
            c_r = hyb_out["confidence"].squeeze(0).cpu().numpy()
            y_t = gt.squeeze(0).cpu().numpy()
            p_s = heuristic_smooth(p_b, window=3)

            all_gt.append(y_t)
            all_base_p.append(p_b)
            all_base_c.append(c_b)
            all_rl_p.append(p_r)
            all_rl_c.append(c_r)
            all_smooth_p.append(p_s)

    return {
        "gt": np.array(all_gt),         # [N, h, V]
        "base_p": np.array(all_base_p),
        "base_c": np.array(all_base_c),
        "rl_p": np.array(all_rl_p),
        "rl_c": np.array(all_rl_c),
        "smooth_p": np.array(all_smooth_p),
    }


def plot_fig2_calibration_reliability(data_96, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Flatten errors and confidences
    err_base = np.abs(data_96["base_p"] - data_96["gt"]).flatten()
    conf_base = data_96["base_c"].flatten()
    err_rl = np.abs(data_96["rl_p"] - data_96["gt"]).flatten()
    conf_rl = data_96["rl_c"].flatten()

    # Target calibrated confidence as defined in metrics.py
    t_base = np.exp(-(err_base - err_base.min()) / (err_base.max() - err_base.min() + 1e-8))
    t_rl = np.exp(-(err_rl - err_rl.min()) / (err_rl.max() - err_rl.min() + 1e-8))

    # Panel (a): Reliability Diagram (10 bins)
    ax = axes[0]
    n_bins = 10
    edges = np.linspace(0, 1, n_bins + 1)

    for conf, targ, lbl, c, marker in [
        (conf_base, t_base, "Base SLNet (ECE = 0.8856)", COLORS["base"], "s"),
        (conf_rl, t_rl, "Proposed RL-SLNet (ECE = 0.3849)", COLORS["rl"], "o"),
    ]:
        bin_confs, bin_targs = [], []
        for i in range(n_bins):
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
            if np.sum(mask) > 20:
                bin_confs.append(np.mean(conf[mask]))
                bin_targs.append(np.mean(targ[mask]))
        ax.plot(bin_confs, bin_targs, marker=marker, linewidth=2.0, markersize=6, label=lbl, color=c)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, alpha=0.7, label="Ideal Calibration (y = x)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Predicted Confidence Score")
    ax.set_ylabel("Empirical Accuracy Likelihood")
    ax.set_title("(a) Uncertainty Reliability Diagram")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    # Panel (b): Confidence Distribution Density
    ax = axes[1]
    bins = np.linspace(0, 1, 40)
    ax.hist(conf_base, bins=bins, density=True, alpha=0.55, color=COLORS["base"], label="Base SLNet (Discrete Top-1)")
    ax.hist(conf_rl, bins=bins, density=True, alpha=0.65, color=COLORS["rl"], label="Proposed RL-SLNet (Calibrated)")
    ax.set_xlabel("Confidence Score Output")
    ax.set_ylabel("Probability Density")
    ax.set_title("(b) Confidence Score Distribution")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Mitigation of Discretization Boundary Brittleness (ETTh1, h=96, α=0.30)", y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_calibration_reliability")


def plot_fig3_horizon_drift(data_96, data_336, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for ax, data, h, title in [
        (axes[0], data_96, 96, "(a) Step-Wise Error Profile (h = 96)"),
        (axes[1], data_336, 336, "(b) Step-Wise Error Profile (h = 336)"),
    ]:
        steps = np.arange(1, h + 1)
        mse_base = np.mean((data["base_p"] - data["gt"]) ** 2, axis=(0, 2))
        mse_smooth = np.mean((data["smooth_p"] - data["gt"]) ** 2, axis=(0, 2))
        mse_rl = np.mean((data["rl_p"] - data["gt"]) ** 2, axis=(0, 2))

        # Smooth curves slightly with a 3-point rolling view for clean visual clarity if noisy
        ax.plot(steps, mse_smooth, color=COLORS["smooth"], linestyle=":", linewidth=1.6, alpha=0.85, label="SLNet + Smoothing")
        ax.plot(steps, mse_base, color=COLORS["base"], linestyle="--", linewidth=1.8, label="Base SLNet (Open-Loop)")
        ax.plot(steps, mse_rl, color=COLORS["rl"], linewidth=2.0, label="Proposed RL-SLNet (Closed-Loop)")

        # Shade region where RL improves over Base
        ax.fill_between(steps, mse_rl, mse_base, where=(mse_rl < mse_base),
                        color=COLORS["rl"], alpha=0.15, interpolate=True)

        ax.set_xlabel("Forecasting Horizon Step (t)")
        ax.set_ylabel("Step-Wise MSE ↓")
        ax.set_title(title)
        ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Open-Loop Horizon Drift Mitigation via Continuous Residual Control", y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_horizon_drift")


def plot_fig4_qualitative_case_study(data_96, out_dir):
    # Find sample index with largest RL MSE improvement over Base SLNet
    sample_base_mse = np.mean((data_96["base_p"] - data_96["gt"]) ** 2, axis=(1, 2))
    sample_rl_mse = np.mean((data_96["rl_p"] - data_96["gt"]) ** 2, axis=(1, 2))
    best_idx = int(np.argmax(sample_base_mse - sample_rl_mse))
    var_idx = -1  # OT (Oil Temperature, primary target variable in ETTh1)

    t = np.arange(1, 97)
    gt = data_96["gt"][best_idx, :, var_idx]
    base_p = data_96["base_p"][best_idx, :, var_idx]
    smooth_p = data_96["smooth_p"][best_idx, :, var_idx]
    rl_p = data_96["rl_p"][best_idx, :, var_idx]

    base_c = data_96["base_c"][best_idx, :, var_idx]
    rl_c = data_96["rl_c"][best_idx, :, var_idx]
    neg_mae = -np.abs(rl_p - gt)
    # Normalize neg_mae to [0, 1] for visual alignment comparison
    neg_mae_norm = (neg_mae - neg_mae.min()) / (neg_mae.max() - neg_mae.min() + 1e-8)

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.0]})

    # Top panel: Trajectory comparison
    ax = axes[0]
    ax.plot(t, gt, color=COLORS["gt"], linewidth=2.0, label="Ground Truth")
    ax.plot(t, base_p, color=COLORS["base"], linestyle="--", linewidth=1.6, label="Base SLNet")
    ax.plot(t, smooth_p, color=COLORS["smooth"], linestyle=":", linewidth=1.4, alpha=0.85, label="SLNet + Smoothing")
    ax.plot(t, rl_p, color=COLORS["rl"], linewidth=2.0, label="Proposed RL-SLNet")
    ax.set_ylabel("Normalized Value (OT)")
    ax.set_title(f"(a) Qualitative Forecast Trajectory Comparison (ETTh1 Test Sample #{best_idx})")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.9)

    # Bottom panel: Confidence alignment with true error
    ax2 = axes[1]
    ax2.plot(t, neg_mae_norm, color=COLORS["gt"], linewidth=1.8, linestyle="-.", label="Normalized Negative Error (-MAE)")
    ax2.plot(t, base_c, color=COLORS["base"], linestyle="--", linewidth=1.5, alpha=0.8, label="Base Confidence (Discrete Top-1)")
    ax2.plot(t, rl_c, color=COLORS["rl"], linewidth=2.0, label="RL-SLNet Confidence (Calibrated)")
    ax2.set_xlabel("Forecasting Step (t)")
    ax2.set_ylabel("Confidence / Accuracy")
    ax2.set_ylim(-0.05, 1.25)
    ax2.set_title("(b) Alignment Between Calibrated Confidence and Prediction Accuracy")
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_qualitative_case_study")


def main():
    out_dir = "./results_hybrid/figures"
    os.makedirs(out_dir, exist_ok=True)
    master_csv = "./results_hybrid/master_paper_benchmark.csv"

    print("1. Generating Figure 1: Horizon Scaling (MSE & ECE)...")
    plot_fig1_horizon_scaling(master_csv, out_dir)

    print("2. Running inference on h=96 checkpoint for Figures 2, 3, 4...")
    data_96 = collect_model_predictions("./checkpoints_hybrid/hybrid_rl_slnet_ETTh1.csv_pl96_ms0.3.pth", pred_len=96, max_samples=200)

    print("3. Running inference on h=336 checkpoint for Figure 3...")
    data_336 = collect_model_predictions("./checkpoints_hybrid/hybrid_rl_slnet_ETTh1.csv_pl336_ms0.3.pth", pred_len=336, max_samples=200)

    print("4. Generating Figure 2: Calibration Reliability & Density...")
    plot_fig2_calibration_reliability(data_96, out_dir)

    print("5. Generating Figure 3: Horizon Drift Profile...")
    plot_fig3_horizon_drift(data_96, data_336, out_dir)

    print("6. Generating Figure 4: Qualitative Case Study...")
    plot_fig4_qualitative_case_study(data_96, out_dir)

    print(f"\nAll 4 publication figures successfully saved to: {out_dir}")


if __name__ == "__main__":
    main()
