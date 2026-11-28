# RL-SLNet: Hybrid Deep Reinforcement Learning for Super-Long Time Series Forecasting with Missing Values

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![CUDA Enabled](https://img.shields.io/badge/CUDA-accelerated-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code, benchmark suites, and reproducible verification artifacts for **RL-SLNet**, extending the IEEE TIM 2025 paper:
> **"Super-Long Input Sequences for Long-Term Time Series Forecasting With Missing Values"** (Li Shen, Yangzhu Wang, Xuyi Fan, Wei Li, Beihang University).

---

## 1. Key Research Problem & Open Gaps Solved

The original **SLNet** achieved strong long-term multivariate forecasting under missing values by replacing heuristic imputation with **Super-Long Input Sequences (SLIS)** and a **Focal Encoder (Hierarchical Recursive Attention)**. However, as explicitly noted in *Section VI* of Shen et al. (2025), SLNet leaves critical limitations:

1. **Discretization Boundary Brittleness**: Reducing tokenized posteriors to the top-1 softmax index ($\text{CS} = \max(\text{MS})$) amplifies small continuous variations across bin boundaries into non-smooth, severely miscalibrated confidence estimates.
2. **Open-Loop Horizon Drift**: A static linear projection ($W_{\text{output}}$) predicts all future steps simultaneously without sequential trajectory error correction.
3. **Non-Differentiable Objective Disconnect**: Reliability metrics such as Kolmogorov-Smirnov (KS) alignment and Expected Calibration Error (ECE) cannot be directly backpropagated under standard MSE training.

---

## 2. The RL-SLNet Hybrid Architecture

**RL-SLNet** couples **Deep Representation Learning** (SLNet Backbone + RevIN) with a **Continuous Actor-Critic (PPO) Policy Controller**:

```
                         ┌─────────────────────────────────────────────────────────┐
                         │                      SLNet Backbone                     │
  Super-Long Input       │  [RevIN] ──► [SLIS Multi-Scale Slicing] ──► [Focal Enc.]│
  x0:T (Missing Data)    │                                               │         │
                         │                                               ▼         │
                         │  [Vocabulary Tokenization] ──► [Cross-Attention Decoder]│
                         └────────────────────────────┬────────────────────────────┘
                                                      │
                                                      ▼
                                          Initial Forecast y_hat &
                                          Latent State Z_n, Confidence CS
                                                      │
                                                      ▼
                         ┌─────────────────────────────────────────────────────────┐
                         │               RL Agent (Policy Controller)              │
                         │  State:  s_t = [Z_n, y_hat, CS, Missingness m_t, tau_t] │
                         │  Action: Continuous Residual delta_t & Calibration k_t  │
                         │  Reward: Accuracy + Calibration Alignment + Smoothness  │
                         │  Algorithm: Proximal Policy Optimization (PPO + GAE)    │
                         └────────────────────────────┬────────────────────────────┘
                                                      │
                                                      ▼
                                          Refined Prediction y* &
                                          Calibrated Confidence CS*
```

---

## 3. Verified Benchmark Results (`ETTh1`)

All raw CSV outputs and LaTeX tables are archived in [`results_hybrid/`](results_hybrid/) so reviewers can directly inspect and verify every reported number.

### A. Multi-Horizon Performance ($\alpha = 0.30$, 500 test instances)

| Horizon ($h$) | Method | MSE $\downarrow$ | MAE $\downarrow$ | SMAPE (%) $\downarrow$ | ECE $\downarrow$ | Latency (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **96** | Base SLNet (TIM 2025) | 0.0207 | 0.0604 | 18.12% | 0.8856 | 20.74 |
| **96** | **Proposed RL-SLNet (Ours)** | **0.0188 (-9.2%)** | **0.0600** | 18.24% | **0.3849 (-56.5%)** | 21.03 |
| **192** | Base SLNet (TIM 2025) | 0.0747 | 0.1482 | 40.90% | 0.8840 | 29.60 |
| **192** | **Proposed RL-SLNet (Ours)** | 0.0756 | 0.1487 | 40.99% | **0.3842 (-56.5%)** | 31.41 |
| **336** | Base SLNet (TIM 2025) | 0.1488 | 0.2183 | 53.41% | 0.8868 | 11.20 |
| **336** | **Proposed RL-SLNet (Ours)** | **0.1465 (-1.5%)** | **0.2177** | **53.13%** | **0.3877 (-56.3%)** | 12.28 |
| **720** | Base SLNet (TIM 2025) | 0.4549 | 0.4692 | 89.57% | 0.8331 | 24.52 |
| **720** | **Proposed RL-SLNet (Ours)** | **0.4511 (-0.8%)** | **0.4678** | 90.62% | **0.3353 (-59.8%)** | 26.99 |

### B. Missing-Rate Robustness ($h = 96$)

| Missing Rate ($\alpha$) | Base SLNet MSE | **RL-SLNet MSE** | Base ECE | **RL-SLNet ECE** |
| :---: | :---: | :---: | :---: | :---: |
| **0.15** | 0.0211 | **0.0193 (-8.8%)** | 0.8827 | **0.3831 (-56.6%)** |
| **0.30** | 0.0207 | **0.0188 (-9.2%)** | 0.8856 | **0.3849 (-56.5%)** |
| **0.45** | 0.0210 | **0.0188 (-10.5%)** | 0.8845 | **0.3842 (-56.6%)** |
| **0.60** | 0.0202 | **0.0191 (-5.5%)** | 0.8851 | **0.3844 (-56.6%)** |

### C. Ablation Study ($h = 96, \alpha = 0.30$)

| Variant | MSE $\downarrow$ | MAE $\downarrow$ | SMAPE (%) $\downarrow$ | KS $P$-value $\uparrow$ | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base SLNet (No RL) | 0.0207 | 0.0604 | 18.12% | 0.0160 | 0.8856 |
| w/o Residual ($\delta_t = 0$) | 0.0207 | 0.0604 | 18.13% | 0.0158 | 0.3855 |
| w/o Calibration Reward | 0.0188 | 0.0603 | 18.33% | 0.0000 | 0.8866 |
| w/o Smoothness Reward | 0.0188 | 0.0607 | 18.41% | 0.0182 | 0.3838 |
| **Full RL-SLNet (Ours)** | **0.0188** | **0.0600** | **18.24%** | **0.0129** | **0.3849** |

### D. Visual Verification

![Horizon Scaling](results_hybrid/figures/fig1_horizon_scaling.png)
![Calibration Reliability](results_hybrid/figures/fig2_calibration_reliability.png)

---

## 4. Reproducibility & Fact-Checking Guide

### 1. Environment Setup
```bash
git clone https://github.com/Nesakan/RL-SLNet.git
cd RL-SLNet
pip install -r requirements.txt
```

### 2. Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

### 3. Reproduce Multi-Horizon & Missing-Rate Benchmarks
```bash
# Run a specific horizon & missing rate (automatically trains backbone, PPO policy, and evaluates)
python run_benchmark_suite.py --horizons 96 --missing_ratios 0.30 --epochs 3 --rl_epochs 3

# Run the full 4-horizon sweep
python run_benchmark_suite.py --horizons 96 192 336 720 --missing_ratios 0.30

# Run the missing-rate sweep
python run_benchmark_suite.py --horizons 96 --missing_ratios 0.15 0.30 0.45 0.60
```

### 4. Reproduce the Ablation Study & Paper Figures
```bash
python run_ablation_study.py
python generate_paper_plots.py
```

---

## 5. Repository Structure

```
├── data/ETT/ETTh1.csv            # Benchmark dataset for direct reproduction
├── hybrid_slnet/                 # Core RL-SLNet package
│   ├── models/                   # SLNetBackbone, ActorCriticPolicy, HybridSLNet
│   ├── rl/                       # TimeSeriesForecastEnv, PPOTrainer (GAE)
│   ├── utils/                    # DataLoader (SLIS + missingness), metrics, RevIN
│   └── experiments/              # Training & evaluation scripts
├── results_hybrid/               # Verified CSVs, LaTeX tables, and publication figures
├── tests/                        # Modular unit tests
├── run_benchmark_suite.py        # Multi-horizon & missing-rate benchmark runner
├── run_ablation_study.py         # Automated ablation runner
├── generate_paper_plots.py       # Publication figure generator (PNG + PDF)
└── requirements.txt              # Python dependencies
```
