import numpy as np
from scipy.stats import ks_2samp


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def SMAPE(pred, true):
    denom = np.abs(true) + np.abs(pred)
    # prevent division by zero
    nonzero_mask = denom > 1e-8
    diff = np.abs(pred - true)
    res = np.zeros_like(diff)
    res[nonzero_mask] = 200.0 * (diff[nonzero_mask] / denom[nonzero_mask])
    return np.mean(res)


def KStest(mae, score):
    """
    Computes average Kolmogorov-Smirnov p-value across multivariate dimensions.
    Higher p-value (> 0.01) indicates the confidence score reliably tracks negative MAE.
    """
    pvalues = 0.0
    V = mae.shape[1] if mae.ndim > 1 else 1
    if mae.ndim == 1:
        mae = mae[:, None]
        score = score[:, None]

    std_mae = np.std(mae, axis=0, keepdims=True)
    std_score = np.std(score, axis=0, keepdims=True)

    norm_mae = (mae - np.mean(mae, axis=0, keepdims=True)) / np.where(std_mae == 0, 1e-6, std_mae)
    norm_score = (score - np.mean(score, axis=0, keepdims=True)) / np.where(std_score == 0, 1e-6, std_score)

    valid_channels = 0
    for i in range(V):
        try:
            _, pval = ks_2samp(norm_mae[:, i], norm_score[:, i])
            if not np.isnan(pval):
                pvalues += pval
                valid_channels += 1
        except Exception:
            continue

    return pvalues / max(valid_channels, 1)


def ExpectedCalibrationError(abs_errors, conf_scores, n_bins=10):
    """
    Expected Calibration Error for regression / continuous forecasts.
    Groups predictions by confidence quantile and measures alignment with observed normalized error.
    """
    if conf_scores.ndim > 1:
        conf_scores = conf_scores.flatten()
        abs_errors = abs_errors.flatten()

    # Map normalized errors to expected confidence target [0, 1] using exp(-gamma * error)
    err_norm = (abs_errors - abs_errors.min()) / (abs_errors.max() - abs_errors.min() + 1e-8)
    target_conf = np.exp(-err_norm)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total_samples = len(conf_scores)

    for i in range(n_bins):
        mask = (conf_scores >= bin_edges[i]) & (conf_scores <= bin_edges[i + 1])
        if np.sum(mask) > 0:
            bin_conf = np.mean(conf_scores[mask])
            bin_target = np.mean(target_conf[mask])
            ece += (np.sum(mask) / total_samples) * np.abs(bin_conf - bin_target)

    return float(ece)


def all_metrics(pred, true, confidence=None):
    smape_val = SMAPE(pred, true)
    mse_val = MSE(pred, true)
    mae_val = MAE(pred, true)
    rmse_val = RMSE(pred, true)

    res = {
        'mse': float(mse_val),
        'mae': float(mae_val),
        'rmse': float(rmse_val),
        'smape': float(smape_val)
    }

    if confidence is not None:
        mae_matrix = np.abs(pred - true)
        res['ks_pvalue'] = float(KStest(mae_matrix, confidence))
        res['ece'] = float(ExpectedCalibrationError(mae_matrix, confidence))

    return res
