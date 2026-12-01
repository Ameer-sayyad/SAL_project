"""
Conformal Risk Control (CRC) for adaptive set size selection.

Finds lambda_hat = inf{ lambda : m/(m+1) * R_hat(lambda) + B/m <= alpha }.
Matches main.py: left_hand_value = n_calib/(n_calib+1)*risk + B/n_calib.
Same score normalization and set selection as LTT.

Note: ~20% monotonicity violations (Appendix E / Section 5.2); CRC does not
provide formal guarantees in those cases.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from tqdm import tqdm

from .scores import AdaptiveScoreNormalizer, select_set_size
from .ltt import prepare_data, calc_risk_mean_gap


def find_lambda_crc(
    calibration_set: pd.DataFrame,
    lambda_vec: np.ndarray,
    config: Dict,
) -> Optional[float]:
    """
    Find smallest lambda such that m/(m+1)*R_hat(lambda) + B/m <= alpha.
    Matches main.py: n_calib/(n_calib+1)*risk + B/n_calib.
    """
    m = len(calibration_set)
    alpha = config["alpha"]
    B = config.get("B", 1.25)
    for lambda_val in lambda_vec:
        risk, _ = calc_risk_mean_gap(calibration_set, float(lambda_val), config)
        lhs = (m / (m + 1)) * risk + (B / m)
        if lhs <= alpha:
            return float(lambda_val)
    return None


def run_crc(
    df: pd.DataFrame,
    config: Dict,
) -> Dict[str, Any]:
    """
    Run CRC with T trials (resampled calib/test). Same structure as run_ltt
    for comparison.
    """
    seed = config.get("seed", 42)
    n_trials = config.get("n_trials", 50)
    calib_fraction = config.get("calib_fraction", 0.4)
    max_set_size = config.get("max_set_size", 5)
    lambda_grid = np.arange(0.01, 1.0, 0.01)

    df = prepare_data(df, config)
    results_list: List[Optional[Dict]] = []

    for trial in tqdm(range(n_trials), desc="CRC trials"):
        rng = np.random.default_rng(seed + trial * 4)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_calib = int(len(df) * calib_fraction)
        calib_idx, test_idx = idx[:n_calib], idx[n_calib:]
        calibration_set = df.iloc[calib_idx].copy()
        test_set = df.iloc[test_idx].copy()

        lambda_hat = find_lambda_crc(calibration_set, lambda_grid, config)
        if lambda_hat is None:
            results_list.append(None)
            continue

        test_risk, test_set = calc_risk_mean_gap(test_set, lambda_hat, config)
        results_list.append({
            "trial": trial,
            "min_lambda": lambda_hat,
            "test_risk": test_risk,
            "avg_set_size": test_set["set_sizes"].mean(),
            "median_set_size": test_set["set_sizes"].median(),
            "coverage": 1 - test_risk,
            "size_distribution": test_set["set_sizes"].value_counts().to_dict(),
            "selected_wer": test_set["selected_wer"].mean(),
            "best_wer": test_set["best_wer"].mean(),
            **{f"{i}_hyp_wer": test_set[f"wer_pred_{i}"].mean() for i in range(1, max_set_size + 1)},
        })
    return {
        "trials": results_list,
        "config": config,
        "prepared_data": df,
    }
