"""
Learn Then Test (LTT) fixed-sequence testing for adaptive set size selection.

Iterates lambda from largest to smallest; stops at first lambda that fails to reject
(p_value > delta); returns last lambda that still had p_value <= delta.
Uses Hoeffding-Bentkus p-value for risk control.
"""

from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd
from scipy.stats import binom
from tqdm import tqdm

from .scores import AdaptiveScoreNormalizer, select_set_size


def hb_p_value(r_hat: float, n: int, alpha: float) -> float:
    """
    Hoeffding-Bentkus p-value for H: R > alpha.

    p_HB = min(
        exp(-n * h1(R_hat ∧ alpha, alpha)),
        e * P(Bin(n, alpha) >= floor(n * R_hat))
    )
    with h1(a,b) = a*log(a/b) + (1-a)*log((1-a)/(1-b)).

    Args:
        r_hat: Empirical risk.
        n: Calibration sample size.
        alpha: Risk level.

    Returns:
        P-value.
    """
    bentkus_p_value = np.e * binom.cdf(np.ceil(n * r_hat).astype(int), n, alpha)
    def h1(y: float, mu: float) -> float:
        with np.errstate(all="ignore"):
            return y * np.log(y / mu) + (1 - y) * np.log((1 - y) / (1 - mu))
    hoeffding_p_value = np.exp(-n * h1(np.minimum(r_hat, alpha), alpha))
    return float(np.fmin(bentkus_p_value, hoeffding_p_value))


def prepare_data(df: pd.DataFrame, config: Dict) -> pd.DataFrame:
    """
    Add composite_scores and best_possible_wer to dataframe using config normalization.

    Expects df to have columns: score (array/list per row), wer_pred_1..wer_pred_5.
    Mutates df in place and returns it.
    """
    normalizer = AdaptiveScoreNormalizer(
        gamma=config.get("gamma", 0.5),
        tau=config.get("tau", 0.05),
        beta=config.get("beta", 1.25),
        max_set_size=config.get("max_set_size", 5),
    )
    max_size = config.get("max_set_size", 5)

    def row_scores(row: pd.Series) -> np.ndarray:
        s = row.get("score")
        if s is None or (hasattr(s, "__len__") and len(s) == 0):
            return np.zeros(max_size)
        return normalizer(s)

    df = df.copy()
    df["composite_scores"] = df.apply(row_scores, axis=1)
    wer_cols = [f"wer_pred_{i}" for i in range(1, max_size + 1)]
    df["best_possible_wer"] = df[wer_cols].min(axis=1)
    return df


def calc_risk_mean_gap(
    calibration_set: pd.DataFrame,
    lambda_value: float,
    config: Dict,
) -> tuple:
    """
    Empirical risk = mean of bounded relative loss (selected_wer - best_wer, clipped by B).
    Also sets set_sizes, selected_wer, best_wer on calibration_set.
    """
    max_size = config.get("max_set_size", 5)
    B = config.get("B", 1.25)
    cal = calibration_set.copy()
    cal["set_sizes_idx"] = cal["composite_scores"].apply(
        lambda s: select_set_size(s, lambda_value, max_size) - 1
    )
    cal["set_sizes"] = cal["set_sizes_idx"] + 1
    wer_cols = [f"wer_pred_{i}" for i in range(1, max_size + 1)]
    cal["selected_wer"] = cal.apply(
        lambda row: row[wer_cols[row["set_sizes"] - 1]],
        axis=1,
    )
    cal["best_wer"] = cal[wer_cols].min(axis=1)
    cal["relative_gap"] = cal["selected_wer"] - cal["best_wer"]
    cal["gap"] = cal["relative_gap"].clip(upper=B)
    loss = cal["gap"].mean()
    return loss, cal


def linear_search_lambda_ltt(
    calibration_set: pd.DataFrame,
    lambda_vec: np.ndarray,
    config: Dict,
) -> Optional[float]:
    """
    Fixed direction: iterate from LARGEST to SMALLEST lambda.
    Stop at first lambda that fails to reject (p_value > delta).
    Return last lambda that had p_value <= delta.
    """
    n_calib = len(calibration_set)
    alpha = config["alpha"]
    delta = config["delta"]
    last_valid = None
    for lambda_val in reversed(lambda_vec):
        empirical_risk, _ = calc_risk_mean_gap(calibration_set, float(lambda_val), config)
        p_value = hb_p_value(empirical_risk, n_calib, alpha)
        if p_value < delta:
            last_valid = float(lambda_val)
        elif last_valid is not None:
            break
    return last_valid


def run_ltt(
    df: pd.DataFrame,
    config: Dict,
) -> Dict[str, Any]:
    """
    Run LTT with T trials (resampled calib/test). Returns results dict with trials,
    config, and prepared_data.
    """
    seed = config.get("seed", 42)
    n_trials = config.get("n_trials", 50)
    calib_fraction = config.get("calib_fraction", 0.4)
    max_set_size = config.get("max_set_size", 5)
    alpha = config["alpha"]
    delta = config["delta"]
    lambda_grid = np.arange(0.01, 1.0, 0.01)

    df = prepare_data(df, config)
    results_list: List[Optional[Dict]] = []

    for trial in tqdm(range(n_trials), desc="LTT trials"):
        rng = np.random.default_rng(seed + trial * 4)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_calib = int(len(df) * calib_fraction)
        calib_idx, test_idx = idx[:n_calib], idx[n_calib:]
        calibration_set = df.iloc[calib_idx].copy()
        test_set = df.iloc[test_idx].copy()

        min_lambda = linear_search_lambda_ltt(calibration_set, lambda_grid, config)
        if min_lambda is None:
            results_list.append(None)
            continue

        test_risk, test_set = calc_risk_mean_gap(test_set, min_lambda, config)
        wer_cols = [f"wer_pred_{i}" for i in range(1, max_set_size + 1)]
        fixed_wers = [test_set[f"wer_pred_{i}"].mean() for i in range(1, max_set_size + 1)]
        pred_cols = [f"pred_{i}" for i in range(1, max_set_size + 1)]
        selected_fixed_wer = None
        if all(c in test_set.columns for c in pred_cols):
            selected_pred = test_set.apply(
                lambda row: row[f"pred_{row['set_sizes']}"] if row["set_sizes"] <= max_set_size else row.get("hypotheses", [""])[0],
                axis=1,
            )
            # Could compute selected_fixed_wer with WER metric if we have refs
            selected_fixed_wer = None

        results_list.append({
            "trial": trial,
            "min_lambda": min_lambda,
            "test_risk": test_risk,
            "avg_set_size": test_set["set_sizes"].mean(),
            "median_set_size": test_set["set_sizes"].median(),
            "coverage": 1 - test_risk,
            "size_distribution": test_set["set_sizes"].value_counts().to_dict(),
            "selected_wer": test_set["selected_wer"].mean(),
            "best_wer": test_set["best_wer"].mean(),
            **{f"{i}_hyp_wer": test_set[f"wer_pred_{i}"].mean() for i in range(1, max_set_size + 1)},
            "selected_fixed_wer": selected_fixed_wer,
        })
    return {
        "trials": results_list,
        "config": config,
        "prepared_data": df,
    }
