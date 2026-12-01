"""
Pareto testing: joint optimization of (gamma, tau, lambda) with fixed-sequence LTT validation.

Splits calibration into calib_1 (frontier extraction) and calib_2 (statistical validation).
On calib_1: grid over (gamma, tau, lambda) -> (avg_set_size, WER) -> Pareto frontier.
On calib_2: fixed-sequence LTT over frontier points (sorted by WER); stop at first failure.
Output: Pareto frontier plot and validated working points.
"""

from typing import Dict, List, Any, Optional, Tuple
import os
import numpy as np
import pandas as pd
from scipy.stats import binom
from tqdm import tqdm
import matplotlib.pyplot as plt

from .scores import AdaptiveScoreNormalizer, select_set_size
from .ltt import prepare_data, calc_risk_mean_gap, hb_p_value


def _is_pareto(costs: np.ndarray) -> np.ndarray:
    """Boolean mask of Pareto-efficient rows (minimize both objectives)."""
    n = costs.shape[0]
    is_eff = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if np.all(costs[j] < costs[i]):
                is_eff[i] = False
                break
    return is_eff


def extract_frontier(wp_df: pd.DataFrame) -> pd.DataFrame:
    """Extract Pareto frontier from working points (avg_set_size, avg_wer)."""
    costs = wp_df[["avg_set_size", "avg_wer"]].values
    mask = _is_pareto(costs)
    frontier = wp_df[mask].copy()
    frontier = frontier.sort_values("avg_wer", ascending=True).reset_index(drop=True)
    return frontier


def _eval_wp(
    df: pd.DataFrame,
    lambda_val: float,
    gamma: float,
    tau: float,
    config: Dict,
) -> Tuple[float, float]:
    """Return (avg_set_size, avg_wer) for given (lambda, gamma, tau) on df."""
    cfg = {**config, "gamma": gamma, "tau": tau}
    df_prep = prepare_data(df.copy(), cfg)
    max_size = config.get("max_set_size", 5)
    df_prep["set_sizes"] = df_prep["composite_scores"].apply(
        lambda s: select_set_size(s, lambda_val, max_size)
    )
    wer_cols = [f"wer_pred_{i}" for i in range(1, max_size + 1)]
    df_prep["selected_wer"] = df_prep.apply(
        lambda row: row[wer_cols[row["set_sizes"] - 1]],
        axis=1,
    )
    return df_prep["set_sizes"].mean(), df_prep["selected_wer"].mean()


def run_pareto_testing(
    df: pd.DataFrame,
    config: Dict,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run Pareto testing: calib_1 for frontier, calib_2 for fixed-sequence LTT.

    Config should include: gamma_grid, tau_grid (or single gamma/tau), lambda_grid,
    alpha, delta, B, beta, max_set_size, seed. Optional: calib_fraction, pareto_calib_1_frac.
    """
    seed = config.get("seed", 42)
    n_trials = config.get("n_trials", 1)  # Can run multiple splits
    calib_fraction = config.get("calib_fraction", 0.5)
    calib_1_frac = config.get("pareto_calib_1_frac", 0.5)  # Of calibration, frac for calib_1
    alpha = config["alpha"]
    delta = config["delta"]
    max_size = config.get("max_set_size", 5)

    gamma_vals = config.get("gamma_grid", [config.get("gamma", 0.5)])
    tau_vals = config.get("tau_grid", [config.get("tau", 0.05)])
    lambda_vals = config.get("lambda_grid", np.arange(0.01, 1.0, 0.05).tolist())
    if isinstance(gamma_vals, (int, float)):
        gamma_vals = [gamma_vals]
    if isinstance(tau_vals, (int, float)):
        tau_vals = [tau_vals]
    lambda_vals = np.atleast_1d(lambda_vals)

    all_results = []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed + trial)
        idx = np.arange(len(df))
        rng.shuffle(idx)
        n_calib = int(len(df) * calib_fraction)
        calib_idx, test_idx = idx[:n_calib], idx[n_calib:]
        n_calib_1 = int(n_calib * calib_1_frac)
        calib_1_idx, calib_2_idx = calib_idx[:n_calib_1], calib_idx[n_calib_1:]
        df_calib_1 = df.iloc[calib_1_idx].copy()
        df_calib_2 = df.iloc[calib_2_idx].copy()

        # Grid on calib_1
        wp_list = []
        combos = [
            (float(l), float(g), float(t))
            for l in lambda_vals
            for g in gamma_vals
            for t in tau_vals
        ]
        for lambda_val, gamma, tau in tqdm(combos, desc="Pareto grid", leave=False):
            try:
                avg_size, avg_wer = _eval_wp(df_calib_1, lambda_val, gamma, tau, config)
                wp_list.append({
                    "lambda": lambda_val,
                    "gamma": gamma,
                    "temp": tau,
                    "avg_set_size": avg_size,
                    "avg_wer": avg_wer,
                })
            except Exception:
                continue
        if not wp_list:
            all_results.append({"trial": trial, "frontier": None, "rejected": []})
            continue
        wp_df = pd.DataFrame(wp_list)
        frontier_df = extract_frontier(wp_df)

        # Fixed-sequence LTT on calib_2 (frontier sorted by WER)
        rejected = []
        for _, row in frontier_df.iterrows():
            lambda_val, gamma, tau = row["lambda"], row["gamma"], row["temp"]
            cfg = {**config, "gamma": gamma, "tau": tau}
            df_cal2_prep = prepare_data(df_calib_2.copy(), cfg)
            risk, _ = calc_risk_mean_gap(df_cal2_prep, lambda_val, config)
            n2 = len(df_calib_2)
            p_val = hb_p_value(risk, n2, alpha)
            if p_val < delta:
                rejected.append({
                    "lambda": lambda_val,
                    "gamma": gamma,
                    "temp": tau,
                    "avg_set_size": row["avg_set_size"],
                    "avg_wer": row["avg_wer"],
                    "empirical_risk": risk,
                    "p_value": p_val,
                })
            else:
                break

        # Constant set size WERs for plot
        wer_cols = [f"wer_pred_{i}" for i in range(1, max_size + 1)]
        constant_wers = {}
        for i in range(1, max_size + 1):
            if f"wer_pred_{i}" in df_calib_1.columns:
                constant_wers[i] = df_calib_1[f"wer_pred_{i}"].mean()
            else:
                constant_wers[i] = np.nan

        all_results.append({
            "trial": trial,
            "wp_df": wp_df,
            "frontier": frontier_df,
            "rejected": rejected,
            "constant_set_size_wers": constant_wers,
        })

    # Plot first trial if output_dir given
    if output_dir and all_results and all_results[0].get("wp_df") is not None:
        os.makedirs(output_dir, exist_ok=True)
        r0 = all_results[0]
        wp_df = r0["wp_df"]
        frontier_df = r0["frontier"]
        constant_wers = r0.get("constant_set_size_wers") or {}
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.scatter(wp_df["avg_set_size"], wp_df["avg_wer"] * 100, alpha=0.3, s=30, color="gray", label="All working points")
        if frontier_df is not None and len(frontier_df) > 0:
            ax.scatter(frontier_df["avg_set_size"], frontier_df["avg_wer"] * 100, alpha=0.8, s=100, color="red", edgecolors="darkred", linewidths=1.5, label="Pareto frontier")
            if len(frontier_df) > 1:
                sf = frontier_df.sort_values("avg_set_size")
                ax.plot(sf["avg_set_size"], sf["avg_wer"] * 100, "r--", alpha=0.5, linewidth=1.5)
        if constant_wers:
            sizes = sorted(k for k in constant_wers if not np.isnan(constant_wers[k]))
            if sizes:
                wers = [constant_wers[i] * 100 for i in sizes]
                ax.plot(sizes, wers, "b-o", linewidth=2, markersize=8, alpha=0.8, label="Constant set size WER")
        ax.set_xlabel("Set Size", fontsize=12)
        ax.set_ylabel("WER (%)", fontsize=12)
        ax.legend(loc="best")
        ax.set_xticks(range(1, 6))
        fig.tight_layout()
        plot_path = os.path.join(output_dir, "pareto_frontier_plot.png")
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return {
        "trials": all_results,
        "config": config,
    }
