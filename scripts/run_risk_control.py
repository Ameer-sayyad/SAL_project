#!/usr/bin/env python3
"""
Stage 4: Run risk control (LTT, CRC, Pareto) on risk_control_input.csv and print results.

Loads Contract 3 CSV, maps to internal format, runs LTT/CRC/Pareto from src.risk_control,
prints summary and comparison vs fixed set sizes (same style as main_for_ltt analyze_results).
"""

import argparse
import os
import sys
import yaml
import numpy as np
import pandas as pd

# Repo root = parent of scripts/
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.risk_control.ltt import run_ltt, prepare_data, calc_risk_mean_gap
from src.risk_control.crc import run_crc
from src.risk_control.pareto import run_pareto_testing


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_risk_control_input(csv_path: str) -> pd.DataFrame:
    """Load Contract 3 CSV and map to internal format: score, wer_pred_1..5, pred_1..5, hypotheses."""
    df = pd.read_csv(csv_path)
    # Score list per row (float); match main_for_ltt row['score'] as array of length 5
    def to_score_list(r):
        out = []
        for i in range(1, 6):
            v = r.get(f"score_{i}", np.nan)
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        return out
    df["score"] = df.apply(to_score_list, axis=1)
    for i in range(1, 6):
        df[f"wer_pred_{i}"] = pd.to_numeric(df[f"wer_setsize_{i}"], errors="coerce")
        df[f"pred_{i}"] = df[f"llm_pred_setsize_{i}"].astype(str)
    df["hypotheses"] = df.apply(
        lambda r: [str(r.get(f"hyp_{j}", "") or "") for j in range(1, 6)],
        axis=1,
    )
    return df


def _interpolate_fixed_wer(avg_size: float, wer_values: list) -> float:
    """Interpolate WER for fractional avg set size."""
    if avg_size <= 1:
        return wer_values[0]
    if avg_size >= len(wer_values):
        return wer_values[-1]
    i = int(avg_size)
    frac = avg_size - i
    return wer_values[i - 1] + (wer_values[i] - wer_values[i - 1]) * frac


def analyze_and_print(results: dict, method_name: str, config: dict) -> None:
    """Print summary and fixed-size comparison (analyze_results style)."""
    trials = [t for t in results["trials"] if t is not None]
    if not trials:
        print(f"\n[{method_name}] No successful trials.")
        return
    cfg = results["config"]
    max_size = cfg.get("max_set_size", 5)
    alpha = cfg.get("alpha", 0.05)
    delta = cfg.get("delta", 0.25)

    tri = pd.DataFrame(trials)
    print(f"\n{'='*60}")
    print(f"{method_name} Results Summary")
    print(f"{'='*60}")
    print(f"Target alpha: {alpha}, delta: {delta}")
    print(f"Trials: {len(trials)} successful")
    print(f"  Average coverage: {tri['coverage'].mean():.3f} ± {tri['coverage'].std():.3f}")
    print(f"  Average set size: {tri['avg_set_size'].mean():.2f} ± {tri['avg_set_size'].std():.2f}")
    print(f"  Average lambda: {tri['min_lambda'].mean():.3f}")
    print(f"  Selected WER: {tri['selected_wer'].mean():.4f} ± {tri['selected_wer'].std():.4f}")
    print(f"  Best possible WER: {tri['best_wer'].mean():.4f}")
    print(f"\nComparison with fixed set sizes:")
    for i in range(1, max_size + 1):
        c = f"{i}_hyp_wer"
        if c in tri.columns:
            print(f"  vs {i} hyp: {tri[c].mean():.4f} ± {tri[c].std():.4f}")
    avg_size = tri["avg_set_size"].mean()
    selected_wer = tri["selected_wer"].mean()
    fixed_wers = [tri[f"{i}_hyp_wer"].mean() for i in range(1, max_size + 1)]
    est_fixed = _interpolate_fixed_wer(avg_size, fixed_wers)
    diff = selected_wer - est_fixed
    pos = "under" if diff < 0 else "over"
    print(f"\nSelected (size={avg_size:.2f}, WER={selected_wer:.4f}) is {pos} fixed curve (est WER={est_fixed:.4f}) by {abs(diff):.4f}")
    print(f"Best WER + α = {tri['best_wer'].mean() + alpha:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Run risk control")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default=".", help="Directory containing risk_control_input.csv")
    parser.add_argument("--input_csv", type=str, default=None, help="Path to risk_control_input.csv (default: {output_dir}/risk_control_input.csv)")
    parser.add_argument("--method", type=str, default="all", choices=["ltt", "crc", "pareto", "all"], help="Which method to run")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = args.output_dir
    csv_path = args.input_csv or os.path.join(out_dir, "risk_control_input.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = load_risk_control_input(csv_path)
    # Use only val+test if split column exists
    if "split" in df.columns:
        df = df[df["split"].isin(["val", "test"])].copy()
    print(f"Loaded {len(df)} samples from {csv_path}")

    # Build config for risk control; support both reference keys (main_for_ltt) and YAML keys
    alpha_range = config.get("alpha_range")
    if alpha_range is not None:
        alpha = float(alpha_range[0]) if isinstance(alpha_range, (list, tuple)) else float(alpha_range)
    else:
        alpha = float(config.get("alpha", config.get("ALPHA", 0.05)))
    rc_config = {
        "alpha": alpha,
        "delta": config.get("delta", config.get("DELTA", 0.25)),
        "B": config.get("B", 1.25),
        "beta": config.get("beta", config.get("APPLY_REPEAT_PENALTY", 1.25)),
        "gamma": config.get("gamma", config.get("GAMMA", 0.5)),
        "tau": config.get("tau", config.get("SOFTMAX_TEMP", 0.05)),
        "n_trials": config.get("n_trials", config.get("NUM_OF_TRIES", 50)),
        "calib_fraction": config.get("calib_fraction", config.get("CALIB_SET_SIZE", 0.4)),
        "max_set_size": config.get("max_set_size", config.get("MAX_SET_SIZE", 5)),
        "seed": config.get("seed", config.get("SEED", 42)),
    }
    # Ensure beta is numeric (reference uses APPLY_REPEAT_PENALTY e.g. 1.5; False -> use 1.25)
    if rc_config["beta"] is False or rc_config["beta"] is None:
        rc_config["beta"] = 1.25

    if args.method in ("ltt", "all"):
        print("\n--- Running LTT ---")
        ltt_results = run_ltt(df, rc_config)
        analyze_and_print(ltt_results, "LTT", rc_config)

    if args.method in ("crc", "all"):
        print("\n--- Running CRC ---")
        crc_results = run_crc(df, rc_config)
        analyze_and_print(crc_results, "CRC", rc_config)

    if args.method in ("pareto", "all"):
        print("\n--- Running Pareto testing ---")
        pareto_config = {**rc_config, "n_trials": 1}
        pareto_config.setdefault("gamma_grid", [rc_config["gamma"]])
        pareto_config.setdefault("tau_grid", [rc_config["tau"]])
        pareto_config.setdefault("lambda_grid", np.arange(0.05, 1.0, 0.1).tolist())
        pareto_results = run_pareto_testing(df, pareto_config, output_dir=out_dir)
        if pareto_results.get("trials"):
            r0 = pareto_results["trials"][0]
            if r0.get("rejected"):
                best = r0["rejected"][-1]
                print(f"  Validated working point: lambda={best['lambda']:.3f}, gamma={best['gamma']}, tau={best['temp']}, avg_set_size={best['avg_set_size']:.2f}, WER={best['avg_wer']:.4f}")
            if r0.get("frontier") is not None:
                print(f"  Pareto frontier: {len(r0['frontier'])} points")
            if os.path.isdir(out_dir):
                print(f"  Plot saved to {os.path.join(out_dir, 'pareto_frontier_plot.png')}")

    print("\nDone.")


if __name__ == "__main__":
    main()
