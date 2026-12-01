#!/usr/bin/env python3
"""
Stage 2: Prepare LLM dataset from hypotheses.csv (Contract 1).

Split 70:10:20 train/val/test. Train: one prompt with all 5 hypotheses.
Val/Test: prompt_setsize_1..prompt_setsize_5 (one prompt per set size).
Uses the same prompt template and normalization approach as lean_finetune_with_loss_mask.py.
"""

import argparse
import os
import re
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm

try:
    from num2words import num2words
except ImportError:
    num2words = None


PROMPT_TEMPLATE = (
    "Correct this speech recognition transcript using the hypotheses below. "
    "Provide ONLY the corrected transcript, nothing more.\n\n"
    "###Hypotheses:\n{hyps_block}\n\n"
    "###Corrected-transcript:"
)


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def normalize_for_prompt(text: str) -> str:
    """Light normalization for prompt text (match reference: strip punctuation)."""
    if not isinstance(text, str) or pd.isna(text):
        return ""
    t = text.strip().replace(".", "")
    return t if t else ""


def build_hypotheses_block(hyp_list: list, max_k: int = 5) -> str:
    """Format first max_k hypotheses as '- {hyp_1}\n- {hyp_2}\n...'"""
    lines = []
    for i, h in enumerate(hyp_list[:max_k]):
        if h is None or (isinstance(h, float) and np.isnan(h)):
            h = ""
        lines.append("- " + str(h).strip())
    return "\n".join(lines) if lines else "- "


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Prepare LLM dataset")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")
    parser.add_argument("--hypotheses_csv", type=str, default=None, help="Path to hypotheses.csv (default: {output_dir}/hypotheses.csv)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (default: from config)")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    out_dir = args.output_dir
    hyp_path = args.hypotheses_csv or os.path.join(out_dir, "hypotheses.csv")

    if not os.path.isfile(hyp_path):
        raise FileNotFoundError(f"hypotheses.csv not found: {hyp_path}")

    df = pd.read_csv(hyp_path)
    for col in ["sample_id", "ground_truth"] + [f"hyp_{i}" for i in range(1, 6)] + [f"score_{i}" for i in range(1, 6)]:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Split 70:10:20
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    n = len(idx)
    n_train = int(0.70 * n)
    n_val = int(0.10 * n)
    n_test = n - n_train - n_val
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]

    def get_hyps(row):
        return [normalize_for_prompt(row.get(f"hyp_{i}", "")) for i in range(1, 6)]

    def add_prompts(part: pd.DataFrame) -> pd.DataFrame:
        part = part.copy()
        for k in range(1, 6):
            part[f"prompt_setsize_{k}"] = part.apply(
                lambda r: PROMPT_TEMPLATE.format(hyps_block=build_hypotheses_block(get_hyps(r), max_k=k)),
                axis=1,
            )
        return part

    train_df = df.iloc[train_idx].copy()
    train_df["split"] = "train"
    train_df["prompt_setsize_5"] = train_df.apply(
        lambda r: PROMPT_TEMPLATE.format(hyps_block=build_hypotheses_block(get_hyps(r), max_k=5)),
        axis=1,
    )
    for k in range(1, 5):
        train_df[f"prompt_setsize_{k}"] = train_df.apply(
            lambda r, kk=k: PROMPT_TEMPLATE.format(hyps_block=build_hypotheses_block(get_hyps(r), max_k=kk)),
            axis=1,
        )

    val_df = add_prompts(df.iloc[val_idx].copy())
    val_df["split"] = "val"
    test_df = add_prompts(df.iloc[test_idx].copy())
    test_df["split"] = "test"

    # Validation: no null prompts in val/test
    for name, part in [("val", val_df), ("test", test_df)]:
        for k in range(1, 6):
            nulls = part[f"prompt_setsize_{k}"].isna().sum()
            if nulls > 0:
                raise ValueError(f"{name} has {nulls} null prompt_setsize_{k}")
        if part["ground_truth"].isna().any():
            raise ValueError(f"{name} has null ground_truth")

    llm_dir = os.path.join(out_dir, "llm_dataset")
    os.makedirs(llm_dir, exist_ok=True)
    for name, part in tqdm([("train", train_df), ("val", val_df), ("test", test_df)], desc="Writing splits"):
        part.to_csv(os.path.join(llm_dir, f"{name}.csv"), index=False)
    print(f"Wrote train={len(train_df)}, val={len(val_df)}, test={len(test_df)} to {llm_dir}")


if __name__ == "__main__":
    main()
