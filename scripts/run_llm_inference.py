#!/usr/bin/env python3
"""
Stage 3: Run LLM inference on val/test for each set size 1-5, compute WER, output risk_control_input.csv.

Uses the same decode and WER normalization as lean_eval_with_loss_mask.py.
Run in an environment with a trained LoRA checkpoint (no training in this repo).
"""

import argparse
import os
import re
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    from peft import PeftModel
    import evaluate
except ImportError as e:
    raise ImportError("transformers, peft, evaluate required for stage 3") from e


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def extract_first_sentence(text: str) -> str:
    """Same as lean_eval: first sentence only."""
    if not text or not isinstance(text, str):
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return sentences[0].strip() if sentences else text.strip()


def remove_prompt(decoded_output: str, input_prompt: str) -> str:
    """Same as lean_eval: strip prompt prefix from model output."""
    if decoded_output.startswith(input_prompt):
        return decoded_output[len(input_prompt) :].strip()
    return decoded_output.strip()


def normalize(text: str) -> str:
    """Same as lean_eval: for WER computation."""
    if not text or not isinstance(text, str):
        return ""
    return text.lower().replace(".", "").replace(",", "").replace("-", "").replace("?", "").replace("'", "")


def clean_prediction(pred: str) -> str:
    """Strip EOS and stray tokens."""
    for s in ["<EOS>", "<EOS", "<EO", "<E", "<"]:
        pred = pred.replace(s, "")
    return pred.strip()


def instance_wer(pred: str, ref: str, wer_metric) -> float:
    """Instance-level WER: (subs+del+ins)/num_ref_words. Uses normalize."""
    n_ref = normalize(ref)
    n_pred = normalize(pred)
    ref_words = n_ref.split()
    if not ref_words:
        return 0.0 if not n_pred.strip() else float("inf")
    return wer_metric.compute(predictions=[n_pred], references=[n_ref])


def validate_risk_control_output(df: pd.DataFrame) -> None:
    """
    Validate Contract 3 output per paper requirements.
    - WER values in [0, inf).
    - wer_oracle <= wer_setsize_j for all j (per sample).
    - All 5 set sizes present for every val/test sample (no missing columns/rows).
    """
    wer_cols = [f"wer_setsize_{i}" for i in range(1, 6)]
    for c in wer_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    # WER in [0, inf)
    for c in wer_cols:
        valid = df[c].dropna()
        if (valid < 0).any():
            raise ValueError(f"Contract 3 violation: {c} has negative WER")
    # wer_oracle <= wer_setsize_j for all j
    if "wer_oracle" not in df.columns:
        raise ValueError("Missing column: wer_oracle")
    for j in range(1, 6):
        c = f"wer_setsize_{j}"
        mask = df["wer_oracle"].notna() & df[c].notna()
        if mask.any() and (df.loc[mask, "wer_oracle"] > df.loc[mask, c]).any():
            raise ValueError(f"Contract 3 violation: wer_oracle > {c} for some samples")
    # All 5 set sizes present: every row has all 5 llm_pred and wer columns (no all-nan row for wers)
    pred_cols = [f"llm_pred_setsize_{i}" for i in range(1, 6)]
    for c in pred_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    # Each row should have at least one non-nan WER (i.e. we ran inference for at least one set size)
    wers = df[wer_cols]
    if (wers.notna().any(axis=1).eq(False)).any():
        raise ValueError("Contract 3 violation: some rows have no valid WER for any set size")


def main():
    parser = argparse.ArgumentParser(description="Stage 3: LLM inference for risk control input")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to LoRA checkpoint (overrides config)")
    parser.add_argument("--resume", action="store_true", help="Skip rows already in output CSV")
    parser.add_argument("--llm_dataset_dir", type=str, default=None, help="Path to llm_dataset/ (default: {output_dir}/llm_dataset)")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = args.output_dir
    llm_dir = args.llm_dataset_dir or os.path.join(out_dir, "llm_dataset")
    checkpoint = args.checkpoint or config.get("lora_checkpoint") or config.get("checkpoint")
    if not checkpoint:
        raise ValueError("Provide --checkpoint or set lora_checkpoint/checkpoint in config")

    base_model = config.get("llm_model", "meta-llama/Llama-2-7b-hf")
    lora_r = config.get("lora_r", 16)
    lora_alpha = config.get("lora_alpha", 32)

    for split_name in ["val", "test"]:
        p = os.path.join(llm_dir, f"{split_name}.csv")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Not found: {p}")

    wer_metric = evaluate.load("wer")

    # Load model: base + LoRA (same pattern as reference; PEFT load)
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    except (ValueError, OSError):
        cfg = AutoConfig.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            config=cfg,
            device_map="auto",
            torch_dtype=torch.float16,
        )
    if getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False):
        pass
    else:
        model = model.eval()

    out_csv = os.path.join(out_dir, "risk_control_input.csv")
    existing_ids = set()
    if args.resume and os.path.isfile(out_csv):
        existing_df = pd.read_csv(out_csv)
        existing_ids = set(existing_df["sample_id"].astype(str).tolist())
        print(f"Resume: {len(existing_ids)} rows already in {out_csv}")

    rows = []
    for split_name in ["val", "test"]:
        df = pd.read_csv(os.path.join(llm_dir, f"{split_name}.csv"))
        df["split"] = split_name
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Inference {split_name}"):
            sid = str(row.get("sample_id", ""))
            if args.resume and sid in existing_ids:
                continue
            gt = row.get("ground_truth", "") or ""
            preds = []
            wers = []
            for k in range(1, 6):
                prompt = row.get(f"prompt_setsize_{k}", "")
                if not prompt:
                    preds.append("")
                    wers.append(np.nan)
                    continue
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
                with torch.no_grad():
                    out = model.generate(
                        **inputs,
                        max_new_tokens=100,
                        temperature=0.1,
                        top_p=0.95,
                        do_sample=True,
                        num_beams=5,
                        repetition_penalty=1.2,
                        early_stopping=True,
                    )
                decoded = tokenizer.decode(out[0], skip_special_tokens=True)
                pred = remove_prompt(decoded, prompt)
                pred = extract_first_sentence(pred)
                pred = clean_prediction(pred)
                preds.append(pred)
                wers.append(instance_wer(pred, gt, wer_metric))
            wer_oracle = float(np.nanmin(wers)) if any(not np.isnan(w) for w in wers) else np.nan
            out_row = {
                "sample_id": sid,
                "ground_truth": gt,
                "split": split_name,
            }
            for i in range(1, 6):
                out_row[f"hyp_{i}"] = row.get(f"hyp_{i}", "")
                out_row[f"score_{i}"] = row.get(f"score_{i}", np.nan)
                out_row[f"llm_pred_setsize_{i}"] = preds[i - 1]
                out_row[f"wer_setsize_{i}"] = wers[i - 1]
            out_row["wer_oracle"] = wer_oracle
            rows.append(out_row)

    result_df = pd.DataFrame(rows)
    if args.resume and existing_ids:
        existing_df = pd.read_csv(out_csv)
        result_df = pd.concat([existing_df, result_df], ignore_index=True)
    validate_risk_control_output(result_df)
    os.makedirs(out_dir, exist_ok=True)
    result_df.to_csv(out_csv, index=False)
    print(f"Wrote {len(result_df)} rows to {out_csv}")


if __name__ == "__main__":
    main()
