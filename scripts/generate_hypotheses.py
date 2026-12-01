#!/usr/bin/env python3
"""
Stage 1: Generate ASR hypotheses from preprocessed audio using Whisper beam search.

Uses the same Whisper usage and repetition handling as generate_common_voice_whisper.py.
Run this script in an environment where Whisper is installed (no Whisper execution in this repo).

Input: Manifest CSV (sample_id, ground_truth, audio_path) and config.
Output: hypotheses.csv (Contract 1) with sample_id, ground_truth, hyp_1..hyp_5, score_1..score_5.
Scores are in descending order; only unique hypotheses (deduped by normalized text).
"""

import argparse
import os
import re
import yaml
import pandas as pd
import numpy as np
from tqdm import tqdm

try:
    import whisper
    from whisper.normalizers import EnglishTextNormalizer
except ImportError:
    whisper = None
    EnglishTextNormalizer = None
try:
    from num2words import num2words
except ImportError:
    num2words = None

# Same as reference: single normalizer instance
_normalizer = EnglishTextNormalizer() if EnglishTextNormalizer else None


def load_config(config_path: str) -> dict:
    """Load YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def normalize_text(text: str) -> str:
    """Same as reference (generate_common_voice_whisper.py): normalizer + num2words, fallback on exception."""
    if _normalizer is None or text is None:
        return str(text) if text else ""
    try:
        out = _normalizer(str(text))
        if num2words is not None:
            out = re.sub(
                r"[-+]?\d*\.?\d+|\d+%?",
                lambda m: num2words(m.group()),
                out,
            ).replace("%", " percent")
    except Exception:
        out = _normalizer(str(text))
    return out if len(out) > 0 else "<UNK>"


def process_audio_with_whisper(audio_path: str, model, beam_size: int):
    """
    Same logic as reference process_audio_with_whisper: load_audio, pad_or_trim,
    log_mel_spectrogram, DecodingOptions(language='en', beam_size=beam_size),
    whisper.decode; then extract unique hypotheses by normalized text (seen_texts).
    Returns (hypotheses, scores) or (None, None) on error.
    """
    if whisper is None:
        raise ImportError("openai-whisper is required for stage 1")
    if not os.path.exists(audio_path):
        return None, None
    try:
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        options = whisper.DecodingOptions(language="en", beam_size=beam_size)
        results_with_scores = whisper.decode(model, mel, options)
    except Exception:
        return None, None

    hypotheses = []
    scores = []
    seen_texts = set()
    # Reference: for text, score in results_with_scores (expect iterable of (text, score))
    try:
        for text, score in results_with_scores:
            normalized_text = normalize_text(text)
            if normalized_text in seen_texts:
                continue
            seen_texts.add(normalized_text)
            hypotheses.append(normalized_text)
            scores.append(score)
    except (TypeError, ValueError):
        # If decode returns a single DecodingResult, wrap as one item
        res = results_with_scores
        text = getattr(res, "text", str(res))
        score = getattr(res, "avg_logprob", 0.0)
        normalized_text = normalize_text(text)
        hypotheses = [normalized_text]
        scores = [float(score)]

    return hypotheses, scores


def process_one(
    audio_path: str,
    ground_truth: str,
    sample_id: str,
    model,
    beam_width: int,
) -> dict:
    """
    Run Whisper (reference process_audio_with_whisper), take top-5 unique hypotheses.
    Normalize ground_truth like reference. Pad to 5 with empty/nan if fewer.
    """
    hypotheses, scores = process_audio_with_whisper(audio_path, model, beam_width)
    if hypotheses is None or scores is None:
        return {"sample_id": sample_id, "ground_truth": ground_truth, "error": "decode_failed"}

    # Normalize ground truth like reference
    normalized_gt = normalize_text(ground_truth)

    # Descending order by score (best first)
    if hypotheses and scores:
        order = np.argsort(scores)[::-1]
        hypotheses = [hypotheses[i] for i in order]
        scores = [scores[i] for i in order]
    # Top-5 only; pad to 5
    max_n = 5
    hypotheses = (hypotheses + [""] * max_n)[:max_n]
    scores = (list(map(float, scores)) + [np.nan] * max_n)[:max_n]

    row = {"sample_id": sample_id, "ground_truth": normalized_gt}
    for i in range(max_n):
        row[f"hyp_{i+1}"] = hypotheses[i]
        row[f"score_{i+1}"] = scores[i]
    return row


def main():
    parser = argparse.ArgumentParser(description="Stage 1: Generate Whisper hypotheses")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")
    parser.add_argument("--manifest", type=str, required=True, help="CSV with sample_id, ground_truth, audio_path")
    args = parser.parse_args()

    config = load_config(args.config)
    whisper_model = config.get("whisper_model", "base")
    beam_width = int(config.get("beam_width", 60))

    df_manifest = pd.read_csv(args.manifest)
    for col in ["sample_id", "ground_truth", "audio_path"]:
        if col not in df_manifest.columns:
            raise ValueError(f"Manifest must have column: {col}")

    if whisper is None:
        raise ImportError("Install openai-whisper for stage 1")
    model = whisper.load_model(whisper_model)

    rows = []
    for _, r in tqdm(df_manifest.iterrows(), total=len(df_manifest), desc="Generating hypotheses"):
        row = process_one(
            r["audio_path"],
            r["ground_truth"],
            r["sample_id"],
            model,
            beam_width,
        )
        if "error" in row:
            continue
        rows.append(row)

    out_df = pd.DataFrame(rows)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "hypotheses.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
