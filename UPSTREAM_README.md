# Adaptive GER

This repository is the official implementation of 'Confident and Adaptive Generative Speech Recognition via Risk Control' (ICLR 2026 paper) — adaptive hypothesis selection for LLM-based ASR error correction with finite-sample statistical guarantees.  It provides a 4-stage pipeline that selects how many ASR hypotheses to pass to an LLM using **Learn Then Test (LTT)** and **Pareto testing** with statistical guarantees.

- **Paper**: [OpenReview](https://openreview.net/forum?id=ck5T7QeiDh) *(ICLR 2026; arXiv link will be added upon publication)*

## Pipeline order

Run the following scripts **in this order** (each stage consumes the output of the previous one). All scripts write under `--output_dir` unless overridden (e.g. `--hypotheses_csv`, `--llm_dataset_dir`, `--input_csv`). **Step 1** assumes the manifest CSV is already prepared (see Quick Start step 1).

| Step | Script | Output / purpose |
|------|--------|------------------|
| 1 | `scripts/generate_hypotheses.py` | `hypotheses.csv` (Contract 1) |
| 2 | `scripts/prepare_llm_dataset.py` | `llm_dataset/{train,val,test}.csv` (Contract 2) |
| 3 | `scripts/finetune_llm.py` | LoRA checkpoint (train on Contract 2) |
| 4 | `scripts/run_llm_inference.py` | `risk_control_input.csv` (Contract 3) |
| 5 | `scripts/run_risk_control.py` | Printed results + optional Pareto plot |

Default file propagation (with `--output_dir ./out`):  
`./out/hypotheses.csv` → `./out/llm_dataset/{train,val,test}.csv` → `./out/finetuned_lora/` (checkpoint) → `./out/risk_control_input.csv` → risk control reads `./out/risk_control_input.csv`.

## Quick Start

1. **Prepare audio and manifest**  
   Preprocess your audio (WAV, 16 kHz mono). The pipeline expects a **manifest CSV** (not a raw directory): one row per sample with columns `sample_id`, `ground_truth`, and `audio_path`. This matches the implementation (one-to-one mapping of audio → reference transcript) and is required for Stages 1–2.

2. **Generate hypotheses (Stage 1)**  
   Run Whisper beam search and save top-5 unique hypotheses:
   ```bash
   python scripts/generate_hypotheses.py --config configs/tedlium.yaml --output_dir ./out --manifest /path/to/manifest.csv
   ```

3. **Prepare LLM dataset (Stage 2)**  
   Split 70:10:20 and build prompts for train/val/test:
   ```bash
   python scripts/prepare_llm_dataset.py --config configs/tedlium.yaml --output_dir ./out
   ```

4. **Finetune LLM (Stage 3a)**  
   Train LoRA on the train split (same prompt format and loss masking as the paper):
   ```bash
   python scripts/finetune_llm.py --config configs/tedlium.yaml --output_dir ./out [--use_4bit]
   ```
   Checkpoint is saved to `./out/finetuned_lora/final_model`. For gated models (e.g. Llama-2), set `HF_TOKEN` or `hf_token` in config.

5. **LLM inference (Stage 3b)**  
   Run inference for set sizes 1–5 on val/test using the LoRA checkpoint:
   ```bash
   python scripts/run_llm_inference.py --config configs/tedlium.yaml --output_dir ./out --checkpoint ./out/finetuned_lora/final_model [--resume]
   ```

6. **Risk control (Stage 4)**  
   Run LTT, CRC, and Pareto and print results:
   ```bash
   python scripts/run_risk_control.py --config configs/tedlium.yaml --output_dir ./out [--method ltt|crc|pareto|all]
   ```

## Data contracts

### Contract 1 – hypotheses.csv (Stage 1 output)

| Column       | Type   | Description                    |
|-------------|--------|--------------------------------|
| sample_id   | string | Unique ID                      |
| ground_truth | string | Reference transcript           |
| hyp_1 … hyp_5 | string | Hypothesis text (top-5, unique) |
| score_1 … score_5 | float | Log-likelihood (descending)  |

### Contract 2 – llm_dataset/train.csv, val.csv, test.csv (Stage 2 output)

| Column           | Description                                |
|------------------|--------------------------------------------|
| sample_id        | Same as Contract 1                         |
| ground_truth     | Same as Contract 1                         |
| split            | train / val / test                         |
| prompt_setsize_1 … prompt_setsize_5 | Prompt with first 1…5 hypotheses |
| hyp_1 … hyp_5, score_1 … score_5 | Carried from Contract 1          |

### Contract 3 – risk_control_input.csv (Stage 3b: LLM inference output)

| Column               | Description                                  |
|----------------------|----------------------------------------------|
| sample_id, ground_truth, split | As before                    |
| hyp_1…hyp_5, score_1…score_5  | As before                    |
| llm_pred_setsize_1 … llm_pred_setsize_5 | LLM output for each set size |
| wer_setsize_1 … wer_setsize_5 | Instance WER vs ground_truth        |
| wer_oracle           | min(wer_setsize_1, …, wer_setsize_5)         |

## External resources

- **Datasets**: TED-LIUM, CHiME-4, Common Voice – prepare audio and a **manifest CSV** as required for Step 1 (see Pipeline order).

## Requirements

- Python 3.9+
- Install: `pip install -r requirements.txt`  
  (Steps 1 and 3 require Whisper / transformers+peft in the environment where you run them.)
- Requirements are pinned in `requirements.txt` for reproducibility.

## License

MIT License — see [LICENSE](LICENSE).
