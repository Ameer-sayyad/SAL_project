# SAL_project


# Adaptive Generative Error Correction (GER) via Risk Control: replication and linguistic analysis

Replication of **"Confident and Adaptive Generative Speech Recognition via Risk Control"**
(Damri & Laufer-Goldshtein, ICLR 2026) on Common Voice at the paper's scale, plus a
linguistic error analysis (course project SAL: Ameer Sayyad, Abhay R).
The base code is the authors' repository <https://github.com/amitdamritau/adaptive-ger> (MIT,
kept in `LICENSE`, original README in `UPSTREAM_README.md`). Our changes are listed below.

**Main deliverable:** [`results/Adaptive_GER_Linguistic_Analysis_Report.pdf`](results/Adaptive_GER_Linguistic_Analysis_Report.pdf)
(13 pages: quantitative tables, error taxonomy, case studies, threshold analysis, limitations).
Full numeric log of the run: [`results/SUMMARY.md`](results/SUMMARY.md).

## What the method does

Whisper-base beam-60 produces a 5-best list with scores. Instead of always giving all 5 to the LLM
(Llama-2-7B + LoRA), the adaptive rule keeps the smallest prefix n with
`sum_{i<=n} s_i >= lambda`, where `s = softmax(phi_gamma(c)/tau)`. `lambda` is calibrated with
Learn-then-Test (LTT), Conformal Risk Control (CRC) or Pareto Testing so the loss (WER of the
selected output minus the best WER over the 5 set sizes, clipped at 1.25) stays below `alpha`.

## Headline results (Common Voice, 50,000 clips: 35k train / 5k val / 10k test)

| System (instance-level WER %) | Common Voice |
|---|---|
| Whisper top-1 | 9.43 (corpus 9.11 on the test split) |
| LLM, fixed set size 1 / 2 / 3 / 4 / 5 | 8.42 / 7.17 / 6.66 / 6.37 / 6.13 (pooled val+test) |
| Oracle (best of the 5 set sizes) | 5.25 |
| Adaptive, LTT, lambda = 0.85 (test split) | 6.44 WER with 2.31 hypotheses on average (54% fewer than 5) |

Risk control (delta = 0.10, 30 trials; full tables in the report and `results/cv50_*.csv`):

| Method | alpha | avg set size | reduction vs 5 | rel. WER change | success rate (valid trials) |
|---|---|---|---|---|---|
| LTT | 1.2% | 3.16 | 36.8% | +1.4% (17/30 trials valid) | 1.00 |
| LTT | 1.6% | 2.27 | 54.5% | +6.8% | 1.00 |
| CRC | 1.0% | 3.05 | 39.1% | +1.7% | 0.68 (expectation guarantee) |
| Pareto | 1.6% | 2.77 | 44.7% | +3.2% | 1.00 |

Paper (Common Voice): LTT 3.29 (-34.2%, +2.28% WER), CRC 3.1 (-38.0%, +0.5%), Pareto 3.18 (-36.4%, +2.64%).
Absolute WERs are lower than the paper's (we used our own random 50k Common Voice sample, the paper's exact
subset is unknown); the relative behaviour matches for LTT and Pareto, CRC costs more WER than in the paper.

Linguistic analysis (test split, 10,000 utterances): adaptive GER removes 31.8% of Whisper's word errors; largest
relative reductions for near-homophone confusions (-44%), content insertions (-41%), homophones (-38%); content-word
deletions do not improve (+5.7%). See the report for the taxonomy, case studies and caveats (the taxonomy is rule-based,
not hand-annotated).

## What was NOT reproduced (please read)

* **TED-LIUM 3**: only the 1,155-utterance *test* set was evaluated, using the Common Voice-trained LLM cross-domain,
  with delta = 0.30 (nothing is valid at 0.10 with 462 calibration samples). This is not comparable to the paper's TED-LIUM
  numbers (paper trains on 35,500 TED-LIUM utterances). TED-LIUM training was not run.
* **CHiME-4**: not reproduced (no audio / scored N-best lists available).
* Inference is greedy beam-5 with repetition penalty 1.2 (the upstream script samples at temperature 0.1);
  the Llama-2 base is 4-bit NF4 quantised so that training/inference fit a 24 GB GPU; training was interrupted twice by our
  GPU-usage guard and resumed from checkpoint-500. LTT/CRC/Pareto alpha values were chosen from our own measured
  fixed-size risk range (0.88%-3.17%), not the paper's (1.38%-3.74%).

## Repository layout

```
scripts/                     pipeline (upstream, with our patches/additions marked below)
  generate_hypotheses_nbest.py   NEW  true Whisper N-best generator (stock whisper.decode returns one beam)
  generate_hypotheses.py            upstream stage 1 (single-beam; not used for the reported runs)
  prepare_llm_dataset.py            upstream stage 2 (70/10/20 split + prompts)
  finetune_llm.py                   PATCHED: new transformers API, 4-bit + bf16 + grad checkpointing,
                                    GPU throttle callback, --resume
  run_llm_inference_batched.py   NEW  batched, resumable LLM inference (greedy beam-5)
  run_llm_inference.py              upstream stage 4 (not used for the reported runs)
  run_risk_control.py               upstream stage 5 (LTT / CRC / Pareto)
src/risk_control/            upstream LTT, CRC, Pareto, score normalisation
configs/commonvoice.yaml     config used for Common Voice; configs/tedlium.yaml = upstream TED-LIUM config
tools/                       our helper scripts (run from the repo root)
  guard3.py                      NVML GPU guard (kills jobs above 90% 120 s-avg utilisation or 22 GB)
  make_manifest.py / make_ted_manifest.py / make_llm_dataset_ted.py   dataset preparation
  analyze_cv50.py / analyze_pareto_cv50.py / analyze_generic.py / run_ltt_sweep.sh   risk-control experiments
  ling_analysis.py               linguistic error analysis -> results/ling/
  build_report.py                builds the PDF report
weights/commonvoice_lora/    LoRA adapter (r=16, alpha=32) for Llama-2-7B trained on 35k Common Voice utterances (67 MB)
outputs/commonvoice/         hypotheses.csv (Whisper 5-best + scores, 50k) and risk_control_input.csv (LLM outputs + WERs, val+test 15k)
outputs/ted_legacy_test/     same for the 1,155 TED-LIUM-3 test utterances
results/                     report PDF, SUMMARY.md, risk-control tables (csv/log), results/ling/ (taxonomy tables, figures, case studies)
logs/                        LLM training logs
```

## Weights and models

* `weights/commonvoice_lora/adapter_model.safetensors` is only the **LoRA adapter**. The base model
  `meta-llama/Llama-2-7b-hf` is gated: request access on Hugging Face and pass your own token (`HF_TOKEN`). The
  adapter is a derivative of Llama 2 and is subject to the Llama 2 Community License. The tokenizer is loaded from the base model.
* ASR model: `openai/whisper` "base" (downloaded automatically by `openai-whisper`).
* Never commit tokens. `.hf_token` is git-ignored.

## Reproducing

```bash
pip install -r requirements-run.txt        # also: python -c "import nltk; nltk.download('cmudict'); nltk.download('averaged_perceptron_tagger_eng')"
export HF_TOKEN=...                        # Llama-2 access
# 0. Common Voice subset (CC0): put train.tsv and clips/ under common_voice_subset/, then
python tools/make_manifest.py 50000 outputs/commonvoice/manifest.csv
# 1. Whisper-base beam-60 N-best (batch size 1 was the fastest on our machine; ~1 s/clip)
python scripts/generate_hypotheses_nbest.py --config configs/commonvoice.yaml --output_dir outputs/commonvoice --manifest outputs/commonvoice/manifest.csv --batch_size 1
# 2. 70/10/20 split and prompts
python scripts/prepare_llm_dataset.py --config configs/commonvoice.yaml --output_dir outputs/commonvoice
# 3a. LoRA fine-tuning (5 epochs, effective batch 32, 4-bit base)
python scripts/finetune_llm.py --config configs/commonvoice.yaml --output_dir outputs/commonvoice
# 3b. LLM inference for set sizes 1..5 on val+test
python scripts/run_llm_inference_batched.py --config configs/commonvoice.yaml --output_dir outputs/commonvoice --checkpoint outputs/commonvoice/finetuned_lora/final_model --batch_size 12
# 4. Risk control
python tools/analyze_cv50.py            # LTT + CRC
python tools/analyze_pareto_cv50.py     # Pareto testing
```

**Reproducing only the analysis (no GPU, uses the shipped outputs):**

```bash
python tools/analyze_cv50.py            # results/cv50_ltt_crc.csv
python tools/ling_analysis.py           # results/ling/*.csv, cases.json   (re-run from the repo root; Table A was checked identical)
python tools/build_report.py            # results/Adaptive_GER_Linguistic_Analysis_Report.pdf
```

To use the shipped adapter for inference, point `--checkpoint` at `weights/commonvoice_lora`. Run all scripts
from the repository root. Check the script's `--help` for exact arguments; the commands above are the ones we used.

Compute used: one 24 GB GPU (NVIDIA RTX PRO 4000 Blackwell), kept below 90% utilisation / 22 GB by `tools/guard3.py`
(batch sizes were tuned to fit; the number of samples and the procedure were not changed).

## Data licences

Common Voice is CC0; TED-LIUM 3 is CC BY-NC-ND 3.0 (not redistributed here: `outputs/ted_legacy_test` contains only text
hypotheses and derived scores). Audio is not included in this repository.

## Citation

Damri, A., & Laufer-Goldshtein, B. (2026). Confident and Adaptive Generative Speech Recognition via Risk Control. ICLR 2026.
