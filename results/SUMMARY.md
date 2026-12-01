# Adaptive GER (ICLR 2026) - replication on Common Voice (paper scale)

Pipeline run end to end: Whisper-base beam-60 N-best (50,000 clips) -> 70/10/20 split (35k/5k/10k)
-> Llama-2-7B LoRA fine-tune (5 epochs) -> LLM inference at set sizes 1-5 (15k val+test samples)
-> risk control (LTT, CRC, Pareto). All numbers are instance-level mean WER unless noted.

## Fixed set sizes (Llama-2-7B + LoRA)
| Set size | 1 | 2 | 3 | 4 | 5 | Oracle |
|---|---|---|---|---|---|---|
| WER (%) | 8.42 | 7.17 | 6.66 | 6.37 | 6.13 | 5.25 |

Whisper top-1 corpus WER: 9.15%. Paper (Common Voice): baseline 12.44, GER 8.32, oracle 6.96.
My absolute WERs are lower on every line; trends match (more hypotheses -> lower WER, big oracle gap).
Likely cause is a different 50k Common Voice sample (paper subset not identified); not verified.

## LTT (delta = 0.10, 30 trials, gamma = 0, tau = 1.0)
| alpha | valid trials | avg set size | reduction vs 5 | selected WER % | fixed-5 WER % | rel. WER change | success rate (valid) |
|---|---|---|---|---|---|---|---|
| 1.0% | 0 / 30 | - | - | - | - | - | - |
| 1.2% | 17 / 30 | 3.16 | 36.8% | 6.27 | 6.18 | +1.4% | 1.00 |
| 1.4% | 30 / 30 | 2.69 | 46.2% | 6.39 | 6.14 | +4.1% | 1.00 |
| 1.6% | 30 / 30 | 2.27 | 54.5% | 6.56 | 6.14 | +6.8% | 1.00 |
| 2.0% | 30 / 30 | 1.81 | 63.7% | 6.92 | 6.14 | +12.6% | 1.00 |
Paper Table 1 (Common Voice): size 3.29 (-34.2%), WER 8.51 (+2.28%), alpha 1.9%, success 0.92.

## CRC (same 30 trials; expectation control, not per-trial)
| alpha | valid | set size | reduction | rel. WER change | mean test risk % | trials with risk <= alpha |
|---|---|---|---|---|---|---|
| 1.0% | 25 / 30 | 3.05 | 39.1% | +1.7% | 0.988 | 0.68 |
| 1.2% | 30 / 30 | 2.53 | 49.4% | +5.0% | 1.184 | 0.60 |
| 1.6% | 30 / 30 | 1.91 | 61.8% | +11.3% | 1.572 | 0.67 |
Mean test risk lands at alpha (expected for CRC). Paper Table D.1: size 3.1 (-38.0%), +0.5% WER.

## Pareto testing (gamma in {0,.5,1}, tau in {.05,.25,1}, 19 lambdas; frontier on half the calibration split, FST on the other half)
| alpha | valid | set size | reduction | rel. WER change | success rate (valid) |
|---|---|---|---|---|---|
| 1.25% | 9 / 30 | 3.77 | 24.6% | +0.4% | 1.00 |
| 1.4% | 30 / 30 | 3.34 | 33.2% | +1.4% | 1.00 |
| 1.6% | 30 / 30 | 2.77 | 44.7% | +3.2% | 1.00 |
| 2.0% | 30 / 30 | 1.99 | 60.2% | +10.6% | 0.97 |
At comparable reduction Pareto beats LTT (44.7% at +3.2% vs 46.2% at +4.1%), as in the paper
(Table D.2: size 3.18, -36.4%, +2.64% WER, success 0.93).

## Deviations from the paper / caveats (be careful when comparing)
- Dataset: Common Voice only. TED-LIUM-3 and CHiME-4 NOT reproduced: raw audio / likelihood scores are
  not obtainable here (OpenSLR URLs 404; HyPoradise-v0 test files have hypothesis text but no scores).
  Those test files are in data/ but cannot drive the score-based method.
- Common Voice subset: my own random 50k clips from a local Common Voice export; not the paper's exact sample.
- Whisper N-best: custom batched generator (scripts/generate_hypotheses_nbest.py), since stock whisper.decode
  returns one beam. Run at batch size 1 (fastest measured); batch size does not change outputs.
- LLM: Llama-2-7B, LoRA r=16/alpha=32, effective batch 32 (batch 32 x accum 1), lr 1e-4, 5 epochs,
  4-bit NF4 base model + bf16 + gradient checkpointing to fit the 24 GB GPU cap. Paper's quantisation unknown.
- Training was interrupted by the GPU guard twice; resumed from checkpoint-500 (optimizer/scheduler state
  restored). A fraction of steps 500-637 was re-run.
- Inference: beam 5, repetition penalty 1.2, greedy (no sampling), max 72 new tokens; the repo's script
  samples with temperature 0.1.
- Alpha values: chosen by sweeping my measured fixed-size risk range (0.88%-3.17%), not the paper's
  1.38%-3.74% (the range depends on the dataset). Calibration/test = pooled val+test 15k, 40% calibration.
- Success rate is the share of valid trials whose held-out test risk <= alpha; trials where no lambda passes
  are excluded (reported separately as "valid trials").
- GPU limit: a guard kept GPU memory <= 22 GB and the 120 s average utilisation <= 90%.
- A preliminary 8k-sample run (Llama-2-7B, 3 epochs) is in work/cv for reference only.

## TED-LIUM 3 (legacy test set only, 1,155 utterances) - NOT a paper-faithful run
Only the test set was used (no TED-LIUM training). Whisper-base beam-60 hypotheses were generated for all 1,155
segments (data/tedlium3_raw, from kfajdsl/tedlium release3/legacy/test) and the LLM was the Common Voice-trained
Llama-2-7B adapter applied cross-domain. Risk control used gamma=1.0, tau=0.05 (repo TED-LIUM config), delta=0.30
(not the paper's 0.10: with 462 calibration samples nothing is valid at 0.10), 30 trials, 40% calibration.
- Instance-level WER: Whisper top-1 6.15% | LLM set size 1..5 = 7.20, 7.08, 7.01, 6.65, 6.68 | oracle 4.93.
  The cross-domain LLM is WORSE than raw Whisper, and fixed-size WER barely varies with set size.
- LTT: alpha 1.8%/2.0% -> no valid threshold; 2.2% -> 1/30 valid; 2.7% -> 13/30 valid, -29.9% set size, +1.5% WER;
  3.0% -> 25/30 valid, -39.6% set size, +2.3% WER, success 1.00 (of valid trials).
- CRC: works at all alphas but costs more WER (e.g. -61.7% set size, +6.7% WER at alpha 2.4%).
- Pareto: valid in only 2-6 of 30 trials (calibration halves are ~230 samples).
- Paper (TED-LIUM-3, Table 1): -50.1% set size at -0.13% WER, alpha 2.3%, delta 0.10, success 0.94.
  These numbers are NOT comparable: the paper trains on 35,500 TED-LIUM utterances and calibrates/tests on 14,500.
Files: results/ted_legacy_test_risk_control.csv, work/ted_test/risk_control_input.csv.

## Files
results/cv50_ltt_crc.csv, results/cv50_pareto.csv, results/cv50_pareto_trials.csv,
results/ltt_sweep_cv50.txt, work/cv50/risk_control_input.csv (LLM outputs + WERs),
work/cv50/finetuned_lora/final_model (LoRA adapter), work/cv50/hypotheses.csv (Whisper N-best).
