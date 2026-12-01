#!/bin/bash
# Sweep LTT alpha values on the Common Voice outputs. Run from the repo root: bash tools/run_ltt_sweep.sh
cd "$(dirname "$0")/.."
mkdir -p tmp_cfg
for a in 0.0100 0.0120 0.0140 0.0160 0.0180 0.0200 0.0240 0.0280; do
  sed "s/^alpha_range:.*/alpha_range: [$a, 0.04]/; s/^delta:.*/delta: 0.10/; s/^n_trials:.*/n_trials: 30/" configs/commonvoice.yaml > tmp_cfg/cfg_ltt_$a.yaml
  echo "=== alpha=$a" >> results/ltt_sweep_cv50.txt
  python scripts/run_risk_control.py --config tmp_cfg/cfg_ltt_$a.yaml --output_dir outputs/commonvoice --method ltt 2>&1 | tr '\r' '\n' | grep -v "LTT trials" >> results/ltt_sweep_cv50.txt
done
