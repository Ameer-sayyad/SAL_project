# Build llm_dataset/{val,test}.csv (Contract 2) from the TED-LIUM-3 legacy test hypotheses (all 1,155 samples are
# inference-only; no train split). Risk control pools val+test, so the 155/1000 split is only bookkeeping.
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from prepare_llm_dataset import PROMPT_TEMPLATE, normalize_for_prompt, build_hypotheses_block
out = "outputs/ted_legacy_test"
df = pd.read_csv(f"{out}/hypotheses.csv")
idx = np.arange(len(df)); np.random.default_rng(42).shuffle(idx)
parts = {"val": df.iloc[idx[:155]].copy(), "test": df.iloc[idx[155:]].copy()}
os.makedirs(f"{out}/llm_dataset", exist_ok=True)
for name, p in parts.items():
    hy = lambda r: [normalize_for_prompt(r.get(f"hyp_{i}", "")) for i in range(1, 6)]
    for k in range(1, 6):
        p[f"prompt_setsize_{k}"] = p.apply(lambda r, kk=k: PROMPT_TEMPLATE.format(hyps_block=build_hypotheses_block(hy(r), max_k=kk)), axis=1)
    p["split"] = name; p.to_csv(f"{out}/llm_dataset/{name}.csv", index=False)
    print(name, len(p))
print("unique-hyp stats:", (df[[f'hyp_{i}' for i in range(1,6)]].fillna('').ne('').sum(axis=1)).value_counts().sort_index().to_dict())
