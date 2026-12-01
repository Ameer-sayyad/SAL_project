#!/usr/bin/env python3
"""
Stage 3b (batched): LLM inference on val/test for set sizes 1-5 -> risk_control_input.csv.
Same post-processing/WER as run_llm_inference.py, but left-padded batched beam-search generation,
4-bit base + LoRA adapter, and a per-row stop on the literal '<EOS>' training target. Resumable per split/size.
"""
import argparse, os, sys, yaml, pandas as pd, numpy as np, torch, evaluate
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_llm_inference import extract_first_sentence, remove_prompt, clean_prediction, instance_wer, validate_risk_control_output

class StopEOS(StoppingCriteria):
    def __init__(s, tok, plen): s.tok, s.plen = tok, plen
    def __call__(s, ids, scores, **kw):
        tails = s.tok.batch_decode(ids[:, -8:], skip_special_tokens=True)
        return torch.tensor(["<EOS" in t or "\n" in t for t in tails], device=ids.device)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--output_dir", required=True)
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_beams", type=int, default=5)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); base = cfg["llm_model"]
    tok = AutoTokenizer.from_pretrained(a.checkpoint, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, a.checkpoint).eval()
    wer = evaluate.load("wer")
    cache = os.path.join(a.output_dir, "inference_cache"); os.makedirs(cache, exist_ok=True)
    out = []
    for split in ["val", "test"]:
        df = pd.read_csv(os.path.join(a.output_dir, "llm_dataset", f"{split}.csv"))
        for k in range(1, 6):
            cp = os.path.join(cache, f"{split}_{k}.csv")
            if os.path.exists(cp): continue
            prompts = df[f"prompt_setsize_{k}"].tolist(); order = np.argsort([len(p) for p in prompts]); preds = [None]*len(prompts)
            part = cp + ".partial.json"
            if os.path.exists(part):
                import json; preds = json.load(open(part)); print(f"resumed {sum(x is not None for x in preds)} preds for {split} k={k}", flush=True)
            for bi, i in enumerate(tqdm(range(0, len(order), a.batch_size), desc=f"{split} k={k}")):
                idx = order[i:i+a.batch_size]
                if all(preds[j] is not None for j in idx): continue
                ps = [prompts[j] for j in idx]
                enc = tok(ps, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
                import time; _t0 = time.time()
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=72, num_beams=a.num_beams, do_sample=False, repetition_penalty=1.2,
                                       early_stopping=True, stopping_criteria=StoppingCriteriaList([StopEOS(tok, enc.input_ids.shape[1])]), pad_token_id=tok.pad_token_id)
                import time; time.sleep(float(os.environ.get("THROTTLE_RATIO", "0")) * (time.time() - _t0))
                for j, seq in zip(idx, g):
                    txt = tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True)
                    preds[j] = clean_prediction(extract_first_sentence(txt.strip()))
                del g, enc; torch.cuda.empty_cache()
                if bi % 40 == 0:
                    import json; json.dump(preds, open(part, "w"))
            pd.DataFrame({"pred": preds}).to_csv(cp, index=False)
        rows = []
        for r_i, r in df.iterrows():
            row = {"sample_id": r["sample_id"], "ground_truth": r["ground_truth"], "split": split}
            ws = []
            for k in range(1, 6):
                p = str(pd.read_csv(os.path.join(cache, f"{split}_{k}.csv"), keep_default_na=False)["pred"].iloc[r_i])
                w = instance_wer(p, r["ground_truth"], wer); ws.append(w)
                row[f"llm_pred_setsize_{k}"] = p; row[f"wer_setsize_{k}"] = w
                row[f"hyp_{k}"] = r[f"hyp_{k}"]; row[f"score_{k}"] = r[f"score_{k}"]
            row["wer_oracle"] = min(ws); rows.append(row)
        out += rows
    res = pd.DataFrame(out); validate_risk_control_output(res)
    res.to_csv(os.path.join(a.output_dir, "risk_control_input.csv"), index=False); print("Wrote", len(res))
if __name__ == "__main__":
    main()
