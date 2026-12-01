#!/usr/bin/env python3
"""
Stage 1 (batched, true N-best): Whisper beam search returning ALL finished beam candidates.

The stock openai-whisper decode() only returns the single best beam, so the
original generate_hypotheses.py yields 1 hypothesis. Here we wrap the sequence ranker to
capture every finished candidate (up to beam_width), then dedupe by normalized text and keep top-5.
Score = length-normalised log-likelihood (sum_logprob / n_tokens), as in whisper's default ranker.
Audio is decoded with librosa (no ffmpeg needed). Resumable via partial CSV.
"""
import argparse, os, re, sys, yaml, time
import numpy as np, pandas as pd, torch, librosa, whisper
from concurrent.futures import ThreadPoolExecutor
from whisper.decoding import MaximumLikelihoodRanker
from whisper.normalizers import EnglishTextNormalizer
from num2words import num2words
from tqdm import tqdm

_norm = EnglishTextNormalizer()
def normalize_text(t):
    try:
        out = _norm(str(t))
        out = re.sub(r"[-+]?\d*\.?\d+|\d+%?", lambda m: num2words(m.group()), out).replace("%", " percent")
    except Exception:
        out = _norm(str(t))
    return out if len(out) > 0 else "<UNK>"

CAPTURE = []
class CapturingRanker(MaximumLikelihoodRanker):
    def rank(self, tokens, sum_logprobs):
        CAPTURE.clear()
        for toks, lps in zip(tokens, sum_logprobs):
            CAPTURE.append([(t.tolist() if torch.is_tensor(t) else list(t), float(l)) for t, l in zip(toks, lps)])
        return super().rank(tokens, sum_logprobs)
whisper.decoding.MaximumLikelihoodRanker = CapturingRanker

# Batched beam search fix: run() slices audio_features[::n_group], so features must be pre-repeated.
_orig_gaf = whisper.decoding.DecodingTask._get_audio_features
def _gaf(self, mel):
    return _orig_gaf(self, mel).repeat_interleave(self.n_group, dim=0)
whisper.decoding.DecodingTask._get_audio_features = _gaf
_orig_dl = whisper.decoding.DecodingTask._detect_language
def _dl(self, audio_features, tokens):
    langs, probs = _orig_dl(self, audio_features[:: self.n_group], tokens[:: self.n_group] if tokens.shape[0] == audio_features.shape[0] else tokens)
    return langs, probs
whisper.decoding.DecodingTask._detect_language = _dl

def load(p):
    try:
        a, _ = librosa.load(p, sr=16000, mono=True)
        return a.astype(np.float32)
    except Exception:
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--output_dir", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    beam = int(cfg.get("beam_width", 60))
    model = whisper.load_model(cfg.get("whisper_model", "base"), device="cuda")
    tok = whisper.tokenizer.get_tokenizer(model.is_multilingual, language="en", task="transcribe")
    man = pd.read_csv(a.manifest)
    os.makedirs(a.output_dir, exist_ok=True)
    part = os.path.join(a.output_dir, "hypotheses_partial.csv")
    done = set(pd.read_csv(part)["sample_id"].astype(str)) if os.path.exists(part) else set()
    man = man[~man["sample_id"].astype(str).isin(done)].reset_index(drop=True)
    print(f"{len(done)} done, {len(man)} remaining", flush=True)
    opts = whisper.DecodingOptions(language="en", beam_size=beam, fp16=True, without_timestamps=True)
    ex = ThreadPoolExecutor(8)
    B = a.batch_size
    batches = [man.iloc[i:i+B] for i in range(0, len(man), B)]
    fut = ex.submit(lambda b: list(map(load, b["audio_path"])), batches[0]) if batches else None
    buf = []; t0 = time.time()
    for bi, b in enumerate(tqdm(batches)):
        auds = fut.result()
        if bi + 1 < len(batches):
            fut = ex.submit(lambda bb: list(map(load, bb["audio_path"])), batches[bi+1])
        keep = [i for i, x in enumerate(auds) if x is not None and len(x) > 0]
        if not keep: continue
        mel = torch.stack([whisper.log_mel_spectrogram(whisper.pad_or_trim(torch.from_numpy(auds[i]))) for i in keep]).cuda().half()
        with torch.no_grad():
            whisper.decode(model, mel, opts)
        for j, i in enumerate(keep):
            cands = []
            for toks, lp in CAPTURE[j]:
                toks = [t for t in toks if t < tok.eot]
                n = max(len(toks), 1)
                cands.append((normalize_text(tok.decode(toks)), lp / n))
            cands.sort(key=lambda x: -x[1])
            seen, hy, sc = set(), [], []
            for t, s in cands:
                if t in seen: continue
                seen.add(t); hy.append(t); sc.append(s)
            hy = (hy + [""]*5)[:5]; sc = (sc + [float("nan")]*5)[:5]
            r = b.iloc[i]
            row = {"sample_id": r["sample_id"], "ground_truth": normalize_text(r["ground_truth"])}
            for k in range(5): row[f"hyp_{k+1}"] = hy[k]; row[f"score_{k+1}"] = sc[k]
            buf.append(row)
        if len(buf) >= 400 or bi == len(batches) - 1:
            pd.DataFrame(buf).to_csv(part, mode="a", header=not os.path.exists(part), index=False); buf = []
    df = pd.read_csv(part)
    df.to_csv(os.path.join(a.output_dir, "hypotheses.csv"), index=False)
    n_unique = (df["hyp_5"].fillna("") != "").mean()
    print(f"Wrote {len(df)} rows; frac with 5 unique hyps = {n_unique:.3f}; time {time.time()-t0:.0f}s")
if __name__ == "__main__":
    main()
