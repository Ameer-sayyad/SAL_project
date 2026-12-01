"""Linguistic error analysis on Common Voice (Common Voice TEST split, 10,000 utterances).
Systems: Whisper top-1, LLM fixed size 1/5, adaptive (LTT lambda=0.85, gamma=0, tau=1), oracle."""
import sys, json, re, collections, numpy as np, pandas as pd, jiwer
sys.path.insert(0, ".")
from nltk.corpus import cmudict
from nltk.stem import PorterStemmer
import nltk
from src.risk_control.scores import AdaptiveScoreNormalizer, select_set_size

OUT = "results/ling"
import os; os.makedirs(OUT, exist_ok=True)
LAM = 0.85
df = pd.read_csv("outputs/commonvoice/risk_control_input.csv")
df = df[df.split.eq("test")].reset_index(drop=True)
hyp = pd.read_csv("outputs/commonvoice/hypotheses.csv")
heldout = set(pd.read_csv("outputs/commonvoice/risk_control_input.csv", usecols=["sample_id","split"]).query("split in ['val','test']").sample_id)
freq = collections.Counter(w for s in hyp[~hyp.sample_id.isin(heldout)].ground_truth for w in str(s).split())
print("train vocab", len(freq), flush=True)

norm = AdaptiveScoreNormalizer(gamma=0.0, tau=1.0, beta=1.25, max_set_size=5)
sc = df[[f"score_{i}" for i in range(1, 6)]].values
df["n_sel"] = [select_set_size(norm(r[~np.isnan(r)]), LAM, 5) for r in sc]
df["pred_adapt"] = [df.at[i, f"llm_pred_setsize_{n}"] for i, n in enumerate(df.n_sel)]
df["pred_top1"] = df.hyp_1
for k in (1, 5):
    df[f"pred_llm{k}"] = df[f"llm_pred_setsize_{k}"]
df = df.fillna({c: "" for c in df.columns if df[c].dtype == object})
SYS = {"Whisper top-1": "pred_top1", "LLM set 1": "pred_llm1", "LLM set 5": "pred_llm5", "Adaptive (LTT)": "pred_adapt"}

cmu = cmudict.dict(); ps = PorterStemmer()
FUNC = set("a an the of to in on at for with by from as and or but if so than that this these those is are was were be been am do does did has have had will would can could should shall may might must not no it its he she they we you i me him her them us my your his their our there here who whom what which when where how why into out up down over about".split())
FILL = {"uh", "um", "er", "ah", "hmm", "oh", "eh"}

def pron(w):
    p = cmu.get(w);  return [re.sub(r"\d", "", x) for x in p[0]] if p else None

def ped(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev, d[j] = d[j], cur
    return d[-1]

def classify_sub(r, h):
    if r.replace(" ", "") == h.replace(" ", ""): return "word boundary (split/merge)"
    pr, ph = pron(r), pron(h)
    if pr and ph and pr == ph: return "homophone"
    sr, sh = ps.stem(r), ps.stem(h)
    if sr == sh or (r.startswith(h) or h.startswith(r)) and min(len(r), len(h)) >= 4 and abs(len(r) - len(h)) <= 3: return "morphology (inflection/derivation)"
    if pr and ph and ped(pr, ph) / max(len(pr), len(ph)) <= 0.4: return "near-homophone / acoustic confusion"
    if freq.get(r, 0) < 5: return "rare word / name / OOV-like"
    if r in FUNC or h in FUNC: return "function word / syntax-context"
    return "other lexical (context/semantic)"

def errors(ref, hy):
    """returns list of (type, ref_word, hyp_word, category)"""
    if not hy.strip(): return [("D", w, "", "deletion: content" if w not in FUNC else "deletion: function word") for w in ref.split()]
    o = jiwer.process_words(ref, hy); R, H = ref.split(), hy.split(); out = []
    for ch in o.alignments[0]:
        if ch.type == "equal": continue
        rs, hs = R[ch.ref_start_idx:ch.ref_end_idx], H[ch.hyp_start_idx:ch.hyp_end_idx]
        if ch.type == "substitute":
            if len(rs) != len(hs) and "".join(rs) == "".join(hs):
                out.append(("S", " ".join(rs), " ".join(hs), "word boundary (split/merge)")); continue
            for k in range(min(len(rs), len(hs))): out.append(("S", rs[k], hs[k], classify_sub(rs[k], hs[k])))
            for w in rs[len(hs):]: out.append(("D", w, "", "deletion: function word" if w in FUNC else "deletion: content"))
            for w in hs[len(rs):]: out.append(("I", "", w, "insertion: disfluency/repeat" if w in FILL else "insertion: function word" if w in FUNC else "insertion: content"))
        elif ch.type == "delete":
            for w in rs: out.append(("D", w, "", "deletion: function word" if w in FUNC else "deletion: content"))
        else:
            for w in hs: out.append(("I", "", w, "insertion: disfluency/repeat" if w in FILL else "insertion: function word" if w in FUNC else "insertion: content"))
    return out

errs = {k: [errors(r, h) for r, h in zip(df.ground_truth, df[c])] for k, c in SYS.items()}
print("aligned", flush=True)

# ---- Table A: corpus-level WER and S/D/I
rows = []
nw = df.ground_truth.str.split().str.len().sum()
for k, c in SYS.items():
    cnt = collections.Counter(e[0] for u in errs[k] for e in u)
    rows.append(dict(system=k, WER=100 * sum(cnt.values()) / nw, Sub=cnt["S"], Del=cnt["D"], Ins=cnt["I"], errors=sum(cnt.values()),
                     inst_WER=100 * df[{"pred_top1": "wer_setsize_1"}.get(c, {"pred_llm1": "wer_setsize_1", "pred_llm5": "wer_setsize_5"}.get(c, "wer_setsize_1"))].mean()))
# instance WER for adaptive / oracle
iw = [df.at[i, f"wer_setsize_{n}"] for i, n in enumerate(df.n_sel)]
rows[3]["inst_WER"] = 100 * np.mean(iw)
rows[0]["inst_WER"] = 100 * np.mean([jiwer.wer(r, h) for r, h in zip(df.ground_truth, df.pred_top1)])
rows.append(dict(system="Oracle (best of 5)", inst_WER=100 * df.wer_oracle.mean()))
A = pd.DataFrame(rows); A.to_csv(f"{OUT}/tableA_wer.csv", index=False); print(A.round(2), flush=True)

# ---- Table B: error taxonomy per system
cats = sorted({e[3] for k in errs for u in errs[k] for e in u})
B = pd.DataFrame({k: collections.Counter(e[3] for u in errs[k] for e in u) for k in SYS}, index=cats).fillna(0).astype(int)
B["Adaptive vs top-1 (%)"] = 100 * (B["Adaptive (LTT)"] - B["Whisper top-1"]) / B["Whisper top-1"].clip(lower=1)
B["LLM5 vs top-1 (%)"] = 100 * (B["LLM set 5"] - B["Whisper top-1"]) / B["Whisper top-1"].clip(lower=1)
B.loc["TOTAL"] = B.sum(); B.loc["TOTAL", "Adaptive vs top-1 (%)"] = 100 * (B.loc["TOTAL", "Adaptive (LTT)"] / B.loc["TOTAL", "Whisper top-1"] - 1)
B.loc["TOTAL", "LLM5 vs top-1 (%)"] = 100 * (B.loc["TOTAL", "LLM set 5"] / B.loc["TOTAL", "Whisper top-1"] - 1)
B.round(1).to_csv(f"{OUT}/tableB_taxonomy.csv"); print(B.round(1), flush=True)

# ---- Table C: ref-word level fix / break of Whisper errors by category (adaptive vs top-1), keyed on (utt, ref word, hyp word)
def keyset(u): return collections.Counter((e[1], e[3]) for e in u if e[0] in "SD")
fixed, broken = collections.Counter(), collections.Counter()
for ut, ua in zip(errs["Whisper top-1"], errs["Adaptive (LTT)"]):
    a, b = keyset(ut), keyset(ua)
    for k, v in (a - b).items(): fixed[k[1]] += v
    for k, v in (b - a).items(): broken[k[1]] += v
C = pd.DataFrame({"fixed by adaptive GER": fixed, "newly introduced": broken}).fillna(0).astype(int)
C["net"] = C["fixed by adaptive GER"] - C["newly introduced"]
C.to_csv(f"{OUT}/tableC_fix_break.csv"); print(C, flush=True)

# ---- Table D: POS-level error rate (content vs closed class) via NLTK tagger
try:
    tags = [nltk.pos_tag(r.split()) for r in df.ground_truth.iloc[:4000]]
    posmap = lambda t: "noun" if t.startswith("NN") else "verb" if t.startswith("VB") else "adjective/adverb" if t[:2] in ("JJ", "RB") else "function (DT/IN/PRP/CC/TO/MD...)" if t[:2] in ("DT", "IN", "PR", "CC", "TO", "MD", "WD", "WP", "EX") else "other"
    tot = collections.Counter(); bad = {k: collections.Counter() for k in SYS}
    for i, tg in enumerate(tags):
        tot_u = [posmap(t) for _, t in tg]; words = [w for w, _ in tg]
        for p in tot_u: tot[p] += 1
        for k in SYS:
            wrong = collections.Counter(e[1] for e in errs[k][i] if e[0] in "SD")
            for w, p in zip(words, tot_u):
                if wrong.get(w, 0) > 0: bad[k][p] += 1; wrong[w] -= 1
    D = pd.DataFrame({k: {p: 100 * bad[k][p] / tot[p] for p in tot} for k in SYS}); D["n_words"] = pd.Series(tot)
    D.round(2).to_csv(f"{OUT}/tableD_pos.csv"); print(D.round(2), flush=True)
except LookupError as ex:
    print("POS tagger unavailable", ex)

# ---- Table E: confidence / set size
df["wer_top1"] = [jiwer.wer(r, h) for r, h in zip(df.ground_truth, df.pred_top1)]
df["wer_llm5"] = df.wer_setsize_5; df["wer_adapt"] = iw
df["top1_err"] = (df.wer_top1 > 0)
df["n_unique_hyp"] = [len({df.at[i, f"hyp_{j}"] for j in range(1, 6)}) for i in range(len(df))]
E = df.groupby("n_sel").agg(utts=("sample_id", "size"), mean_top1_score=("score_1", "mean"), top1_wer=("wer_top1", "mean"),
                            llm1_wer=("wer_setsize_1", "mean"), llm5_wer=("wer_llm5", "mean"), adaptive_wer=("wer_adapt", "mean"),
                            oracle_wer=("wer_oracle", "mean"), unique_hyps=("n_unique_hyp", "mean"), top1_err_rate=("top1_err", "mean"))
E.loc[:, ["top1_wer", "llm1_wer", "llm5_wer", "adaptive_wer", "oracle_wer"]] *= 100; E["top1_err_rate"] *= 100
E.round(3).to_csv(f"{OUT}/tableE_setsize.csv"); print(E.round(3), flush=True)
# utterances where more hypotheses help / hurt
d = df.wer_setsize_5 - df.wer_setsize_1
F = pd.DataFrame({"outcome": ["5 hyps better than 1", "equal", "5 hyps worse than 1"], "utterances": [(d < -1e-9).sum(), (d.abs() <= 1e-9).sum(), (d > 1e-9).sum()]})
F["share_%"] = 100 * F.utterances / len(df)
F.round(2).to_csv(f"{OUT}/tableF_helps.csv"); print(F, flush=True)
oc = (df.wer_oracle < df.wer_setsize_1 - 1e-9); print("oracle<LLM1 share", oc.mean(), flush=True)
# correlation of top-1 score with error
from scipy.stats import spearmanr
print("spearman(score_1, top1 wer)", spearmanr(df.score_1, df.wer_top1), flush=True)
q = pd.qcut(df.score_1, 5, labels=False, duplicates="drop")
G = df.groupby(q).agg(mean_score=("score_1", "mean"), top1_wer=("wer_top1", "mean"), llm5_wer=("wer_llm5", "mean"), adapt_wer=("wer_adapt", "mean"), mean_set=("n_sel", "mean"))
G[["top1_wer", "llm5_wer", "adapt_wer"]] *= 100; G.round(3).to_csv(f"{OUT}/tableG_confidence_quintile.csv"); print(G.round(3), flush=True)

# ---- error-type vs chosen set size (Whisper top-1 errors)
rowsH = collections.defaultdict(collections.Counter)
for i, u in enumerate(errs["Whisper top-1"]):
    for e in u: rowsH[df.n_sel[i]][e[3]] += 1
H = pd.DataFrame(rowsH).fillna(0).astype(int).sort_index(axis=1)
Hn = (H / H.sum() * 100).round(1); Hn.to_csv(f"{OUT}/tableH_errtype_by_setsize.csv"); print(Hn, flush=True)

# ---- Case studies
def pick(mask, k, key=None):
    sub = df[mask]
    if key is not None: sub = sub.assign(_k=key[mask]).sort_values("_k")
    return sub.head(k)
cases = {}
def rec(r):
    return dict(id=r.sample_id, ref=r.ground_truth, n=int(r.n_sel), nbest=[(r[f"hyp_{j}"], round(float(r[f"score_{j}"]), 3)) for j in range(1, 6)],
                llm1=r.pred_llm1, llm5=r.pred_llm5, adaptive=r.pred_adapt, wer_top1=round(r.wer_top1, 3), wer_adapt=round(r.wer_adapt, 3))
rng = np.random.RandomState(0)
m1 = (df.wer_top1 > 0) & (df.wer_adapt == 0) & (df.n_sel >= 3)
cases["recovered (n>=3)"] = [rec(r) for _, r in df[m1].sample(min(40, m1.sum()), random_state=0).iterrows()]
m2 = (df.wer_top1 > 0) & (df.wer_adapt == 0) & (df.n_sel == 1)
cases["recovered with n=1 (LLM alone)"] = [rec(r) for _, r in df[m2].sample(min(25, m2.sum()), random_state=0).iterrows()]
m3 = (df.wer_top1 == 0) & (df.wer_adapt > 0)
cases["broken by GER"] = [rec(r) for _, r in df[m3].sample(min(40, m3.sum()), random_state=0).iterrows()]
m4 = (df.wer_top1 > 0) & (df.wer_oracle == df.wer_top1) & (df.wer_adapt >= df.wer_top1) & (df.n_sel >= 4)
cases["extra hypotheses redundant (no gain)"] = [rec(r) for _, r in df[m4].sample(min(25, m4.sum()), random_state=0).iterrows()]
m5 = (df.n_sel == 1) & (df.wer_oracle < df.wer_adapt)
cases["missed: n=1 but oracle better"] = [rec(r) for _, r in df[m5].sample(min(25, m5.sum()), random_state=0).iterrows()]
json.dump(cases, open(f"{OUT}/cases.json", "w"), indent=1)
print({k: len(v) for k, v in cases.items()}, "group sizes", m1.sum(), m2.sum(), m3.sum(), m4.sum(), m5.sum(), flush=True)

# example errors per category (Whisper top-1 vs adaptive)
ex = collections.defaultdict(collections.Counter)
for u in errs["Whisper top-1"]:
    for e in u:
        if e[0] == "S": ex[e[3]][(e[1], e[2])] += 1
json.dump({c: [(f"{a} -> {b}", n) for (a, b), n in v.most_common(12)] for c, v in ex.items()}, open(f"{OUT}/top_confusions.json", "w"), indent=1)
df[["sample_id", "n_sel", "wer_top1", "wer_adapt", "wer_llm5", "wer_oracle", "score_1"]].to_csv(f"{OUT}/per_utt.csv", index=False)
print("LING_DONE")
