import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
from src.risk_control.scores import AdaptiveScoreNormalizer, select_set_size
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether

R = "results"; L = f"{R}/ling"; FIG = f"{L}/fig"
import os; os.makedirs(FIG, exist_ok=True)
rd = lambda f, **k: pd.read_csv(f"{L}/{f}", **k)
A, B, C, D, E, G, H, F = rd("tableA_wer.csv"), rd("tableB_taxonomy.csv", index_col=0), rd("tableC_fix_break.csv", index_col=0), rd("tableD_pos.csv", index_col=0), rd("tableE_setsize.csv", index_col=0), rd("tableG_confidence_quintile.csv", index_col=0), rd("tableH_errtype_by_setsize.csv", index_col=0), rd("tableF_helps.csv", index_col=0)
cases = json.load(open(f"{L}/cases.json")); conf = json.load(open(f"{L}/top_confusions.json"))
ltt_crc = pd.read_csv(f"{R}/cv50_ltt_crc.csv"); par = pd.read_csv(f"{R}/cv50_pareto.csv"); ted = pd.read_csv(f"{R}/ted_legacy_test_risk_control.csv")
raw = pd.read_csv("outputs/commonvoice/risk_control_input.csv"); raw = raw[raw.split.eq("test")].reset_index(drop=True)
pu = pd.read_csv(f"{L}/per_utt.csv"); N = len(pu)

# ---------- lambda sweep (gamma=0, tau=1)
norm = AdaptiveScoreNormalizer(gamma=0.0, tau=1.0, beta=1.25, max_set_size=5)
S = [norm(r[~np.isnan(r)]) for r in raw[[f"score_{i}" for i in range(1, 6)]].values]
W = raw[[f"wer_setsize_{i}" for i in range(1, 6)]].values; best = raw.wer_oracle.values
lam_rows = []
for lam in [0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
    n = np.array([select_set_size(s, lam, 5) for s in S]); w = W[np.arange(N), n - 1]
    lam_rows.append(dict(lam=lam, size=n.mean(), red=100 * (1 - n.mean() / 5), wer=100 * w.mean(), risk=100 * np.clip(w - best, None, 1.25).mean()))
LAM = pd.DataFrame(lam_rows); LAM.to_csv(f"{L}/tableI_lambda_sweep.csv", index=False)
fixed = [dict(lam="fixed 1", size=1, wer=100 * W[:, 0].mean()), dict(lam="fixed 5", size=5, wer=100 * W[:, 4].mean())]

# ---------- extra statistics for case-study text
n_sel = pu.n_sel.values
exact_rank = []
for i, r in raw.iterrows():
    k = [j for j in range(1, 6) if r[f"hyp_{j}"] == r.ground_truth]
    exact_rank.append(k[0] if k else 0)
raw["exact_rank"] = exact_rank
rec = (pu.wer_top1 > 0) & (pu.wer_adapt == 0)
in_nbest = (raw.exact_rank > 0)[rec].mean(); composed = 1 - in_nbest
rec_hi = rec & (pu.n_sel >= 3); in_hi = (raw.exact_rank > 0)[rec_hi].mean()
brk = (pu.wer_top1 == 0) & (pu.wer_adapt > 0)
imp = (pu.wer_adapt < pu.wer_top1 - 1e-9).sum(); same = ((pu.wer_adapt - pu.wer_top1).abs() <= 1e-9).sum(); wors = (pu.wer_adapt > pu.wer_top1 + 1e-9).sum()
orc_has = (raw.exact_rank > 0).mean()
print("recovered", rec.sum(), "exact in nbest", in_nbest, "hi", in_hi, "broken", brk.sum(), "imp/same/worse", imp, same, wors, "ref in nbest", orc_has, flush=True)

from scipy.stats import spearmanr
SP = spearmanr(raw.score_1, pu.wer_top1)[0]
# ---------- figures
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
col = {"Whisper top-1": "#9aa5b1", "LLM set 5": "#2a6f97", "Adaptive (LTT)": "#e07a1f"}
cats = [c for c in B.index if c != "TOTAL"]; order = B.loc[cats, "Whisper top-1"].sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(7.2, 3.6)); x = np.arange(len(order)); w = 0.27
for i, k in enumerate(col):
    ax.bar(x + (i - 1) * w, B.loc[order, k], w, label=k, color=col[k])
ax.set_xticks(x); ax.set_xticklabels([o.replace(" / ", "/\n").replace(" (", "\n(") for o in order], fontsize=6, rotation=35, ha="right"); ax.set_ylabel("error count (15,000 utts)"); ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/taxonomy.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7.2, 3.0)); o2 = C["net"].sort_values().index; y = np.arange(len(o2))
ax.barh(y + .2, C.loc[o2, "fixed by adaptive GER"], .4, color="#2a9d8f", label="Whisper errors fixed"); ax.barh(y - .2, C.loc[o2, "newly introduced"], .4, color="#c0392b", label="new errors introduced")
ax.set_yticks(y); ax.set_yticklabels(o2, fontsize=7); ax.legend(frameon=False); ax.set_xlabel("word errors (adaptive GER vs Whisper top-1)")
plt.tight_layout(); plt.savefig(f"{FIG}/fixbreak.png", dpi=200); plt.close()

fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
axs[0].bar(E.index, E.utts, color="#2a6f97"); axs[0].set_xlabel("hypotheses retained by adaptive rule (n)"); axs[0].set_ylabel("utterances"); axs[0].set_title("Set-size distribution (lambda=0.85)")
for lab, c, cl in [("Whisper top-1", "top1_wer", "#9aa5b1"), ("LLM set 1", "llm1_wer", "#6c8ead"), ("Adaptive", "adaptive_wer", "#e07a1f"), ("LLM set 5", "llm5_wer", "#2a6f97"), ("Oracle", "oracle_wer", "#2a9d8f")]:
    axs[1].plot(E.index, E[c], marker="o", label=lab, color=cl)
axs[1].set_yscale("log"); axs[1].set_xlabel("chosen n"); axs[1].set_ylabel("mean WER % (log)"); axs[1].legend(frameon=False, fontsize=6); axs[1].set_title("WER by chosen set size")
plt.tight_layout(); plt.savefig(f"{FIG}/setsize.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7.2, 2.9)); xs = np.arange(len(G)); w = .27
for i, (k, c) in enumerate([("Whisper top-1", "top1_wer"), ("LLM set 5", "llm5_wer"), ("Adaptive (LTT)", "adapt_wer")]):
    ax.bar(xs + (i - 1) * w, G[c], w, color=col[k], label=k)
ax.set_xticks(xs); ax.set_xticklabels([f"Q{i+1}\n(score {m:.2f})" for i, m in enumerate(G.mean_score)]); ax.set_ylabel("mean WER %"); ax.set_xlabel("quintile of Whisper top-1 confidence (Q1 = least confident)")
ax.legend(frameon=False); plt.tight_layout(); plt.savefig(f"{FIG}/quintile.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7.2, 3.0))
ax.plot(LAM["size"], LAM["wer"], "o-", color="#e07a1f", label="adaptive, lambda sweep")
for _, r in LAM.iterrows(): ax.annotate(f"{r.lam:g}", (r["size"], r.wer), fontsize=6, xytext=(3, 3), textcoords="offset points")
lt = ltt_crc[(ltt_crc.method == "LTT") & (ltt_crc.valid_trials == 30)]; ax.plot(lt.avg_set_size, lt.selected_wer_pct, "s", color="#2a6f97", label="LTT (valid in 30/30 trials)")
cr = ltt_crc[(ltt_crc.method == "CRC") & (ltt_crc.valid_trials >= 25)]; ax.plot(cr.avg_set_size, cr.selected_wer_pct, "^", color="#c0392b", label="CRC")
pa = par[par.valid_trials == 30]; ax.plot(pa.avg_set_size, pa.selected_wer_pct, "d", color="#2a9d8f", label="Pareto testing")
ax.scatter([1, 5], [f["wer"] for f in fixed], marker="x", color="k", label="fixed size 1 / 5"); ax.set_xlabel("average number of hypotheses"); ax.set_ylabel("instance WER %"); ax.legend(frameon=False, fontsize=6)
plt.tight_layout(); plt.savefig(f"{FIG}/tradeoff.png", dpi=200); plt.close()

# ---------- PDF
ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=9, leading=12.2, spaceAfter=5)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=14, textColor=colors.HexColor("#1f4e79"), spaceBefore=10, spaceAfter=5)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=10.5, textColor=colors.HexColor("#1f4e79"), spaceBefore=7, spaceAfter=3)
cell = ParagraphStyle("c", parent=base, fontSize=7.2, leading=8.8, spaceAfter=0)
cellb = ParagraphStyle("cb", parent=cell, fontName="Helvetica-Bold")
cap = ParagraphStyle("cap", parent=base, fontSize=7.8, leading=9.5, textColor=colors.HexColor("#444444"), spaceAfter=7)
P = lambda t, s=base: Paragraph(t, s)
bul = lambda items: [Paragraph("&bull; " + t, ParagraphStyle("bl", parent=base, leftIndent=12, firstLineIndent=-8, spaceAfter=2.5)) for t in items]

def tbl(rows, widths=None, head=1, zebra=True):
    data = [[Paragraph(str(c), cellb if i < head else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=head)
    st = [("BACKGROUND", (0, 0), (-1, head - 1), colors.HexColor("#d9e6f2")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#9aa5b1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]
    if zebra:
        for i in range(head, len(rows)):
            if (i - head) % 2: st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f4f7fa")))
    t.setStyle(TableStyle(st)); return t

f1 = lambda v: f"{v:.1f}"; f2 = lambda v: f"{v:.2f}"
story = []
story += [P("Confident and Adaptive Generative Speech Recognition via Risk Control", ParagraphStyle("t", parent=ss["Title"], fontSize=17, leading=21)),
          P("<b>Replication, quantitative results and linguistic error analysis</b>", ParagraphStyle("s", parent=base, alignment=1, fontSize=10.5)),
          P("Ameer Sayyad (2026701040) &nbsp;|&nbsp; Abhay R (2025201048) &nbsp;|&nbsp; Project SAL. Paper: Damri &amp; Laufer-Goldshtein, ICLR 2026.", ParagraphStyle("a", parent=base, alignment=1, fontSize=8.5)),
          Spacer(1, 6)]

# 1 summary
story += [P("1. Summary", h1)]
tot_red = B.loc["TOTAL", "Adaptive vs top-1 (%)"]
story += bul([
    f"We ran the full pipeline on <b>Common Voice at the paper's scale</b> (50,000 clips; 35k train / 5k val / 10k test): Whisper-base beam-60 N-best, Llama-2-7B + LoRA error correction, then Learn-then-Test (LTT), Conformal Risk Control (CRC) and Pareto Testing. All linguistic analyses use the {N:,}-utterance <b>test split</b>, which the LLM never saw in training. Risk-control calibration (Section 3.2) pools val + test (15,000 utterances) with random calibration/test splits, as in the paper's protocol.",
    f"<b>Quantitative.</b> Whisper top-1 corpus WER is {A.WER[0]:.2f}%. Fixed-size GER improves it monotonically with the number of hypotheses (set size 1: {A.WER[1]:.2f}%, set size 5: {A.WER[2]:.2f}%). The adaptive rule (LTT, lambda = 0.85) reaches {A.WER[3]:.2f}% with <b>{LAM.loc[LAM.lam==0.85,'size'].iloc[0]:.2f}</b> hypotheses on average instead of 5 (<b>{LAM.loc[LAM.lam==0.85,'red'].iloc[0]:.0f}% fewer</b>). LTT gives 36.8% to 63.7% smaller sets at +1.4% to +12.6% relative WER, with all valid trials meeting the risk bound.",
    f"<b>Linguistic.</b> Adaptive GER removes {-tot_red:.1f}% of Whisper's word errors. The largest relative reductions are in near-homophone/acoustic confusions ({B.loc['near-homophone / acoustic confusion','Adaptive vs top-1 (%)']:.0f}%), content-word insertions ({B.loc['insertion: content','Adaptive vs top-1 (%)']:.0f}%) and exact homophones ({B.loc['homophone','Adaptive vs top-1 (%)']:.0f}%). The largest absolute gain is in rare words and names ({int(B.loc['rare word / name / OOV-like','Whisper top-1']-B.loc['rare word / name / OOV-like','Adaptive (LTT)'])} fewer errors). <b>Content-word deletions are the one category that does not improve</b> (+{B.loc['deletion: content','Adaptive vs top-1 (%)']:.1f}%): the LLM sometimes drops content words.",
    f"<b>Confidence.</b> Whisper's top-1 score is strongly related to error (Spearman rho = {SP:.2f}). The adaptive rule keeps one hypothesis for {E.utts.iloc[0]/N*100:.0f}% of utterances (Whisper top-1 WER {E.top1_wer.iloc[0]:.1f}%) and all five for {E.utts.iloc[-1]/N*100:.0f}% (WER {E.top1_wer.iloc[-1]:.1f}%). Extra hypotheses help {F['share_%'].iloc[0]:.1f}% of utterances, change nothing for {F['share_%'].iloc[1]:.1f}% and hurt {F['share_%'].iloc[2]:.1f}% (fixed set 5 vs set 1).",
    "<b>Caveats.</b> The error taxonomy is automatic and heuristic (Section 4.1). TED-LIUM-3 was only evaluated on its 1,155-utterance test set with a Common Voice-trained LLM, so it is <b>not</b> a replication of the paper's TED-LIUM numbers; CHiME-4 could not be reproduced (Section 8).",
])

# 2 setup
story += [P("2. What was run (reproducibility summary)", h1)]
story.append(tbl([["Stage", "Setting"],
    ["ASR", "Whisper-base, beam size 60; top-5 unique hypotheses with length-normalised log-likelihood scores (custom N-best generator, batch size 1)."],
    ["Data (Common Voice)", "Own random 50,000-clip sample of a local Common Voice export (paper's exact subset unknown). Split 70/10/20 = 35k train / 5k val / 10k test. Linguistic analysis set: the 10,000-utterance test split."],
    ["LLM", "Llama-2-7B, LoRA r=16, alpha=32, 5 epochs, lr 1e-4, effective batch 32; 4-bit NF4 base + bf16 to fit a 24 GB GPU. Inference: beam 5, repetition penalty 1.2, greedy (no sampling)."],
    ["Adaptive rule", "n = min{ j : sum_{i<=j} s_i >= lambda }, s = softmax(phi_gamma(c)/tau). Common Voice: gamma = 0, tau = 1.0. Loss = WER(selected) - min_j WER(top-j), clipped at B = 1.25."],
    ["Risk control", "LTT (Hoeffding-Bentkus p-values, fixed-sequence testing, delta = 0.10), CRC, Pareto Testing; 30 random calibration/test trials, 40% calibration."],
    ["GPU limit", "Kept below 90% utilisation / 22 GB by a monitoring guard; batch sizes tuned accordingly (samples and procedure unchanged)."]],
    [3.4 * cm, 13.6 * cm]))

# 3 quantitative
story += [P("3. Quantitative results", h1), P("3.1 Baseline, fixed-size GER and oracle", h2)]
rows = [["System", "Corpus WER %", "Mean instance WER %", "Substitutions", "Deletions", "Insertions"]]
for i, r in A.iterrows():
    rows.append([r.system, "-" if pd.isna(r.WER) else f2(r.WER), f2(r.inst_WER), "-" if pd.isna(r.Sub) else int(r.Sub), "-" if pd.isna(r.Del) else int(r.Del), "-" if pd.isna(r.Ins) else int(r.Ins)])
rows.insert(3, ["Fixed LLM set 2 / 3 / 4", "-", " / ".join(f"{100*W[:,k].mean():.2f}" for k in (1,2,3)), "-", "-", "-"])
story += [tbl(rows, [4.2 * cm, 2.4 * cm, 3.3 * cm, 2.6 * cm, 2.3 * cm, 2.3 * cm]),
          P("Table 1. Common Voice test split (10,000 utterances). Corpus WER = total errors / total reference words; instance WER = per-utterance WER averaged over utterances (the quantity used by the paper's risk). The oracle picks the best output among the five fixed-size LLM outputs per utterance. The adaptive row uses LTT lambda = 0.85 (the threshold LTT selected for alpha = 1.6%).", cap),
          P(f"<b>Comparison with the paper's Common Voice numbers</b> (paper: baseline 12.44, GER 8.32, oracle 6.96 % WER). Absolute WERs here are lower on every line, so we do not claim to match them; the likely cause is a different 50k Common Voice sample (not verified). The qualitative trends match: more hypotheses lower WER monotonically and a large oracle gap remains ({A.inst_WER[2]:.2f}% at 5 hypotheses vs {A.inst_WER[4]:.2f}% oracle, instance WER).")]
story += [P("3.2 Risk-controlled adaptive selection", h2)]
rows = [["Method", "alpha %", "valid trials", "avg set size", "size reduction %", "selected WER %", "fixed-5 WER %", "rel. WER change %", "success rate*"]]
for _, r in ltt_crc.iterrows():
    if r.valid_trials == 0:
        rows.append([r.method, f"{100*r.alpha:.1f}", "0/30", "-", "-", "-", "-", "-", "-"]); continue
    rows.append([r.method, f"{100*r.alpha:.1f}", f"{int(r.valid_trials)}/30", f2(r.avg_set_size), f1(r.size_reduction_pct), f2(r.selected_wer_pct), f2(r.fixed5_wer_pct), f"{r.rel_wer_change_pct:+.1f}", f2(r.success_rate_valid)])
for _, r in par.iterrows():
    rows.append(["Pareto", f"{100*r.alpha:.2f}", f"{int(r.valid_trials)}/30", f2(r.avg_set_size), f1(r.size_reduction_pct), f2(r.selected_wer_pct), f2(r.fixed5_wer_pct), f"{r.rel_wer_change_pct:+.1f}", f2(r.success_rate_valid)])
story += [tbl(rows, [1.5 * cm, 1.3 * cm, 1.7 * cm, 1.8 * cm, 2.1 * cm, 2.0 * cm, 2.0 * cm, 2.3 * cm, 2.2 * cm]),
          P("Table 2. Common Voice, delta = 0.10, 30 trials. *Success rate = share of valid trials whose held-out test risk is at most alpha. For CRC (an expectation guarantee, not per-trial) the mean test risk lands at alpha by design, so its per-trial success rate is lower (0.60 to 0.68 at alpha 1.0 to 1.6%, see results/cv50_ltt_crc.csv). A trial is invalid when no lambda passes the test; invalid trials are excluded from the averages and reported separately.", cap)]
story += [P("<b>Paper reference points (Common Voice).</b> LTT: set size 3.29 (-34.2%), WER +2.28%, alpha 1.9%, success 0.92. CRC: size 3.1 (-38.0%), +0.5% WER. Pareto: size 3.18 (-36.4%), +2.64% WER, success 0.93. Ours: LTT at alpha 1.2% gives -36.8% size at +1.4% WER (17/30 valid trials); Pareto at alpha 1.6% gives -44.7% at +3.2% WER; CRC at alpha 1.0% gives -39.1% at +1.7% WER. So the relative results (about a third fewer hypotheses for about +1 to +3% relative WER) are in line with the paper for LTT and Pareto, and CRC costs somewhat more WER than the paper reports.")]
story += [Image(f"{FIG}/tradeoff.png", 16.5 * cm, 6.9 * cm), P("Figure 1. Quality-efficiency trade-off on the 10,000 test-split utterances. The orange curve is the raw lambda sweep (no calibration); the markers are the risk-controlled methods (averages over trials).", cap)]

# TED
story += [P("3.3 TED-LIUM 3 (test set only; not a paper-faithful run)", h2)]
tr = [["Method", "alpha %", "valid trials", "avg set size", "size reduction %", "selected WER %", "fixed-5 WER %", "rel. WER change %", "success rate*"]]
for _, r in ted.iterrows():
    if pd.isna(r.avg_set_size): tr.append([r.method, f"{100*r.alpha:.1f}", f"{int(r.valid_trials)}/30", "-", "-", "-", "-", "-", "-"]); continue
    tr.append([r.method, f"{100*r.alpha:.1f}", f"{int(r.valid_trials)}/30", f2(r.avg_set_size), f1(r.size_reduction_pct), f2(r.selected_wer_pct), f2(r.fixed5_wer_pct), f"{r.rel_wer_change_pct:+.1f}", f2(r.success_rate_valid)])
story += [tbl(tr, [1.5 * cm, 1.3 * cm, 1.7 * cm, 1.8 * cm, 2.1 * cm, 2.0 * cm, 2.0 * cm, 2.3 * cm, 2.2 * cm]),
          P("Table 3. TED-LIUM-3 legacy test set (1,155 utterances), gamma = 1.0, tau = 0.05, <b>delta = 0.30</b>, 462 calibration samples per trial. The LLM was trained on Common Voice, not TED-LIUM, and is applied cross-domain: it is worse than raw Whisper here (instance WER set 1..5 = 7.20, 7.08, 7.01, 6.65, 6.68 vs Whisper top-1 6.15%). With so few calibration samples LTT is infeasible at tight alpha, which is why delta was relaxed. The paper trains on 35,500 TED-LIUM utterances and calibrates/tests on 14,500 (-50.1% set size at -0.13% WER), so these numbers are <b>not comparable</b> to the paper.", cap)]

# 4 linguistic
story += [PageBreak(), P("4. Linguistic error analysis", h1), P("4.1 Method", h2)]
story += [P("For each system we aligned output and reference at word level (Levenshtein alignment, jiwer) and labelled every substitution, deletion and insertion. Because the data has no phonetic or part-of-speech annotation, labels are assigned automatically with the following priority; they are heuristics, not hand annotation:")]
story += bul([
    "<b>Word boundary</b>: reference and hypothesis differ only by spaces (e.g. <i>center full</i> / <i>centerful</i>).",
    "<b>Homophone</b>: identical CMUdict pronunciation (<i>two/to</i>, <i>bred/bread</i>). <b>Morphology</b>: same Porter stem, or one word is a prefix of the other (both at least 4 letters) with length difference up to 3 (<i>boy/boys</i>, <i>asked/ask</i>).",
    "<b>Near-homophone / acoustic confusion</b>: phoneme edit distance up to 40% of the longer pronunciation (<i>said/set</i>, <i>had/have</i>).",
    "<b>Rare word / name / OOV-like</b>: reference word seen fewer than 5 times in the 35k training transcripts. This is a proxy for proper names and technical vocabulary because Common Voice transcripts are lower-cased and carry no named-entity labels, so it also includes ordinary infrequent words.",
    "<b>Function word / syntax-context</b>: substitution involving a closed-class word (<i>a/the</i>, <i>in/and</i>), plus clitic fragments such as <i>s</i>, <i>t</i>. <b>Other lexical</b>: the remainder (context or semantic substitutions).",
    "<b>Deletions / insertions</b> are split into function vs content words; filler or repeated words are labelled disfluency (the Common Voice text contains almost none, so this label is empty).",
])
story += [P("4.2 Error taxonomy: Whisper top-1 vs GER", h2)]
rows = [["Error category", "Whisper top-1", "LLM set 1", "LLM set 5", "Adaptive (LTT)", "Adaptive vs top-1", "LLM 5 vs top-1"]]
for c in order:
    r = B.loc[c]; rows.append([c, int(r["Whisper top-1"]), int(r["LLM set 1"]), int(r["LLM set 5"]), int(r["Adaptive (LTT)"]), f"{r['Adaptive vs top-1 (%)']:+.1f}%", f"{r['LLM5 vs top-1 (%)']:+.1f}%"])
r = B.loc["TOTAL"]; rows.append(["<b>TOTAL</b>", int(r["Whisper top-1"]), int(r["LLM set 1"]), int(r["LLM set 5"]), int(r["Adaptive (LTT)"]), f"{r['Adaptive vs top-1 (%)']:+.1f}%", f"{r['LLM5 vs top-1 (%)']:+.1f}%"])
story += [tbl(rows, [5.4 * cm, 2.0 * cm, 1.8 * cm, 1.8 * cm, 2.2 * cm, 2.1 * cm, 1.9 * cm]),
          P(f"Table 4. Word-error counts by category over the {N:,} held-out utterances ({int(A.Sub[0]+A.Del[0]+A.Ins[0]):,} Whisper errors in total).", cap),
          Image(f"{FIG}/taxonomy.png", 15.5 * cm, 7.7 * cm), P("Figure 2. Error counts per category for Whisper top-1, the fixed 5-hypothesis LLM and the adaptive LTT system.", cap)]
story += [P("<b>Reading the table.</b>")]
story += bul([
    f"<b>Acoustic confusion is where GER helps most in relative terms.</b> Near-homophone errors fall {-B.loc['near-homophone / acoustic confusion','Adaptive vs top-1 (%)']:.0f}% and exact homophones {-B.loc['homophone','Adaptive vs top-1 (%)']:.0f}%. The language model uses sentence context to pick the contextually plausible word among acoustically equivalent candidates (<i>two/to</i>, <i>for/four</i>, <i>bread/bred</i>).",
    f"<b>Rare words and names are the largest error class and give the largest absolute gain</b> ({int(B.loc['rare word / name / OOV-like','Whisper top-1'])} to {int(B.loc['rare word / name / OOV-like','Adaptive (LTT)'])}, {B.loc['rare word / name / OOV-like','Adaptive vs top-1 (%)']:.0f}%), but they remain the biggest residual class ({100*B.loc['rare word / name / OOV-like','Adaptive (LTT)']/B.loc['TOTAL','Adaptive (LTT)']:.0f}% of the remaining errors) and 5 hypotheses are clearly better than 1 here ({int(B.loc['rare word / name / OOV-like','LLM set 1'])} vs {int(B.loc['rare word / name / OOV-like','LLM set 5'])}). Typical top-1 failures are misspelt names (e.g. <i>chiayi/chiagi</i>, <i>wollongong/wallongong</i>, from the most frequent confusions list).",
    f"<b>Content-word insertions</b> (Whisper hallucinated or fragmented words) drop {-B.loc['insertion: content','Adaptive vs top-1 (%)']:.0f}%. We have not broken this class down further.",
    f"<b>Content-word deletions do not improve</b> (+{B.loc['deletion: content','Adaptive vs top-1 (%)']:.1f}% adaptive, {B.loc['deletion: content','LLM5 vs top-1 (%)']:.1f}% at set 5); with a single hypothesis the LLM makes them worse ({int(B.loc['deletion: content','LLM set 1'])} vs {int(B.loc['deletion: content','Whisper top-1'])}). Case studies (Section 6.3, 6.5) show the LLM dropping or merging words (<i>desk was firm on</i> to <i>desk was on</i>, <i>illustrated</i> omitted).",
    f"<b>Morphology</b> ({-B.loc['morphology (inflection/derivation)','Adaptive vs top-1 (%)']:.0f}% fewer errors) improves but also generates new errors: of morphological errors touched, the LLM fixed {int(C.loc['morphology (inflection/derivation)','fixed by adaptive GER'])} and introduced {int(C.loc['morphology (inflection/derivation)','newly introduced'])} (Table 5): a fix-to-break ratio of {C.loc['morphology (inflection/derivation)','fixed by adaptive GER']/C.loc['morphology (inflection/derivation)','newly introduced']:.1f}:1, among the weakest of the substitution classes (homophone, near-homophone, rare-word and function-word errors all exceed 4.5:1). We did not inspect these cases individually, so the cause (e.g. the LLM normalising number or tense toward the commoner form) is a hypothesis.",
])
story += [P("4.3 What the LLM fixes and what it breaks", h2)]
rows = [["Category (word-level, Whisper top-1 -> adaptive)", "fixed", "newly introduced", "net", "fix : break"]]
for c in C.sort_values("net", ascending=False).index:
    r = C.loc[c]; rows.append([c, int(r["fixed by adaptive GER"]), int(r["newly introduced"]), int(r["net"]), f"{r['fixed by adaptive GER']/max(r['newly introduced'],1):.1f} : 1"])
story += [tbl(rows, [7.4 * cm, 2.0 * cm, 3.0 * cm, 1.8 * cm, 2.2 * cm]),
          P("Table 5. Word-level changes between Whisper top-1 and the adaptive output, matched by (reference word, category) within each utterance. Introduced errors in a category are words that were correct in the top-1 transcript and wrong afterwards (or errors that moved category).", cap),
          Image(f"{FIG}/fixbreak.png", 15.2 * cm, 6.3 * cm), P("Figure 3. Fixes versus newly introduced errors by category.", cap)]
story += [P(f"Overall the adaptive system fixes {int(C['fixed by adaptive GER'].sum()):,} word errors and introduces {int(C['newly introduced'].sum()):,}. At utterance level it improves {imp:,} utterances ({imp/N*100:.1f}%), leaves {same:,} ({same/N*100:.1f}%) unchanged in WER and makes {wors:,} ({wors/N*100:.1f}%) worse; {brk.sum():,} utterances that Whisper transcribed perfectly were broken, i.e. the reference was exactly right in top-1 but the output was not (Section 6).")]

story += [P("4.4 Part of speech", h2)]
rows = [["POS group (reference words)", "# words", "Whisper top-1", "LLM set 1", "LLM set 5", "Adaptive (LTT)", "adaptive vs top-1"]]
for p in D.sort_values("n_words", ascending=False).index:
    r = D.loc[p]; rows.append([p, int(r.n_words), f2(r["Whisper top-1"]), f2(r["LLM set 1"]), f2(r["LLM set 5"]), f2(r["Adaptive (LTT)"]), f"{100*(r['Adaptive (LTT)']/r['Whisper top-1']-1):+.0f}%"])
story += [tbl(rows, [5.3 * cm, 1.8 * cm, 2.2 * cm, 1.8 * cm, 1.8 * cm, 2.3 * cm, 2.2 * cm]),
          P("Table 6. Percentage of reference words of each NLTK part-of-speech group that are substituted or deleted, on the first 4,000 utterances (word-level error rate; insertions are not attributable to a reference word). POS tags are predicted on the reference text by an automatic tagger, so they contain tagging errors.", cap),
          P(f"Nouns are by far the hardest class ({D.loc['noun','Whisper top-1']:.1f}% of nouns wrong in Whisper top-1 versus {D.loc['function (DT/IN/PRP/CC/TO/MD...)','Whisper top-1']:.1f}% for function words) and also benefit most from GER (-{100*(1-D.loc['noun','Adaptive (LTT)']/D.loc['noun','Whisper top-1']):.0f}% with the adaptive rule), which agrees with the rare-word findings: nouns carry the names and technical vocabulary.")]

# 5 confidence
story += [PageBreak(), P("5. Confidence, uncertainty and linguistic error", h1)]
story += [P(f"The adaptive rule only sees Whisper's length-normalised log-likelihoods. We therefore ask which kinds of utterances receive more hypotheses and whether the extra hypotheses are useful. Whisper's top-1 score is a good proxy for error (Spearman rho = {SP:.2f} between top-1 score and top-1 WER).")]
rows = [["chosen n", "utterances", "mean top-1 score", "Whisper top-1 WER %", "LLM set 1 WER %", "Adaptive WER %", "LLM set 5 WER %", "Oracle WER %", "gain adaptive vs top-1"]]
for n, r in E.iterrows():
    rows.append([n, int(r.utts), f"{r.mean_top1_score:.3f}", f2(r.top1_wer), f2(r.llm1_wer), f2(r.adaptive_wer), f2(r.llm5_wer), f2(r.oracle_wer), f"{100*(r.adaptive_wer/r.top1_wer-1):+.0f}%"])
story += [tbl(rows, [1.4 * cm, 1.7 * cm, 2.0 * cm, 2.2 * cm, 1.9 * cm, 1.9 * cm, 1.9 * cm, 1.7 * cm, 2.3 * cm]),
          P("Table 7. Results grouped by the number of hypotheses n chosen by the adaptive rule (lambda = 0.85). Oracle = best of the five fixed-size outputs.", cap),
          Image(f"{FIG}/setsize.png", 16 * cm, 6.4 * cm), P("Figure 4. Left: how many hypotheses the rule keeps. Right: WER on the utterances grouped by chosen n.", cap)]
story += bul([
    f"<b>Easy utterances need one hypothesis.</b> {E.utts.iloc[0]/N*100:.0f}% of utterances get n = 1; Whisper is already at {E.top1_wer.iloc[0]:.1f}% WER there and the LLM alone brings it to {E.llm1_wer.iloc[0]:.1f}%. Extra hypotheses would add {E.llm1_wer.iloc[0]-E.llm5_wer.iloc[0]:.2f} points at most (set 5: {E.llm5_wer.iloc[0]:.1f}%), a small gain for 5x the LLM input, which is what the adaptive rule saves.",
    f"<b>Hard utterances get more hypotheses and benefit most.</b> At n = 2-4 the adaptive output cuts WER by {-100*(E.adaptive_wer.iloc[1]/E.top1_wer.iloc[1]-1):.0f}%, {-100*(E.adaptive_wer.iloc[2]/E.top1_wer.iloc[2]-1):.0f}% and {-100*(E.adaptive_wer.iloc[3]/E.top1_wer.iloc[3]-1):.0f}% versus Whisper top-1; at n = 5 by {-100*(E.adaptive_wer.iloc[4]/E.top1_wer.iloc[4]-1):.0f}%, but these utterances (Whisper WER {E.top1_wer.iloc[4]:.0f}%) stay hard (oracle {E.oracle_wer.iloc[4]:.0f}%). The correct transcript appears verbatim in the 5-best list for only {orc_has*100:.1f}% of all utterances, so for the hardest utterances the extra alternatives are often all wrong in different ways.",
    f"<b>The linguistic mix shifts with uncertainty</b> (Table 8): for n = 1 acoustic errors (homophone + near-homophone) are {H.loc['homophone',['1']].iloc[0]+H.loc['near-homophone / acoustic confusion',['1']].iloc[0]:.0f}% of Whisper's errors and rare words {H.loc['rare word / name / OOV-like','1']:.0f}%; for n = 5 acoustic errors are {H.loc['homophone','5']+H.loc['near-homophone / acoustic confusion','5']:.0f}% and rare words/names {H.loc['rare word / name / OOV-like','5']:.0f}%. High-uncertainty utterances are dominated by names and unusual vocabulary, whereas at n = 1 the share of morphological errors is higher and the share of rare words lower.",
    f"<b>More hypotheses are not always useful.</b> Comparing fixed set 5 to set 1: better in {F['share_%'].iloc[0]:.1f}% of utterances, equal in {F['share_%'].iloc[1]:.1f}%, worse in {F['share_%'].iloc[2]:.1f}% ({int(F.utterances.iloc[2])} utterances where the additional alternatives lead the LLM away from a correct answer). For these the added hypotheses are redundant or distracting (Section 6.4).",
])
rows = [["Category (share of Whisper top-1 errors, %)", "n=1", "n=2", "n=3", "n=4", "n=5"]]
for c in H.sort_values("5", ascending=False).index: rows.append([c] + [f1(H.loc[c, str(i)]) for i in range(1, 6)])
story += [tbl(rows, [7.6 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm]), P("Table 8. Error-type composition of the Whisper top-1 errors, grouped by the n the adaptive rule selected for that utterance.", cap)]
story += [Image(f"{FIG}/quintile.png", 15 * cm, 6.1 * cm), P(f"Figure 5. WER by confidence quintile. The least confident 20% of utterances (average score {G.mean_score.iloc[0]:.2f}) get {G.mean_set.iloc[0]:.1f} hypotheses on average; the most confident 20% get {G.mean_set.iloc[-1]:.1f}.", cap)]

# 6 case studies
story += [PageBreak(), P("6. Case studies", h1),
          P("Each case lists the reference, the Whisper N-best with its length-normalised log-likelihood score (higher = more confident), the number n of hypotheses the adaptive rule kept, the LLM output for that n and the reference. Examples were sampled at random (fixed seed) within each group, then the first three with 8-16 reference words were shown; the group sizes below are exact counts over the 10,000 test utterances.")]
def show(c):
    tab = [[Paragraph(f"<b>Reference:</b> {c['ref']}", cell)]]
    for j, (h, s) in enumerate(c["nbest"], 1):
        mark = " <b>[kept]</b>" if j <= c["n"] else ""
        tab.append([Paragraph(f"{j}. ({s:.2f}){mark} {h}", cell)])
    tab.append([Paragraph(f"<b>GER output (n = {c['n']}):</b> {c['adaptive']}", cell)])
    t = Table(tab, colWidths=[16.6 * cm]); t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#1f4e79")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eaf1f8")), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1)]))
    return KeepTogether([t, Spacer(1, 5)])
def pick(group, k=3):
    out = [c for c in cases[group] if 8 <= len(c["ref"].split()) <= 16][:k]; return out or cases[group][:k]
groups = [("6.1 Recovered with several hypotheses (n >= 3)", "recovered (n>=3)", f"{int(rec_hi.sum()):,} utterances had Whisper errors, were given n >= 3 hypotheses and ended with a perfect transcript. In {in_hi*100:.0f}% of them the exact reference appears verbatim somewhere in the N-best list; in the rest the LLM combined several hypotheses. In the three examples below the error sits on a numeral or name (<i>eight thousand</i> vs <i>a one thousand</i>, <i>adrian snell</i> vs <i>snow</i>, <i>panay island</i> vs <i>ireland</i>); the correct form is ranked 2nd or 5th by Whisper, and the LLM, reading all kept hypotheses, selects it. With n = 1 these would have been lost."),
          ("6.2 Recovered by the LLM with a single hypothesis (n = 1)", "recovered with n=1 (LLM alone)", f"{int(((pu.wer_top1>0)&(pu.wer_adapt==0)&(pu.n_sel==1)).sum()):,} utterances. Whisper was confident (top-1 score above about -0.12) but wrong in ways that language knowledge repairs: a spelling of a proper name (<i>columbia</i> to <i>colombia</i>), an ungrammatical article (<i>performed an aerobatics</i>), and a context-driven word choice (<i>raised</i> to <i>razed</i>, given <i>timber houses</i>). The adaptive rule correctly sees no need to pass the other four hypotheses."),
          ("6.3 Correct in Whisper top-1 but broken by GER", "broken by GER", f"{int(brk.sum()):,} utterances. The LLM over-edits a correct transcript: it substitutes a content word (<i>ruined</i> to <i>ruled</i>), deletes one (<i>desk was firm on</i> to <i>desk was on</i>) or merges a phrase (<i>super bowl games</i> to <i>super bowls</i>). These are the content-word deletion and substitution patterns that net out negative or weak in Table 5. Two of the three cases were kept at n = 2, so the failure comes from the LLM, not from a missing hypothesis."),
          ("6.4 Additional hypotheses add nothing", "extra hypotheses redundant (no gain)", "Cases where the adaptive rule kept 4 hypotheses but the output is no better than Whisper top-1. In <i>hajj</i> (heard as <i>hodge, harsh, hinge, hash, hog</i>) and <i>gal</i> (heard as <i>guy, skull, sky</i>) the five alternatives are acoustic near-misses of a rare or colloquial word, and none is correct, so extra hypotheses cannot help. In <i>persecutor</i> the correct word is in hypotheses 2, 3 and 5, yet the LLM outputs the more frequent <i>prosecutor</i>: the model replaces a rare word with a common but incorrect one, the behaviour the proposal asks us to check. Hypothesis count is therefore not the limiting factor here; the LLM prior is."),
          ("6.5 Missed: one hypothesis kept although an alternative would help", "missed: n=1 but oracle better", f"{int(((pu.n_sel==1)&(pu.wer_oracle<pu.wer_adapt)).sum()):,} utterances where Whisper's top score was high (so n = 1) but a different fixed set size gave a better output. The top-1 can be confidently wrong when the error is acoustically plausible: <i>the poor of one of iris</i> for <i>the port of buenos aires</i> (top score -0.12, correct reading ranked 2nd at -0.40) and <i>counselor</i> vs <i>councilor</i> (a homophone pair; correct form ranked 2nd). The LLM can also over-edit even at n = 1 (it drops <i>illustrated</i> in the first case). This is the limit of using only the likelihood as confidence: homophone errors do not lower it.")]
for title, key, text in groups:
    story += [P(title, h2), P(text)] + [show(c) for c in pick(key)]

# 7 threshold
story += [PageBreak(), P("7. Threshold and risk analysis", h1)]
rows = [["lambda", "avg set size", "reduction vs 5 %", "instance WER %", "rel. to fixed-5", "risk (mean gap to oracle) %"]]
for _, r in LAM.iterrows(): rows.append([f"{r.lam:g}", f2(r["size"]), f1(r.red), f2(r.wer), f"{100*(r.wer/fixed[1]['wer']-1):+.1f}%", f2(r.risk)])
rows += [["fixed 1", "1.00", "80.0", f2(fixed[0]["wer"]), f"{100*(fixed[0]['wer']/fixed[1]['wer']-1):+.1f}%", "-"], ["fixed 5", "5.00", "0.0", f2(fixed[1]["wer"]), "0.0%", "-"]]
story += [tbl(rows, [2.0 * cm, 2.4 * cm, 3.0 * cm, 2.8 * cm, 2.8 * cm, 4.0 * cm]),
          P("Table 9. Effect of the cumulative-score threshold lambda on all 10,000 Common Voice test-split utterances (gamma = 0, tau = 1.0), without calibration. Larger lambda keeps more hypotheses. Risk is the paper's loss: WER of the selected output minus the best WER among the five sets, clipped at 1.25.", cap)]
story += [P("<b>What the threshold does.</b> Lowering lambda monotonically shrinks the set and raises WER, and the curve in Figure 1 is smooth: halving the average set size from 5 to about 2.5 costs about 5% relative WER, the first hypotheses carry most of the value. The risk-control methods pick lambda on a calibration split so that this risk stays below alpha: LTT with a high-probability guarantee (success 1.00 in every valid trial, at the price of being infeasible at alpha 1.0%), CRC with an expectation guarantee (its test risk equals alpha on average, so it holds in only about 60 to 68% of individual trials) and Pareto Testing, which searches (gamma, tau, lambda) jointly and reaches smaller sets than plain LTT at a similar WER (44.7% reduction at +3.2% vs LTT 46.2% at +4.1%).")]
story += [P("<b>No per-utterance guarantee.</b> The guarantee is on the average loss over utterances; individual utterances can still be transcribed wrongly, and Table 5 / Section 6.3 show that GER itself introduces errors. Risk control bounds the loss relative to the best fixed set size, not the absolute WER.")]

# 8 limitations
story += [P("8. Limitations and reproducibility constraints", h1)]
story += bul([
    "<b>Datasets.</b> Only Common Voice was reproduced at paper scale. TED-LIUM-3 was run on its test set only, with a cross-domain LLM; no TED-LIUM training was done, and the paper's TED-LIUM numbers are not reproduced. CHiME-4 could not be reproduced: no audio and no scored N-best lists were obtainable.",
    "<b>Common Voice subset.</b> A random 50k sample from a local export; the paper's exact subset is unknown, which likely explains the lower absolute WERs.",
    "<b>Taxonomy.</b> Categories are assigned by rules (CMUdict, Porter stemmer, a training-frequency threshold), not by human annotators. The rare-word label is a proxy for proper names and technical terms (transcripts are lower-cased; no entity labels). Alignment ties and cascaded errors can blur category boundaries. We did not measure inter-annotator agreement or validate the labels against a manual sample, so the category percentages should be read as indicative.",
    "<b>Disfluency.</b> Common Voice transcripts are read speech without disfluency markers, so the disfluency category is empty; it would need a spontaneous-speech corpus (TED-LIUM) with a trained LLM.",
    "<b>Statistics.</b> The linguistic analysis uses one fine-tuned model and one threshold (lambda = 0.85, the LTT choice for alpha = 1.6%); we did not retrain with several seeds, so the differences between categories are not tested for significance. Risk-control tables average 30 random calibration/test splits.",
    "<b>Deviations from the paper's code.</b> Inference is greedy beam-5 with repetition penalty 1.2 rather than sampling at temperature 0.1; the LLM base is 4-bit NF4 quantised (needed for the 24 GB GPU); training was interrupted by the GPU guard twice and resumed from checkpoint-500. LTT/CRC/Pareto alpha values were chosen from our own measured fixed-size risk range (0.88%-3.17%), not the paper's (1.38%-3.74%).",
    "<b>Files.</b> Analysis code: work/ling_analysis.py, work/build_report.py. Tables: results/ling/*.csv; case studies: results/ling/cases.json; risk-control tables: results/cv50_ltt_crc.csv, cv50_pareto.csv, ted_legacy_test_risk_control.csv; full log: results/SUMMARY.md.",
])
story += [P("Reference", h2), P("Damri, A., &amp; Laufer-Goldshtein, B. (2026). Confident and Adaptive Generative Speech Recognition via Risk Control. International Conference on Learning Representations (ICLR 2026).")]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.grey); c.drawString(2 * cm, 1.1 * cm, "Adaptive GER: replication and linguistic analysis"); c.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {d.page}"); c.restoreState()
SimpleDocTemplate(f"{R}/Adaptive_GER_Linguistic_Analysis_Report.pdf", pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                  title="Adaptive GER: replication and linguistic analysis", author="Ameer Sayyad, Abhay R").build(story, onFirstPage=footer, onLaterPages=footer)
print("PDF_DONE")
