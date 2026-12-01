# usage: analyze_generic.py <risk_control_input.csv> <config.yaml> <tag> <delta> <alphas comma sep> [calib_fraction]
import sys, yaml, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from run_risk_control import load_risk_control_input
from src.risk_control.ltt import run_ltt, prepare_data, calc_risk_mean_gap, hb_p_value
from src.risk_control.crc import run_crc
from src.risk_control.pareto import _eval_wp, extract_frontier
CSV, YAML, TAG, DELTA = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
ALPHAS = [float(x) for x in sys.argv[5].split(",")]; CF = float(sys.argv[6]) if len(sys.argv) > 6 else None
cfg0 = yaml.safe_load(open(YAML)); CF = CF or cfg0["calib_fraction"]
BASE = dict(B=cfg0["B"], beta=cfg0["beta"], gamma=cfg0["gamma"], tau=cfg0["tau"], max_set_size=5, seed=cfg0["seed"])
df = load_risk_control_input(CSV); df = df[df["split"].isin(["val", "test"])].reset_index(drop=True)
R = "results/"

def summarize(T, a, name):
    fixed5 = T["fixed5"].mean(); sel = T["selected_wer"].mean(); size = T["avg_set_size"].mean()
    return dict(method=name, alpha=a, valid_trials=len(T), avg_set_size=round(size, 3), size_reduction_pct=round((1 - size / 5) * 100, 1),
                selected_wer_pct=round(sel * 100, 3), fixed5_wer_pct=round(fixed5 * 100, 3), rel_wer_change_pct=round((sel / fixed5 - 1) * 100, 2),
                success_rate_valid=round(float((T["test_risk"] <= a).mean()), 3), mean_test_risk_pct=round(T["test_risk"].mean() * 100, 3))

def pareto_trial(t):
    GAMMAS, TAUS, LAMBDAS = [0.0, 0.5, 1.0], [0.05, 0.25, 1.0], np.arange(0.05, 1.0, 0.05).tolist()
    rng = np.random.default_rng(BASE["seed"] + t); idx = np.arange(len(df)); rng.shuffle(idx)
    n_cal = int(len(df) * CF); cal, te = idx[:n_cal], idx[n_cal:]; n1 = int(n_cal * 0.5)
    c1, c2, test = df.iloc[cal[:n1]].copy(), df.iloc[cal[n1:]].copy(), df.iloc[te].copy()
    wps = [dict(**{"lambda": l, "gamma": g, "temp": ta}, **dict(zip(("avg_set_size", "avg_wer"), _eval_wp(c1, l, g, ta, BASE)))) for l in LAMBDAS for g in GAMMAS for ta in TAUS]
    fr = extract_frontier(pd.DataFrame(wps)); out = []
    for a in ALPHAS:
        last = None
        for _, r in fr.iterrows():
            c = {**BASE, "gamma": r["gamma"], "tau": r["temp"], "alpha": a}
            risk, _ = calc_risk_mean_gap(prepare_data(c2.copy(), c), r["lambda"], c)
            if hb_p_value(risk, len(c2), a) < DELTA: last = r
            else: break
        if last is None: continue
        c = {**BASE, "gamma": last["gamma"], "tau": last["temp"], "alpha": a}
        tr, ts = calc_risk_mean_gap(prepare_data(test.copy(), c), last["lambda"], c)
        out.append(dict(alpha=a, test_risk=tr, avg_set_size=ts["set_sizes"].mean(), selected_wer=ts["selected_wer"].mean(), fixed5=ts["wer_pred_5"].mean()))
    return out

if __name__ == "__main__":
    rows = []
    for name, fn in (("LTT", run_ltt), ("CRC", run_crc)):
        for a in ALPHAS:
            res = fn(df, dict(BASE, alpha=a, delta=DELTA, n_trials=30, calib_fraction=CF, max_set_size=5))
            t = [x for x in res["trials"] if x is not None]
            if not t: rows.append(dict(method=name, alpha=a, valid_trials=0)); continue
            T = pd.DataFrame(t).rename(columns={"5_hyp_wer": "fixed5"}); rows.append(summarize(T, a, name))
    with Pool(6) as p: pr = [x for r in p.imap_unordered(pareto_trial, range(30)) for x in r]
    P = pd.DataFrame(pr)
    for a in ALPHAS:
        v = P[P.alpha == a] if len(P) else P
        rows.append(summarize(v, a, "Pareto") if len(v) else dict(method="Pareto", alpha=a, valid_trials=0))
    S = pd.DataFrame(rows); S.to_csv(f"{R}{TAG}_risk_control.csv", index=False); print(S.to_string(index=False)); print("GENERIC_DONE", flush=True)
