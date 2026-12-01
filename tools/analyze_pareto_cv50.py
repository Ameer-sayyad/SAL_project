import sys, yaml, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from run_risk_control import load_risk_control_input
from src.risk_control.ltt import prepare_data, calc_risk_mean_gap, hb_p_value
from src.risk_control.pareto import _eval_wp, extract_frontier
cfg0 = yaml.safe_load(open("configs/commonvoice.yaml"))
BASE = dict(B=cfg0["B"], beta=cfg0["beta"], gamma=cfg0["gamma"], tau=cfg0["tau"], max_set_size=5, seed=cfg0["seed"])
DELTA, CALIB_FRAC, CALIB1_FRAC = 0.10, cfg0["calib_fraction"], 0.5
ALPHAS = [0.0125, 0.0140, 0.0160, 0.0200]
GAMMAS, TAUS, LAMBDAS = [0.0, 0.5, 1.0], [0.05, 0.25, 1.0], np.arange(0.05, 1.0, 0.05).tolist()
df = load_risk_control_input("outputs/commonvoice/risk_control_input.csv")
df = df[df["split"].isin(["val", "test"])].reset_index(drop=True)

def trial(t):
    rng = np.random.default_rng(BASE["seed"] + t); idx = np.arange(len(df)); rng.shuffle(idx)
    n_cal = int(len(df) * CALIB_FRAC); cal, te = idx[:n_cal], idx[n_cal:]
    n1 = int(n_cal * CALIB1_FRAC); c1, c2 = df.iloc[cal[:n1]].copy(), df.iloc[cal[n1:]].copy(); test = df.iloc[te].copy()
    wps = []
    for l in LAMBDAS:
        for g in GAMMAS:
            for ta in TAUS:
                s, w = _eval_wp(c1, l, g, ta, BASE); wps.append(dict(**{"lambda": l, "gamma": g, "temp": ta}, avg_set_size=s, avg_wer=w))
    fr = extract_frontier(pd.DataFrame(wps)); out = []
    for a in ALPHAS:
        last = None
        for _, r in fr.iterrows():
            c = {**BASE, "gamma": r["gamma"], "tau": r["temp"], "alpha": a}
            risk, _ = calc_risk_mean_gap(prepare_data(c2.copy(), c), r["lambda"], c)
            if hb_p_value(risk, len(c2), a) < DELTA: last = r
            else: break
        if last is None: out.append(dict(trial=t, alpha=a, valid=0)); continue
        c = {**BASE, "gamma": last["gamma"], "tau": last["temp"], "alpha": a}
        trisk, ts = calc_risk_mean_gap(prepare_data(test.copy(), c), last["lambda"], c)
        out.append(dict(trial=t, alpha=a, valid=1, test_risk=trisk, avg_set_size=ts["set_sizes"].mean(),
                        selected_wer=ts["selected_wer"].mean(), fixed5_wer=ts["wer_pred_5"].mean(),
                        gamma=last["gamma"], tau=last["temp"], lam=last["lambda"]))
    return out

if __name__ == "__main__":
    with Pool(6) as p: res = [x for r in p.imap_unordered(trial, range(30)) for x in r]
    R = pd.DataFrame(res); R.to_csv("results/cv50_pareto_trials.csv", index=False)
    rows = []
    for a, g in R.groupby("alpha"):
        v = g[g.valid == 1]
        if len(v) == 0: rows.append(dict(alpha=a, valid_trials=0)); continue
        rows.append(dict(alpha=a, valid_trials=len(v), avg_set_size=round(v.avg_set_size.mean(), 3),
                         size_reduction_pct=round((1 - v.avg_set_size.mean() / 5) * 100, 1),
                         selected_wer_pct=round(v.selected_wer.mean() * 100, 3), fixed5_wer_pct=round(v.fixed5_wer.mean() * 100, 3),
                         rel_wer_change_pct=round((v.selected_wer.mean() / v.fixed5_wer.mean() - 1) * 100, 2),
                         success_rate_valid=round(float((v.test_risk <= a).mean()), 3), mean_test_risk_pct=round(v.test_risk.mean() * 100, 3)))
    S = pd.DataFrame(rows); S.to_csv("results/cv50_pareto.csv", index=False); print(S.to_string(index=False)); print("PARETO_DONE", flush=True)
