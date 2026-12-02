"""
STEP 5 - Event study around BAM communiques  ->  outputs/*.csv, outputs/*.png

Method (MacKinlay 1997, constant-mean-return model, the simplest version):
  1. For each decision date, day 0 = first TRADING day >= that date (handles weekends/holidays).
  2. Estimate normal return (mean + std) on an estimation window BEFORE the event
     (default [-120, -11]), which stops 10 days before so the event can't contaminate it.
  3. Abnormal return AR_t = r_t - mean.   CAR = sum of AR over the event window.
  4. t-stat = CAR / (sigma * sqrt(n_days)).
Then:
  - cross-event tests: does the average CAR differ from 0?  (t-test + Wilcoxon, because N is small)
  - does the CHANGE in tone vs the previous communique explain the CAR?  (OLS with robust SE)

Run:  python 05_event_study.py [--score-col score_lex_delta]

Upgrades for you to try: market model vs a benchmark, GARCH-based variance (package `arch`),
publication time vs market close (consider windows starting at day 0 or +1), bootstrap CIs.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src.ingestion.config import MASI_CSV, PROC_DIR
from src.ingestion.config import ESTIMATION_WINDOW, EVENT_WINDOWS, OUT_DIR, PROC_DIR


def event_stats(returns, event_date, est=ESTIMATION_WINDOW, win=(-1, 1)):
    r = returns.dropna()
    pos = r.index.searchsorted(pd.Timestamp(event_date))   # first trading day >= event_date
    lo_est, hi_est = pos + est[0], pos + est[1]
    lo_win, hi_win = pos + win[0], pos + win[1]
    if pos >= len(r) or lo_est < 0 or lo_win < 0 or hi_win >= len(r):
        return None                                         # not enough data around this event
    est_r = r.iloc[lo_est:hi_est + 1]
    mu, sigma = est_r.mean(), est_r.std(ddof=1)
    win_r = r.iloc[lo_win:hi_win + 1]
    car = float((win_r - mu).sum())
    n = len(win_r)
    return {"event_day": r.index[pos], "car": car, "t_stat": car / (sigma * np.sqrt(n)), "n_days": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-col", default="score_lex_delta")
    args = ap.parse_args()

    market = pd.read_csv(PROC_DIR / "market.csv", index_col=0, parse_dates=True)
    scores = pd.read_csv(PROC_DIR / "scores.csv", parse_dates=["date"])
    dec = pd.read_csv(PROC_DIR / "decisions_clean.csv", parse_dates=["date"])

    # --- one communique per decision; tone CHANGE vs previous communique ~ "surprise in the language"
    comm = scores[scores["type"] == "communique"].sort_values("date").copy()
    for c in [c for c in comm.columns if c.startswith("score_")]:
        comm[c + "_delta"] = comm[c].diff()
    events = pd.merge_asof(comm, dec[["date", "taux_avant", "taux_apres", "delta_bps", "sens"]],
                           on="date", direction="nearest", tolerance=pd.Timedelta(days=3))
    events = events.dropna(subset=["delta_bps"]).reset_index(drop=True)
    print(f"{len(events)} events matched (communique <-> decision)")
    if args.score_col not in events.columns:
        raise SystemExit(f"{args.score_col} not found. Available: {[c for c in events.columns if c.startswith('score_')]}")

    # --- sanity check: does the score even track the decisions?
    v = events.dropna(subset=["score_lex"])
    if len(v) > 3:
        rho, p = stats.spearmanr(v["score_lex"], v["delta_bps"])
        print(f"Spearman(score_lex, delta_bps) = {rho:.2f} (p={p:.3f})")
        print(v.groupby("sens")["score_lex"].agg(["mean", "count"]))

    # --- CAR for every event x series x window
    rows = []
    for _, ev in events.iterrows():
        for series in ("r_masi", "r_eurmad"):
            for wname, win in EVENT_WINDOWS.items():
                res = event_stats(market[series], ev["date"], win=win)
                if res:
                    rows.append({"date": ev["date"], "series": series, "window": wname,
                                 args.score_col: ev[args.score_col], "delta_bps": ev["delta_bps"], **res})
    res = pd.DataFrame(rows)
    if res.empty:
        raise SystemExit("No event had enough market data around it (check dates / estimation window).")
    res.to_csv(OUT_DIR / "event_cars.csv", index=False)

    # --- cross-event tests
    summary = []
    for (series, window), g in res.groupby(["series", "window"]):
        cars = g["car"].dropna()
        if len(cars) < 2:
            continue
        t, p = stats.ttest_1samp(cars, 0.0)
        wp = stats.wilcoxon(cars).pvalue if len(cars) >= 6 else np.nan
        summary.append({"series": series, "window": window, "n_events": len(cars),
                        "mean_car": cars.mean(), "t_stat": t, "p_ttest": p, "p_wilcoxon": wp})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "event_summary.csv", index=False)
    print("\n=== Average abnormal reaction (H0: mean CAR = 0) ===")
    print(summary.round(4).to_string(index=False))

    # --- does the tone change explain the reaction?  CAR = a + b * score_delta (HC3 robust SE)
    print(f"\n=== OLS: CAR ~ {args.score_col} ===")
    for (series, window), g in res.groupby(["series", "window"]):
        g = g.dropna(subset=["car", args.score_col])
        if len(g) < 8:
            print(f"{series} {window}: only {len(g)} events, skipped")
            continue
        m = sm.OLS(g["car"], sm.add_constant(g[args.score_col])).fit(cov_type="HC3")
        print(f"{series} {window}: beta={m.params.iloc[1]:.5f}  p={m.pvalues.iloc[1]:.3f}  R2={m.rsquared:.3f}  n={len(g)}")

    # --- plot
    g = res[(res["series"] == "r_masi") & (res["window"] == "CAR[-1,+1]")].dropna(subset=[args.score_col])
    if len(g) >= 3:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(g[args.score_col], g["car"] * 100)
        b, a = np.polyfit(g[args.score_col], g["car"] * 100, 1)
        xs = np.linspace(g[args.score_col].min(), g[args.score_col].max(), 50)
        ax.plot(xs, a + b * xs, color="red")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlabel(args.score_col)
        ax.set_ylabel("MASI CAR[-1,+1] (%)")
        ax.set_title("Tone change vs MASI reaction")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "car_vs_score.png", dpi=150)
        print(f"saved {OUT_DIR / 'car_vs_score.png'}")


if __name__ == "__main__":
    main()