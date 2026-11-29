"""H2 single-stock backtest and all registered checks (docs/preregistration/H2.md v1.2).

Usage:  python scripts/run_h2.py [--rebuild] [--sims 1000]
Output: results/h2/
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pitbt import backtest, h2, metrics, sec, universe
from pitbt.config import PROCESSED, RESULTS, load_config
from pitbt.french import load_ff5_mom
from pitbt.pipeline import FINANCIAL_SIC, PANEL_FILE as H1_PANEL, norm, targets_for
from pitbt.prices import BENCH_FILE, FX_FILE, PRICES_FILE, RAW_PRICES_FILE, SPLITS_FILE, load_prices_eur
from pitbt.strategy import Params

OUT = RESULTS / "h2"
H2_PANEL = PROCESSED / "h2_panel.parquet"
VARIANTS = {
    "V1": h2.H2Params("V1", ("value", "quality", "momentum"), months=(3,)),
    "V2": h2.H2Params("V2", ("value", "quality"), months=(3,)),
    "V3": h2.H2Params("V3", ("value", "quality", "momentum"), months=(3, 9)),
}


# ---------------------------------------------------------------------------------------
# 1) point-in-time panel
# ---------------------------------------------------------------------------------------
def signal_dates(calendar: pd.DatetimeIndex, months: set[int], last: pd.Timestamp) -> list[pd.Timestamp]:
    s = pd.Series(calendar, index=calendar)
    ends = s.groupby([calendar.year, calendar.month]).max()
    return [d for (y, m), d in ends.items() if m in months and y >= 2012 and d < last]


def build_panel(cfg: dict) -> pd.DataFrame:
    membership = universe.load_membership()
    tm = pd.read_parquet(sec.TICKER_MAP_FILE)
    tmap = dict(zip(tm["ticker"].map(norm), tm["cik"]))
    sic = pd.read_parquet(sec.CIK_INFO_FILE).set_index("cik")["sic"]
    facts = sec.normalize_share_scale(pd.read_parquet(sec.FACTS_H2_FILE))
    raw = pd.read_parquet(RAW_PRICES_FILE).sort_index()
    adj = pd.read_parquet(PRICES_FILE).sort_index()
    splits = pd.read_parquet(SPLITS_FILE)
    cal = pd.read_parquet(BENCH_FILE)["SPY"].dropna().index
    pit = cfg["point_in_time"]

    rows = []
    dates = signal_dates(cal, {3, 9}, cal[-1])
    for d in dates:
        t0 = time.time()
        members = universe.members_at(membership, d)
        df = pd.DataFrame({"ticker": members})
        df["cik"] = df["ticker"].map(lambda t: tmap.get(norm(t)))
        window = raw.loc[d - pd.Timedelta(days=7) : d]
        df["price"] = df["ticker"].map(window.ffill().iloc[-1])
        usable = df.dropna(subset=["cik", "price"])
        missing_share = 1 - len(usable) / len(df)
        df = usable.copy()
        df["cik"] = df["cik"].astype(int)
        df["sic"] = df["cik"].map(sic)
        df = df[~df["sic"].isin(FINANCIAL_SIC)].sort_values("ticker").drop_duplicates("cik")
        df["sector"] = df["sic"].map(h2.sector_group)

        # momentum 12-1 from adjusted closes
        pos = adj.index.searchsorted(d, side="right") - 1
        if pos >= 252:
            p21, p252 = adj.iloc[pos - 21], adj.iloc[pos - 252]
            df["mom_12_1"] = df["ticker"].map(p21 / p252 - 1)
        else:
            df["mom_12_1"] = np.nan

        f = h2.fundamentals_at(facts[facts["cik"].isin(df["cik"])], d, pit["filing_lag_days"], pit["max_staleness_days"])
        df = df.merge(f, on="cik", how="left")
        df = h2.add_signals(df, splits, d)
        df["date"] = d
        df["missing_share"] = missing_share
        rows.append(df)
        print(f"  {d.date()}: {len(df)} stocks, missing data {missing_share:.0%} ({time.time() - t0:.1f}s)")
    panel = pd.concat(rows, ignore_index=True)
    panel.to_parquet(H2_PANEL, index=False)
    return panel


def targets_h2(panel: pd.DataFrame, p: h2.H2Params) -> dict[pd.Timestamp, list[str]]:
    held: list[str] = []
    out = {}
    for d, g in panel.groupby("date"):
        if d.month not in p.months:
            continue
        g = g.set_index("ticker")
        sc = h2.score(g, list(p.themes))
        held = h2.build_portfolio(sc, g["sector"].to_dict(), held, p)
        out[d] = held
    return out


# ---------------------------------------------------------------------------------------
# 2) survivorship simulation (runs in worker processes)
# ---------------------------------------------------------------------------------------
_G: dict = {}


def _init(px, targets, missing, cost, tax, lag):
    _G.update(px=px, targets=targets, missing=missing, cost=cost, tax=tax, lag=lag)


def _simulate(seed: int) -> float:
    rng = np.random.default_rng(seed)
    px, targets = _G["px"], _G["targets"]
    days = px.index
    sig = sorted(targets)
    exec_pos = [days.searchsorted(d, side="right") - 1 + _G["lag"] for d in sig] + [len(days) - 1]
    extra, new_targets = {}, {}
    for j, d in enumerate(sig):
        port = list(targets[d])
        k = min(rng.binomial(len(port), _G["missing"][d]), len(port))
        a, b = exec_pos[j], max(exec_pos[j + 1], exec_pos[j] + 1)
        for slot in rng.choice(len(port), size=k, replace=False):
            name = f"MISSING_{j}_{slot}"
            path = np.full(len(days), np.nan)
            n = b - a
            path[a : b + 1] = 0.5 ** (np.arange(n + 1) / n)
            path[b + 1 :] = 0.5
            extra[name] = path
            port[slot] = name
        new_targets[d] = port
    sim_px = pd.concat([px, pd.DataFrame(extra, index=days)], axis=1) if extra else px
    res = backtest.run(sim_px, new_targets, cost_bps=_G["cost"], tax_rate=_G["tax"], execution_lag=_G["lag"])
    years = (res.equity.index[-1] - res.equity.index[0]).days / 365.25
    return (res.final_after_liquidation / res.initial) ** (1 / years) - 1


# ---------------------------------------------------------------------------------------
# 3) evaluation
# ---------------------------------------------------------------------------------------
def monthly(eq: pd.Series) -> pd.Series:
    return metrics.monthly_returns(eq)


def after_tax_cagr(res: backtest.Result) -> float:
    years = (res.equity.index[-1] - res.equity.index[0]).days / 365.25
    return (res.final_after_liquidation / res.initial) ** (1 / years) - 1


def main(rebuild: bool, n_sims: int) -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    cost, tax, lag = cfg["costs"]["trade_cost_bps"], cfg["tax"]["rate"], cfg["point_in_time"]["execution_lag_days"]
    pe = cfg["tax"]["etf_partial_exemption"]
    b = cfg["benchmarks"]

    panel = build_panel(cfg) if rebuild or not H2_PANEL.exists() else pd.read_parquet(H2_PANEL)
    stocks_eur, bench_eur = load_prices_eur()

    # --- strategies ---
    tg = {k: targets_h2(panel, p) for k, p in VARIANTS.items()}
    names = sorted({t for v in tg.values() for ts in v.values() for t in ts})
    px = stocks_eur[[c for c in names if c in stocks_eur.columns]]
    pre = {k: backtest.run(px, t, cost, 0.0, execution_lag=lag) for k, t in tg.items()}
    post = {k: backtest.run(px, t, cost, tax, execution_lag=lag) for k, t in tg.items()}

    h1_panel = pd.read_parquet(H1_PANEL)
    h1_params = [Params(30, 3.0, 0, 0, "fcf_yield")] + [
        Params(n, nd, 0, 0, m) for n in (20, 40) for nd in (2.0, 4.0) for m in ("fcf_yield", "composite")
    ]
    h1_chosen = Params(40, 2.0, 0, 0, "composite")
    h1_targets = {p: targets_for(h1_panel, p) for p in h1_params}
    h1_names = sorted({t for v in h1_targets.values() for ts in v.values() for t in ts})
    h1_px = stocks_eur[[c for c in h1_names if c in stocks_eur.columns]]
    h1_runs = {p: backtest.run(h1_px, t, cost, 0.0, execution_lag=lag) for p, t in h1_targets.items()}
    h1_post = backtest.run(h1_px, h1_targets[h1_chosen], cost, tax, execution_lag=lag)

    start = min(tg["V1"])

    def etf(sym, taxed=False, from_date=None):
        s = from_date or max(start, bench_eur[sym].first_valid_index())
        return backtest.buy_and_hold_etf(bench_eur[sym], s, cost, tax if taxed else 0.0, pe, execution_lag=lag)

    series = {
        "H2 V1 (main)": pre["V1"].equity,
        "H2 V2 (no momentum)": pre["V2"].equity,
        "H2 V3 (semi-annual)": pre["V3"].equity,
        "H1 (chosen config)": h1_runs[h1_chosen].equity,
        "S&P 500 (SPY)": etf(b["sp500"]).equity,
        "S&P 500 equal-weight (RSP)": etf(b["sp500_equal_weight"]).equity,
        "MSCI World (URTH)": etf(b["msci_world"]).equity,
        "USA Quality (QUAL)": etf(b["quality_factor"]).equity,
        "USA Multifactor (LRGF)": etf(b["multifactor"]).equity,
    }
    spy = series["S&P 500 (SPY)"]
    tables = {}
    for name, a in {"full": None, "2019_onwards_seen": "2019-01-01"}.items():
        rows = {}
        for label, eq in series.items():
            w = eq.loc[a:] if a else eq
            w = w / w.iloc[0]
            rows[label] = metrics.summary(w, spy.loc[w.index[0] : w.index[-1]]) if "SPY" not in label else metrics.summary(w)
            rows[label]["Start"] = str(w.index[0].date())
        tables[name] = pd.DataFrame(rows).T
        tables[name].to_csv(OUT / f"performance_{name}.csv")

    # --- H2a: IR vs SPY, V1 vs H1 on common months ---
    m_spy = monthly(spy)
    ex_v1 = (monthly(pre["V1"].equity) - m_spy).dropna()
    ex_h1 = (monthly(h1_runs[h1_chosen].equity) - m_spy).dropna()
    common = ex_v1.index.intersection(ex_h1.index)
    ir_v1, ir_h1 = metrics.information_ratio(ex_v1[common]), metrics.information_ratio(ex_h1[common])
    lo, hi, p_pos = metrics.bootstrap_ir_diff(ex_v1[common], ex_h1[common])
    h2a = {"ir_v1_vs_spy": ir_v1, "ir_h1_vs_spy": ir_h1, "diff_90ci": [lo, hi], "p_diff_positive": p_pos,
           "accepted": ir_v1 > ir_h1, "weak_evidence": lo <= 0 <= hi, "months": len(common)}

    # --- H2b: after tax vs URTH + Deflated Sharpe Ratio ---
    urth = series["MSCI World (URTH)"]
    urth_tax = etf(b["msci_world"], taxed=True)
    cagr_v1_tax, cagr_urth_tax = after_tax_cagr(post["V1"]), after_tax_cagr(urth_tax)
    m_urth = monthly(urth)
    trial_eq = [r.equity for r in h1_runs.values()] + [r.equity for r in pre.values()]
    trial_ex = [(monthly(e) - m_urth).dropna() for e in trial_eq]
    common_t = trial_ex[0].index
    for x in trial_ex[1:]:
        common_t = common_t.intersection(x.index)
    trial_sr = [float(x[common_t].mean() / x[common_t].std(ddof=1)) for x in trial_ex]
    ex_v1_urth = (monthly(pre["V1"].equity) - m_urth).dropna()[common_t]
    dsr, sr_obs, sr0 = metrics.deflated_sharpe(ex_v1_urth, trial_sr, n_trials=13)
    h2b = {"after_tax_cagr_v1": cagr_v1_tax, "after_tax_cagr_urth": cagr_urth_tax,
           "after_tax_excess": cagr_v1_tax - cagr_urth_tax, "dsr": dsr, "monthly_sr_v1": sr_obs,
           "expected_max_sr_null": sr0, "trial_monthly_srs": trial_sr,
           "accepted": (cagr_v1_tax > cagr_urth_tax) and dsr >= 0.90}

    # --- kill 1: cheap alternative (QUAL), both after tax from QUAL's start ---
    q_first = bench_eur[b["quality_factor"]].first_valid_index()
    v1_dates = sorted(tg["V1"])
    prior = max(d for d in v1_dates if d <= q_first)
    q_targets = {bench_eur.index[bench_eur.index.searchsorted(q_first) - 1]: tg["V1"][prior]}
    q_targets.update({d: tg["V1"][d] for d in v1_dates if d > q_first})
    v1_q = backtest.run(px, q_targets, cost, tax, execution_lag=lag)
    qual_tax = etf(b["quality_factor"], taxed=True, from_date=min(q_targets))
    kill1 = {"from": str(v1_q.equity.index[0].date()), "after_tax_cagr_v1": after_tax_cagr(v1_q),
             "after_tax_cagr_qual": after_tax_cagr(qual_tax)}
    kill1["rejects"] = bool(kill1["after_tax_cagr_v1"] <= kill1["after_tax_cagr_qual"])

    # --- kill 2: Fama-French 5 + momentum regression (USD, after costs, before tax) ---
    px_usd = pd.read_parquet(PRICES_FILE).reindex(stocks_eur.index)[px.columns]
    v1_usd = backtest.run(px_usd, tg["V1"], cost, 0.0, execution_lag=lag)
    ff = load_ff5_mom()
    y = monthly(v1_usd.equity)
    y.index = y.index + pd.offsets.MonthEnd(0)
    reg = metrics.ols_newey_west(y - ff["RF"], ff[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]].loc[y.index.min() :])
    reg.to_csv(OUT / "factor_regression.csv")
    kill2 = {"alpha_monthly": float(reg.loc["alpha", "coef"]), "alpha_annual": float(reg.loc["alpha", "coef"] * 12),
             "alpha_t": float(reg.loc["alpha", "t"]), "rejects": float(reg.loc["alpha", "t"]) < 2.0,
             "loadings": reg["coef"].drop("alpha").round(3).to_dict()}

    # --- kill 3: survivorship simulation ---
    missing = panel.groupby("date")["missing_share"].first().to_dict()
    t0 = time.time()
    with mp.Pool(processes=max(mp.cpu_count() - 1, 1), initializer=_init,
                 initargs=(px, tg["V1"], missing, cost, tax, lag)) as pool:
        sims = np.array(pool.map(_simulate, range(n_sims), chunksize=10))
    sim_excess = sims - cagr_urth_tax
    kill3 = {"n_sims": n_sims, "median_after_tax_cagr": float(np.median(sims)),
             "median_after_tax_excess_vs_urth": float(np.median(sim_excess)),
             "p5_p95_excess": [float(np.percentile(sim_excess, 5)), float(np.percentile(sim_excess, 95))],
             "share_sims_beating_urth": float((sim_excess > 0).mean()),
             "rejects": float(np.median(sim_excess)) <= 0, "seconds": round(time.time() - t0)}

    # --- coverage of the quality theme etc. ---
    v1_panel = panel[panel["date"].dt.month == 3]
    diag = {
        "avg_stocks_per_signal": float(v1_panel.groupby("date").size().mean()),
        "share_without_gross_profitability": float(v1_panel["gross_profitability"].isna().mean()),
        "share_excluded_v1_missing_theme": float(
            v1_panel.groupby("date").apply(lambda g: h2.score(g, ["value", "quality", "momentum"]).isna().mean()).mean()),
        "avg_missing_share": float(np.mean(list(missing.values()))),
        "avg_one_way_turnover_v1": float(pre["V1"].turnover.mean()),
        "avg_one_way_turnover_v3": float(pre["V3"].turnover.mean()),
        "taxes_paid_v1": post["V1"].taxes_paid,
    }
    after_tax = {
        k: after_tax_cagr(post[k]) for k in VARIANTS
    } | {"H1 (chosen)": after_tax_cagr(h1_post), "MSCI World (URTH)": cagr_urth_tax,
         "S&P 500 (SPY)": after_tax_cagr(etf(b["sp500"], taxed=True))}

    key = {"H2a": h2a, "H2b": h2b, "kill1_qual": kill1, "kill2_factor_alpha": kill2, "kill3_survivorship": kill3,
           "after_tax_cagr": after_tax, "diagnostics": diag,
           "verdict": "rejected" if (kill1["rejects"] or kill2["rejects"] or kill3["rejects"]) else
           ("H2b accepted" if h2b["accepted"] else "not rejected, H2b not accepted")}
    (OUT / "key_numbers.json").write_text(json.dumps(key, indent=2, default=float), encoding="utf-8")
    json.dump({str(d.date()): v for d, v in tg["V1"].items()}, open(OUT / "holdings_v1.json", "w"), indent=1)

    # --- figures ---
    fig, ax = plt.subplots(figsize=(10, 5.5))
    v1n = series["H2 V1 (main)"] / series["H2 V1 (main)"].iloc[0]
    for label, eq in series.items():
        # later-starting series begin at the S&P 500's value on their first day, so levels compare
        anchor = (spy / spy.iloc[0]).asof(eq.index[0]) if eq.index[0] > v1n.index[0] + pd.Timedelta(days=10) else 1.0
        w = eq / eq.iloc[0] * anchor
        ax.plot(w.index, w.values, lw=2.4 if "V1" in label else 1.1, ls="--" if "H1" in label else "-", label=label)
    ax.set_yscale("log")
    ax.set_title(f"H2: growth of 1 EUR after {cost:g} bp costs, before tax")
    ax.axvline(pd.Timestamp("2019-01-01"), color="grey", ls=":", lw=1)
    ax.text(pd.Timestamp("2019-02-01"), ax.get_ylim()[0] * 1.05, "2019+: also seen in H1", color="grey", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "equity_curves.png", dpi=140)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(sim_excess, bins=40, color="tab:blue", alpha=0.7)
    ax.axvline(0, color="black")
    ax.axvline(h2b["after_tax_excess"], color="tab:red", ls="--", label="without survivorship haircut")
    ax.axvline(np.median(sim_excess), color="tab:green", label="median of simulations")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(f"After-tax excess CAGR vs MSCI World, {n_sims} survivorship simulations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "survivorship_simulation.png", dpi=140)

    # --- markdown ---
    cols = ["Start", "CAGR", "Volatility", "Sharpe (rf=0)", "Max drawdown", "Excess CAGR", "Tracking error", "Information ratio", "t-stat excess"]
    def fmt(t):
        o = t[cols].copy().astype(object)
        for c in cols[1:]:
            o[c] = t[c].map(lambda v: "" if pd.isna(v) else (f"{v:.2f}" if c in ("Sharpe (rf=0)", "Information ratio", "t-stat excess") else f"{v:+.1%}" if c == "Excess CAGR" else f"{v:.1%}"))
        return o.to_markdown()
    md = ["# H2 results (auto-generated by `scripts/run_h2.py`)\n",
          "Specification: [`docs/preregistration/H2.md`](../../docs/preregistration/H2.md) v1.3. "
          "Tier C evidence: the whole period was seen before H2 was designed.\n",
          "## Performance vs S&P 500 (EUR, after costs, before tax)\n", fmt(tables["full"]), "",
          "## 2019 onwards (already seen in H1; reported, not used for decisions)\n", fmt(tables["2019_onwards_seen"]), "",
          "## Registered criteria\n",
          f"- **H2a** IR vs SPY: V1 {ir_v1:.2f} vs H1 {ir_h1:.2f} ({len(common)} common months). "
          f"90% CI of the difference {lo:+.2f} to {hi:+.2f} -> **{'accepted' if h2a['accepted'] else 'not accepted'}**"
          f"{' (weak evidence)' if h2a['accepted'] and h2a['weak_evidence'] else ''}.",
          f"- **H2b** after-tax CAGR V1 {cagr_v1_tax:.2%} vs URTH {cagr_urth_tax:.2%}; Deflated Sharpe Ratio {dsr:.2f} "
          f"(needs >= 0.90, 13 trials) -> **{'accepted' if h2b['accepted'] else 'not accepted'}**.",
          f"- **Kill 1 (QUAL)** from {kill1['from']}: after-tax CAGR V1 {kill1['after_tax_cagr_v1']:.2%} vs QUAL "
          f"{kill1['after_tax_cagr_qual']:.2%} -> **{'REJECTS H2' if kill1['rejects'] else 'passed'}**.",
          f"- **Kill 2 (FF5 + momentum alpha)** {kill2['alpha_annual']:+.2%} p.a., Newey-West t = {kill2['alpha_t']:.2f} "
          f"(needs >= 2) -> **{'REJECTS H2' if kill2['rejects'] else 'passed'}**. Loadings: {kill2['loadings']}",
          f"- **Kill 3 (survivorship, {n_sims} sims)** median after-tax excess vs URTH {kill3['median_after_tax_excess_vs_urth']:+.2%} "
          f"(5-95%: {kill3['p5_p95_excess'][0]:+.2%} to {kill3['p5_p95_excess'][1]:+.2%}) -> "
          f"**{'REJECTS H2' if kill3['rejects'] else 'passed'}**.",
          f"\n**Verdict: {key['verdict']}.**\n",
          "## After tax and liquidation (CAGR)\n",
          pd.Series(after_tax).map(lambda v: f"{v:.2%}").to_frame("after-tax CAGR").to_markdown(), "",
          "## Diagnostics\n", pd.Series(diag).to_frame("value").to_markdown(), ""]
    (OUT / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({k: v for k, v in key.items() if k != "H2b"} | {"H2b": {k: v for k, v in h2b.items() if k != "trial_monthly_srs"}}, indent=2, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args()
    main(a.rebuild, a.sims)
