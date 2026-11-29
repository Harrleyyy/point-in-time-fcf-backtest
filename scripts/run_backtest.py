"""Step 2: build the point-in-time panel, select parameters in-sample, evaluate out-of-sample.

Usage:  python scripts/run_backtest.py [--rebuild]
Writes tables and figures to results/ and a generated report to results/RESULTS.md.
"""
from __future__ import annotations

import argparse
import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pitbt import backtest, metrics
from pitbt.config import RESULTS, load_config
from pitbt.pipeline import COVERAGE_FILE, PANEL_FILE, build_panel, targets_for, universe_targets
from pitbt.prices import load_prices_eur
from pitbt.strategy import Params

PCT = ["CAGR", "Volatility", "Max drawdown", "Excess CAGR", "Tracking error", "Hit rate vs bench"]


def window(eq: pd.Series, start=None, end=None) -> pd.Series:
    s = eq.loc[start:end] if (start or end) else eq
    return s / s.iloc[0]


def fmt_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().astype(object)
    for c in out.columns:
        if c in PCT:
            out[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}" if "Excess" in c else f"{v:.1%}")
        elif c == "Start":
            continue
        elif c == "Months":
            out[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{int(v)}")
        else:
            out[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return out


def main(rebuild: bool) -> None:
    cfg = load_config()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)

    if rebuild or not PANEL_FILE.exists():
        print("building point-in-time panel ...")
        panel, coverage = build_panel(cfg)
    else:
        panel, coverage = pd.read_parquet(PANEL_FILE), pd.read_parquet(COVERAGE_FILE)
    stocks_eur, bench_eur = load_prices_eur()
    if cfg["period"]["end"]:
        stocks_eur = stocks_eur.loc[: cfg["period"]["end"]]
        bench_eur = bench_eur.loc[: cfg["period"]["end"]]

    is_end = pd.Timestamp(cfg["period"]["in_sample_end"])
    lag = cfg["point_in_time"]["execution_lag_days"]
    cost = cfg["costs"]["trade_cost_bps"]
    tax_rate = cfg["tax"]["rate"]
    world = cfg["benchmarks"]["msci_world"]
    first_signal = panel["date"].min()

    def etf(sym: str, taxed: bool) -> backtest.Result:
        start = max(first_signal, bench_eur[sym].first_valid_index())
        return backtest.buy_and_hold_etf(
            bench_eur[sym], start, cost, tax_rate if taxed else 0.0, cfg["tax"]["etf_partial_exemption"], execution_lag=lag
        )

    world_eq = etf(world, False).equity

    # ---------- 1) parameter grid: choose on IN-SAMPLE data only ----------
    f, r = cfg["filters"], cfg["ranking"]
    baseline = Params(r["top_n"], f["max_net_debt_to_fcf"], f["min_fcf_after_sbc"], f["min_fcf_per_share_growth"], r["method"])
    grid = [baseline] + [
        Params(n, nd, f["min_fcf_after_sbc"], f["min_fcf_per_share_growth"], m)
        for n, nd, m in itertools.product(cfg["grid"]["top_n"], cfg["grid"]["max_net_debt_to_fcf"], cfg["grid"]["method"])
    ]
    grid_rows, runs = [], {}
    for p in grid:
        res = backtest.run(stocks_eur, targets_for(panel, p), cost_bps=cost, tax_rate=0.0, execution_lag=lag)
        runs[p] = res
        is_stats = metrics.summary(window(res.equity, end=is_end), world_eq.loc[:is_end])
        oos_stats = metrics.summary(window(res.equity, start=is_end), world_eq.loc[is_end:])
        grid_rows.append(
            {
                "config": p.label() + (" (pre-registered)" if p == baseline else ""),
                "IS excess CAGR": is_stats["Excess CAGR"],
                "IS info ratio": is_stats["Information ratio"],
                "OOS excess CAGR": oos_stats["Excess CAGR"],
                "OOS info ratio": oos_stats["Information ratio"],
            }
        )
        print(f"  {p.label():40s} IS IR {is_stats['Information ratio']:+.2f}  OOS IR {oos_stats['Information ratio']:+.2f}")
    grid_df = pd.DataFrame(grid_rows)
    best_idx = int(grid_df["IS info ratio"].idxmax())
    chosen = grid[best_idx]
    grid_df["chosen in-sample"] = ["yes" if i == best_idx else "" for i in range(len(grid))]
    grid_df.to_csv(RESULTS / "grid_search.csv", index=False)
    n_trials = len(grid)

    # ---------- 2) full evaluation of the chosen config ----------
    strat_pre = runs[chosen]
    strat_tax = backtest.run(stocks_eur, targets_for(panel, chosen), cost_bps=cost, tax_rate=tax_rate, execution_lag=lag)
    uni_pre = backtest.run(stocks_eur, universe_targets(panel), cost_bps=cost, tax_rate=0.0, execution_lag=lag)

    series = {
        "Strategy (chosen config)": strat_pre.equity,
        "Universe equal-weight (same data)": uni_pre.equity,
        "MSCI World (URTH)": world_eq,
        "S&P 500 (SPY)": etf(cfg["benchmarks"]["sp500"], False).equity,
        "S&P 500 equal-weight (RSP)": etf(cfg["benchmarks"]["sp500_equal_weight"], False).equity,
        "USA Quality factor (QUAL)": etf(cfg["benchmarks"]["quality_factor"], False).equity,
    }

    tables = {}
    for name, (start, end) in {"full": (None, None), "in_sample": (None, is_end), "out_of_sample": (is_end, None)}.items():
        rows = {}
        for label, eq in series.items():
            w = window(eq, start, end)
            rows[label] = metrics.summary(w, world_eq.loc[w.index[0] : w.index[-1]]) if label != "MSCI World (URTH)" else metrics.summary(w)
            rows[label]["Start"] = w.index[0].date().isoformat()
        tables[name] = pd.DataFrame(rows).T
        tables[name].to_csv(RESULTS / f"performance_{name}.csv")

    # significance of the out-of-sample excess return
    oos = window(strat_pre.equity, start=is_end)
    r_s = metrics.monthly_returns(oos)
    r_b = metrics.monthly_returns(world_eq.loc[oos.index[0] :])
    ci = metrics.bootstrap_excess_cagr(r_s, r_b)
    oos_uni = window(uni_pre.equity, start=is_end)
    sel_t = metrics.t_stat((r_s - metrics.monthly_returns(oos_uni)).dropna())

    # after costs AND taxes, after liquidation (EUR 100k start, same start date)
    world_tax = etf(world, True)
    years = (strat_tax.equity.index[-1] - strat_tax.equity.index[0]).days / 365.25
    after_tax = pd.DataFrame(
        {
            "Final value (EUR, from 100k)": {
                "Strategy, pre-tax": strat_pre.final_after_liquidation,
                "Strategy, after German tax": strat_tax.final_after_liquidation,
                "MSCI World ETF, pre-tax": etf(world, False).final_after_liquidation,
                "MSCI World ETF, after German tax": world_tax.final_after_liquidation,
            }
        }
    )
    after_tax["CAGR"] = (after_tax.iloc[:, 0] / 100_000) ** (1 / years) - 1
    after_tax.to_csv(RESULTS / "after_tax.csv")

    coverage.to_csv(RESULTS / "data_coverage.csv", index=False)
    pd.Series({str(k.date()): v for k, v in strat_pre.holdings.items()}).to_json(RESULTS / "holdings_chosen.json", indent=1)

    # ---------- 3) figures ----------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for label, eq in series.items():
        w = window(eq, start=max(eq.index[0], world_eq.index[0]))
        ax.plot(w.index, w.values, lw=2.2 if "Strategy" in label else 1.2, label=label)
    ax.axvline(is_end, color="grey", ls="--", lw=1)
    ax.text(is_end, ax.get_ylim()[1] * 0.95, "  out-of-sample →", color="grey", va="top")
    ax.set_yscale("log")
    ax.set_title(f"Growth of 1 EUR, after {cost:g} bp trading costs, before tax")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "equity_curves.png", dpi=140)

    fig, ax = plt.subplots(figsize=(10, 4))
    m_s = metrics.monthly_returns(strat_pre.equity)
    m_w = metrics.monthly_returns(world_eq).reindex(m_s.index)
    roll = ((1 + m_s).rolling(36).apply(lambda x: x.prod()) ** (1 / 3) - (1 + m_w).rolling(36).apply(lambda x: x.prod()) ** (1 / 3))
    ax.fill_between(roll.index, roll.values, 0, where=roll.values >= 0, color="tab:green", alpha=0.5)
    ax.fill_between(roll.index, roll.values, 0, where=roll.values < 0, color="tab:red", alpha=0.5)
    ax.axvline(is_end, color="grey", ls="--", lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Rolling 3-year annualised return: strategy minus MSCI World")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "rolling_excess.png", dpi=140)

    fig, ax = plt.subplots(figsize=(10, 4))
    cov = coverage.set_index("date")
    for c in ["index_members", "with_sec_cik", "with_price", "with_fundamentals"]:
        ax.plot(cov.index, cov[c], label=c)
    ax.set_title("Data coverage per rebalance date (the gap = survivorship / mapping loss)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "figures" / "data_coverage.png", dpi=140)

    # ---------- 4) machine-readable key numbers + markdown report ----------
    oos_row = tables["out_of_sample"].loc["Strategy (chosen config)"]
    key = {
        "chosen_config": chosen.label(),
        "n_configs_tested": n_trials,
        "oos_start": str(oos.index[0].date()),
        "oos_end": str(oos.index[-1].date()),
        "oos_excess_cagr_vs_msci_world": float(oos_row["Excess CAGR"]),
        "oos_excess_cagr_95ci": ci,
        "oos_t_stat_vs_msci_world": float(oos_row["t-stat excess"]),
        "oos_t_stat_vs_universe_ew": sel_t,
        "t_hurdle_bonferroni": metrics.harvey_hurdle(n_trials),
        "avg_one_way_turnover_per_rebalance": float(strat_pre.turnover.mean()),
        "avg_coverage_with_fundamentals_vs_members": float((cov["with_fundamentals"] / cov["index_members"]).mean()),
    }
    (RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=2), encoding="utf-8")

    cols = ["Start", "CAGR", "Volatility", "Sharpe (rf=0)", "Max drawdown", "Excess CAGR", "Tracking error", "Information ratio", "t-stat excess"]
    md = ["# Results (auto-generated by `scripts/run_backtest.py`)\n"]
    md.append(f"Chosen configuration (best in-sample information ratio of {n_trials} tried): **`{chosen.label()}`**\n")
    for name, title in [("out_of_sample", "Out-of-sample"), ("in_sample", "In-sample"), ("full", "Full period")]:
        md.append(f"## {title} (EUR, after costs, before tax)\n")
        md.append(fmt_table(tables[name][cols]).to_markdown() + "\n")
    md.append("## Parameter grid (selection used in-sample columns only)\n")
    g = grid_df.copy()
    for c in ["IS excess CAGR", "OOS excess CAGR"]:
        g[c] = g[c].map(lambda v: f"{v:+.1%}")
    for c in ["IS info ratio", "OOS info ratio"]:
        g[c] = g[c].map(lambda v: f"{v:+.2f}")
    md.append(g.to_markdown(index=False) + "\n")
    md.append("## After German tax, after liquidation\n")
    at = pd.DataFrame(
        {
            after_tax.columns[0]: after_tax.iloc[:, 0].map(lambda v: f"{v:,.0f}"),
            "CAGR": after_tax["CAGR"].map(lambda v: f"{v:.2%}"),
        }
    )
    md.append(at.to_markdown() + "\n")
    md.append("## Significance\n")
    md.append(
        f"- OOS excess CAGR vs MSCI World: {key['oos_excess_cagr_vs_msci_world']:+.2%} "
        f"(95% block-bootstrap CI {ci[0]:+.2%} to {ci[1]:+.2%})\n"
        f"- OOS Newey-West t-stat vs MSCI World: {key['oos_t_stat_vs_msci_world']:.2f}; "
        f"vs equal-weight universe (pure selection effect): {sel_t:.2f}\n"
        f"- Hurdle for {n_trials} tried configurations (Bonferroni, 5%): t > {key['t_hurdle_bonferroni']:.2f}; "
        f"Harvey-Liu-Zhu rule of thumb: t > 3.0\n"
        f"- Average one-way turnover per rebalance: {key['avg_one_way_turnover_per_rebalance']:.0%}\n"
        f"- Average share of index members with usable data: {key['avg_coverage_with_fundamentals_vs_members']:.0%}\n"
    )
    (RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="rebuild the point-in-time panel from processed data")
    main(ap.parse_args().rebuild)
