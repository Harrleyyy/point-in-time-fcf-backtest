"""Glue: build the point-in-time signal panel and turn parameters into target portfolios."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import sec, universe
from .config import PROCESSED
from .fundamentals import add_metrics, snapshot
from .prices import RAW_PRICES_FILE, SPLITS_FILE, split_factor
from .strategy import Params, select

PANEL_FILE = PROCESSED / "signal_panel.parquet"
COVERAGE_FILE = PROCESSED / "coverage.parquet"

FINANCIAL_SIC = range(6000, 6800)  # banks, insurers, REITs: free cash flow is not meaningful


def rebalance_dates(start: str, end: pd.Timestamp, freq: str = "Q") -> list[pd.Timestamp]:
    alias = {"Q": "QE", "M": "ME", "A": "YE"}[freq]
    return list(pd.date_range(start, end, freq=alias))


def norm(ticker: str) -> str:
    return ticker.upper().replace(".", "-")


@dataclass
class Inputs:
    membership: pd.DataFrame
    tmap: dict
    info: pd.DataFrame
    facts: pd.DataFrame
    raw_prices: pd.DataFrame  # as-traded USD closes
    splits: pd.DataFrame

    @classmethod
    def load(cls) -> "Inputs":
        tmap = pd.read_parquet(sec.TICKER_MAP_FILE)
        return cls(
            membership=universe.load_membership(),
            tmap=dict(zip(tmap["ticker"].map(norm), tmap["cik"])),
            info=pd.read_parquet(sec.CIK_INFO_FILE).set_index("cik"),
            facts=sec.normalize_share_scale(pd.read_parquet(sec.FACTS_FILE)),
            raw_prices=pd.read_parquet(RAW_PRICES_FILE).sort_index(),
            splits=pd.read_parquet(SPLITS_FILE),
        )


def panel_at(d: pd.Timestamp, x: Inputs, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Eligible stocks with point-in-time fundamentals and the as-traded price on date d."""
    pit = cfg["point_in_time"]
    members = universe.members_at(x.membership, d)
    df = pd.DataFrame({"ticker": members})
    df["cik"] = df["ticker"].map(lambda t: x.tmap.get(norm(t)))
    n_cik = int(df["cik"].notna().sum())

    # price known at the signal date (no later than d, not older than 7 days)
    window = x.raw_prices.loc[d - pd.Timedelta(days=7) : d]
    last = window.ffill().iloc[-1] if len(window) else pd.Series(dtype=float)
    df["price"] = df["ticker"].map(last)
    n_price = int(df["price"].notna().sum())

    df = df.dropna(subset=["cik", "price"])
    df["cik"] = df["cik"].astype(int)
    df["sic"] = df["cik"].map(x.info["sic"])
    df = df[~df["sic"].isin(FINANCIAL_SIC)]
    df = df.sort_values("ticker").drop_duplicates("cik")  # GOOG/GOOGL -> one line per company
    n_nonfin = len(df)

    snap = snapshot(x.facts, d, pit["filing_lag_days"], pit["max_staleness_days"])
    if snap.empty:
        return pd.DataFrame(), {}
    df = df.merge(snap, on="cik", how="inner")
    for col in ("shares", "shares_prev"):
        df[col] = sec.fix_share_scale_with_price(df[col], df["price"])
    df = add_metrics(df)
    # share count from the 10-K, brought up to date for splits since it was filed
    # (otherwise a post-split price x pre-split shares makes a fresh splitter look cheap)
    df["shares_now"] = [
        s * split_factor(x.splits, t, f, d) for t, s, f in zip(df["ticker"], df["shares"], df["filed"])
    ]
    df["date"] = d
    cov = {
        "date": d,
        "index_members": len(members),
        "with_sec_cik": n_cik,
        "with_price": n_price,
        "non_financial": n_nonfin,
        "with_fundamentals": len(df),
    }
    return df, cov


def build_panel(cfg: dict, end: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = Inputs.load()
    end = end or x.raw_prices.index.max()
    lag = pd.Timedelta(days=cfg["point_in_time"]["execution_lag_days"])
    rows, coverage = [], []
    for d in rebalance_dates(cfg["period"]["start"], end - lag, cfg["rebalance"]["frequency"]):
        df, cov = panel_at(d, x, cfg)
        if len(df):
            rows.append(df)
            coverage.append(cov)
    panel = pd.concat(rows, ignore_index=True)
    cov = pd.DataFrame(coverage)
    panel.to_parquet(PANEL_FILE, index=False)
    cov.to_parquet(COVERAGE_FILE, index=False)
    return panel, cov


def targets_for(panel: pd.DataFrame, p: Params) -> dict[pd.Timestamp, list[str]]:
    return {d: select(g, p) for d, g in panel.groupby("date")}


def universe_targets(panel: pd.DataFrame) -> dict[pd.Timestamp, list[str]]:
    """Equal weight of the whole eligible universe - same data, same biases, no selection."""
    return {d: sorted(g["ticker"]) for d, g in panel.groupby("date")}
