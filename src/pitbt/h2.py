"""H2: value + quality + momentum with a holding buffer (docs/preregistration/H2.md).

All functions only see data that was public on the signal date:
* fundamentals: facts filed before `signal date - filing_lag_days`
* prices: closes on or before the signal date
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .prices import split_factor
from .sec import TAG_PRIORITY_H2, fix_share_scale_with_price

DAY = pd.Timedelta(days=1)

# ---------------------------------------------------------------------------------------
# Sector groups (pre-registration §3.5): SIC ranges, first match wins
# ---------------------------------------------------------------------------------------
SECTOR_GROUPS: list[tuple[str, list[tuple[int, int]]]] = [
    ("Energy & mining", [(1000, 1499), (2900, 2999)]),
    ("Consumer staples", [(2000, 2199), (2840, 2844)]),
    ("Health care", [(2830, 2836), (3840, 3851), (8000, 8099)]),
    ("Technology hardware", [(3570, 3579), (3660, 3679)]),
    ("Telecom & media", [(4800, 4899), (2700, 2799), (7800, 7899)]),
    ("Construction & materials", [(1500, 1799), (2400, 2499), (2600, 2699), (3200, 3399)]),
    ("Chemicals & other manufacturing", [(2200, 2399), (2500, 2599), (2800, 2829), (2837, 2839), (2845, 2899),
                                         (3000, 3199), (3400, 3569), (3580, 3659), (3680, 3829), (3852, 3999)]),
    ("Transport & utilities", [(4000, 4799), (4900, 4999)]),
    ("Trade", [(5000, 5999)]),
    ("Software & services", [(7000, 7799), (7900, 7999), (8100, 8999)]),
]


def sector_group(sic) -> str:
    if sic is None or pd.isna(sic):
        return "Other"
    sic = int(sic)
    for name, ranges in SECTOR_GROUPS:
        if any(lo <= sic <= hi for lo, hi in ranges):
            return name
    return "Other"


# ---------------------------------------------------------------------------------------
# Point-in-time fundamentals with trailing-twelve-month (TTM) flows
# ---------------------------------------------------------------------------------------
def latest_known(facts: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One value per (cik, concept, start, end): best-priority tag, latest filing <= cutoff."""
    k = facts[facts["filed"] <= cutoff]
    k = k.assign(prio=k["tag"].map(TAG_PRIORITY_H2))
    k = k.sort_values(["prio", "filed"], ascending=[True, False])
    return k.drop_duplicates(["cik", "concept", "start", "end"], keep="first")


def ttm(records: pd.DataFrame) -> tuple[float, pd.Timestamp, pd.Timestamp] | None:
    """TTM value of one flow concept for one company.

    records: columns start, end, val, filed (already point-in-time).
    TTM = last fiscal year + current year-to-date - prior-year year-to-date.
    Falls back to the last fiscal year. Returns (value, period end, filed) or None.
    """
    if records.empty:
        return None
    dur = (records["end"] - records["start"]).dt.days
    annual = records[dur.between(350, 380)]
    usable = records[dur >= 80]
    if usable.empty:
        return None
    e = usable["end"].max()
    a_at_e = annual[annual["end"] == e]
    if len(a_at_e):
        r = a_at_e.iloc[0]
        return float(r["val"]), r["end"], r["filed"]
    prior_annual = annual[annual["end"] < e]
    if len(prior_annual):
        fy = prior_annual.loc[prior_annual["end"].idxmax()]
        ytd = usable[(usable["end"] == e) & ((usable["start"] - (fy["end"] + DAY)).abs() <= pd.Timedelta(days=10))]
        if len(ytd):
            y = ytd.iloc[0]
            ydur = (y["end"] - y["start"]).days
            prev = records[
                ((records["end"] - (e - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=10))
                & (((records["end"] - records["start"]).dt.days - ydur).abs() <= 15)
            ]
            if len(prev):
                return float(fy["val"] + y["val"] - prev.iloc[0]["val"]), e, y["filed"]
        return float(fy["val"]), fy["end"], fy["filed"]
    return None


def latest_instant(records: pd.DataFrame) -> float:
    if records.empty:
        return np.nan
    return float(records.loc[records["end"].idxmax(), "val"])


def shares_now_and_prev(records: pd.DataFrame) -> tuple[float, float, pd.Timestamp, pd.Timestamp] | None:
    """Diluted weighted shares of the latest period and of the same period one year earlier."""
    if records.empty:
        return None
    r = records.assign(dur=(records["end"] - records["start"]).dt.days)
    r = r[r["dur"] >= 80]
    if r.empty:
        return None
    e = r["end"].max()
    cur = r[r["end"] == e].sort_values("dur").iloc[0]  # shortest period = most recent count
    prev = r[((r["end"] - (e - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=10)) & ((r["dur"] - cur["dur"]).abs() <= 15)]
    if prev.empty:
        return float(cur["val"]), np.nan, cur["filed"], pd.NaT
    p = prev.iloc[0]
    return float(cur["val"]), float(p["val"]), cur["filed"], p["filed"]


def fundamentals_at(facts: pd.DataFrame, d: pd.Timestamp, lag_days: int = 1, max_stale: int = 550) -> pd.DataFrame:
    """One row per CIK with TTM flows, latest balance sheet and share counts known at d."""
    cutoff = d - pd.Timedelta(days=lag_days)
    stale = d - pd.Timedelta(days=max_stale)
    known = latest_known(facts, cutoff)
    known = known[known["end"] >= stale - pd.Timedelta(days=400)]  # keep prior-year periods for TTM
    out = []
    for cik, g in known.groupby("cik", sort=False):
        row: dict = {"cik": cik}
        by = {c: x for c, x in g.groupby("concept", sort=False)}
        for c in ("ocf", "capex", "sbc", "ebit", "gross_profit", "revenue", "cogs"):
            res = ttm(by[c]) if c in by else None
            row[c] = res[0] if res and res[1] >= stale else np.nan
            if c == "ocf":
                row["ocf_end"] = res[1] if res else pd.NaT
        for c in ("debt", "short_debt", "cash", "assets"):
            x = by.get(c)
            row[c] = latest_instant(x[x["end"] >= stale]) if x is not None else np.nan
        sh = shares_now_and_prev(by["shares"]) if "shares" in by else None
        if sh:
            row["shares"], row["shares_prev"], row["shares_filed"], row["shares_prev_filed"] = sh
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------
# Signals and score
# ---------------------------------------------------------------------------------------
THEMES = {
    "value": ["fcf_yield", "ebit_ev"],
    "quality": ["gross_profitability", "net_issuance"],
    "momentum": ["mom_12_1"],
}


def add_signals(df: pd.DataFrame, splits: pd.DataFrame, d: pd.Timestamp) -> pd.DataFrame:
    """df: one row per stock with fundamentals, `ticker`, as-traded `price` and `mom_12_1`."""
    s = df.copy()
    for col in ("shares", "shares_prev"):
        s[col] = fix_share_scale_with_price(s[col], s["price"])
    s.loc[s["shares_prev"] <= 0, "shares_prev"] = np.nan
    s["shares_now"] = [
        sh * split_factor(splits, t, f, d) if pd.notna(sh) else np.nan
        for t, sh, f in zip(s["ticker"], s["shares"], s["shares_filed"])
    ]
    prev_adj = [
        sp * split_factor(splits, t, pf, f) if pd.notna(sp) and pd.notna(pf) else np.nan
        for t, sp, pf, f in zip(s["ticker"], s["shares_prev"], s["shares_prev_filed"], s["shares_filed"])
    ]
    s["mcap"] = s["price"] * s["shares_now"]
    s.loc[s["mcap"] <= 0, "mcap"] = np.nan
    fcf = s["ocf"] - s["capex"].fillna(0) - s["sbc"].fillna(0)
    s["fcf_yield"] = fcf / s["mcap"]
    ev = s["mcap"] + s["debt"].fillna(0) + s["short_debt"].fillna(0) - s["cash"].fillna(0)
    s["ebit_ev"] = np.where(ev > 0, s["ebit"] / ev, np.nan)
    gp = s["gross_profit"].fillna(s["revenue"] - s["cogs"])
    s["gross_profitability"] = np.where(s["assets"] > 0, gp / s["assets"], np.nan)
    s["net_issuance"] = -(s["shares"] / pd.Series(prev_adj, index=s.index) - 1)
    return s


def score(s: pd.DataFrame, themes: list[str]) -> pd.Series:
    """Equal-weight mean of theme scores; a theme score is the mean of available percentile ranks.
    Stocks with a whole theme missing get NaN (excluded)."""
    theme_scores = []
    for t in themes:
        ranks = pd.concat([s[m].rank(pct=True) for m in THEMES[t]], axis=1)
        theme_scores.append(ranks.mean(axis=1, skipna=True))
    return pd.concat(theme_scores, axis=1).mean(axis=1, skipna=False)


# ---------------------------------------------------------------------------------------
# Portfolio construction: sector cap + buffer
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class H2Params:
    name: str = "V1"
    themes: tuple[str, ...] = ("value", "quality", "momentum")
    top_n: int = 40
    buffer_n: int = 80
    sector_cap_share: float = 0.25
    months: tuple[int, ...] = (3,)  # signal at the end of these months


def capped_list(order: list[str], sectors: dict[str, str], n: int, cap: int, start: list[str] | None = None) -> list[str]:
    out = list(start or [])
    counts = Counter(sectors.get(t, "Other") for t in out)
    for t in order:
        if len(out) >= n:
            break
        if t in out or counts[sectors.get(t, "Other")] >= cap:
            continue
        out.append(t)
        counts[sectors.get(t, "Other")] += 1
    return out


def build_portfolio(scores: pd.Series, sectors: dict[str, str], held: list[str], p: H2Params) -> list[str]:
    """Keep held stocks that are within the sector-capped top `buffer_n`; fill the rest with the
    best-ranked new stocks, respecting the sector cap of the `top_n` portfolio."""
    s = scores.dropna()
    order = sorted(s.index, key=lambda t: (-s[t], t))
    cap_buffer = int(p.buffer_n * p.sector_cap_share)
    cap_port = int(p.top_n * p.sector_cap_share)
    buffer_set = set(capped_list(order, sectors, p.buffer_n, cap_buffer))
    keep = [t for t in held if t in buffer_set]
    keep = sorted(keep, key=lambda t: (-s[t], t))[: p.top_n]
    return capped_list(order, sectors, p.top_n, cap_port, start=keep)
