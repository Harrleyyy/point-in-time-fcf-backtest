"""Point-in-time fundamental snapshots.

`snapshot(facts, as_of)` answers: "What did an investor know about each company's last two
fiscal years on date `as_of`?" Only facts whose filing date lies strictly before
`as_of - filing_lag_days` are visible. If a number was restated, the investor sees the
most recent version that had been filed by then - never a later one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sec import TAG_PRIORITY

SNAPSHOT_COLUMNS = ["ocf", "capex", "sbc", "debt", "short_debt", "cash", "shares", "revenue"]


def _latest_known(facts: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """One value per (cik, concept, period end): latest filing <= cutoff, best-priority tag."""
    known = facts[facts["filed"] <= cutoff]
    if known.empty:
        return known
    known = known.assign(prio=known["tag"].map(TAG_PRIORITY))
    # latest filing first, then preferred tag
    known = known.sort_values(["cik", "concept", "end", "prio", "filed"], ascending=[True, True, True, True, False])
    # for each tag keep its latest filed value, then the best tag per period
    per_tag = known.drop_duplicates(["cik", "concept", "end", "tag"], keep="first")
    return per_tag.drop_duplicates(["cik", "concept", "end"], keep="first")


def snapshot(
    facts: pd.DataFrame,
    as_of: pd.Timestamp,
    filing_lag_days: int = 1,
    max_staleness_days: int = 550,
) -> pd.DataFrame:
    """Fundamentals known at `as_of`: latest fiscal year (suffix none) and the year before (`_prev`)."""
    as_of = pd.Timestamp(as_of)
    cutoff = as_of - pd.Timedelta(days=filing_lag_days)
    latest = _latest_known(facts, cutoff)
    if latest.empty:
        return pd.DataFrame()

    wide = latest.pivot_table(index=["cik", "end"], columns="concept", values="val", aggfunc="first")
    wide = wide.reindex(columns=SNAPSHOT_COLUMNS)
    filed = latest[latest["concept"] == "ocf"].set_index(["cik", "end"])["filed"]
    wide["filed"] = filed
    wide = wide.reset_index()

    # fiscal year ends are defined by operating cash flow (the core of the strategy)
    fy = wide.dropna(subset=["ocf"]).sort_values(["cik", "end"])
    fy = fy[fy["end"] >= as_of - pd.Timedelta(days=max_staleness_days)]
    if fy.empty:
        return pd.DataFrame()
    cur = fy.groupby("cik").tail(1).set_index("cik")

    # previous fiscal year: a period ending 330-400 days before the current one
    prev_all = wide.dropna(subset=["ocf"]).merge(cur[["end"]].rename(columns={"end": "cur_end"}), left_on="cik", right_index=True)
    gap = (prev_all["cur_end"] - prev_all["end"]).dt.days
    prev = prev_all[gap.between(330, 400)].sort_values("end").groupby("cik").tail(1).set_index("cik")
    prev = prev[SNAPSHOT_COLUMNS].add_suffix("_prev")

    out = cur.join(prev, how="left")
    out["as_of"] = as_of
    return out.reset_index()


def add_metrics(snap: pd.DataFrame) -> pd.DataFrame:
    """Derived metrics. Stock-based compensation is treated as a real cost."""
    s = snap.copy()
    s["sbc"] = s["sbc"].fillna(0.0)
    s["sbc_prev"] = s["sbc_prev"].fillna(0.0)
    s["capex"] = s["capex"].fillna(0.0)
    s["capex_prev"] = s["capex_prev"].fillna(0.0)
    s["fcf"] = s["ocf"] - s["capex"]
    s["fcf_sbc"] = s["fcf"] - s["sbc"]
    s["fcf_sbc_prev"] = s["ocf_prev"] - s["capex_prev"] - s["sbc_prev"]

    s["fcfps"] = s["fcf_sbc"] / s["shares"]
    s["fcfps_prev"] = s["fcf_sbc_prev"] / s["shares_prev"]
    # growth is only meaningful from a positive base; otherwise NaN (fails the filter)
    s["fcfps_growth"] = np.where(s["fcfps_prev"] > 0, s["fcfps"] / s["fcfps_prev"] - 1, np.nan)

    total_debt = s["debt"].fillna(0.0) + s["short_debt"].fillna(0.0)
    s["net_debt"] = total_debt - s["cash"].fillna(0.0)
    s["net_debt_to_fcf"] = np.where(s["fcf_sbc"] > 0, s["net_debt"] / s["fcf_sbc"], np.inf)
    return s
