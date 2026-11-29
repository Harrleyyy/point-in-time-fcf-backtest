"""The stock selection rules. Pure functions of point-in-time data -> testable."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Params:
    top_n: int = 30
    max_net_debt_to_fcf: float = 3.0
    min_fcf_after_sbc: float = 0.0
    min_fcf_per_share_growth: float = 0.0
    method: str = "fcf_yield"  # or "composite"

    def label(self) -> str:
        return f"{self.method}|top{self.top_n}|nd/fcf<{self.max_net_debt_to_fcf:g}"


def apply_filters(m: pd.DataFrame, p: Params) -> pd.DataFrame:
    ok = (
        (m["fcf_sbc"] > p.min_fcf_after_sbc)
        & (m["net_debt_to_fcf"] < p.max_net_debt_to_fcf)
        & (m["fcfps_growth"] > p.min_fcf_per_share_growth)
        & m["shares"].gt(0)
        & m["price"].gt(0)
    )
    return m[ok]


def select(metrics: pd.DataFrame, p: Params) -> list[str]:
    """`metrics` has one row per eligible ticker with fundamentals and the signal-date price."""
    m = metrics.copy()
    shares = m["shares_now"] if "shares_now" in m else m["shares"]
    m["mcap"] = m["price"] * shares
    m["fcf_yield"] = m["fcf_sbc"] / m["mcap"]
    m = apply_filters(m, p)
    if m.empty:
        return []
    if p.method == "fcf_yield":
        score = m["fcf_yield"]
    elif p.method == "composite":
        score = m["fcf_yield"].rank(pct=True) + m["fcfps_growth"].rank(pct=True)
    else:
        raise ValueError(f"unknown ranking method {p.method}")
    m = m.assign(score=score.replace([np.inf, -np.inf], np.nan)).dropna(subset=["score"])
    # deterministic tie-break by ticker
    m = m.sort_values(["score", "ticker"], ascending=[False, True])
    return m["ticker"].head(p.top_n).tolist()
