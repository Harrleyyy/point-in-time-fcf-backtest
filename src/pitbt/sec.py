"""Download and condense SEC EDGAR XBRL "company facts".

Every XBRL fact in EDGAR carries the date its filing was *filed*. That date is the key to a
backtest without look-ahead bias: a number may only be used once it was public. Restated
numbers appear as additional facts with a later filing date, so the original and the
restated value are both preserved.

API docs: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import PROCESSED, RAW, sec_user_agent

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# Concepts we need, in order of preference. The first available tag wins per fiscal period.
CONCEPTS: dict[str, list[str]] = {
    "ocf": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
    ],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtLongtermAndShorttermCombinedAmount"],
    "short_debt": ["ShortTermBorrowings", "CommercialPaper"],
    "cash": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "Cash",
    ],
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
    "revenue": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
    ],
}
FLOW_CONCEPTS = {"ocf", "capex", "sbc", "shares", "revenue"}  # duration facts (one fiscal year)
TAG_TO_CONCEPT = {tag: c for c, tags in CONCEPTS.items() for tag in tags}
TAG_PRIORITY = {tag: i for tags in CONCEPTS.values() for i, tag in enumerate(tags)}

FACTS_FILE = PROCESSED / "fundamentals_long.parquet"
CIK_INFO_FILE = PROCESSED / "cik_info.parquet"
TICKER_MAP_FILE = PROCESSED / "sec_ticker_map.parquet"


class SecClient:
    """Tiny client that respects the SEC limit of 10 requests per second."""

    def __init__(self, min_interval: float = 0.125):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": sec_user_agent(), "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self._last = 0.0

    def get_json(self, url: str, retries: int = 4) -> dict | None:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            resp = self.session.get(url, timeout=60)
            if resp.status_code == 404:
                return None
            if resp.status_code in (429, 503):
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"SEC request failed repeatedly: {url}")


def download_ticker_map(client: SecClient) -> pd.DataFrame:
    """Current ticker -> CIK map. Note: only covers companies with a ticker TODAY."""
    data = client.get_json(TICKER_MAP_URL)
    df = pd.DataFrame(data.values()).rename(columns={"cik_str": "cik"})
    df["ticker"] = df["ticker"].str.upper()
    df = df.drop_duplicates("ticker")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TICKER_MAP_FILE, index=False)
    return df


def extract_facts(companyfacts: dict) -> pd.DataFrame:
    """Flatten the relevant us-gaap facts of one company into a long table.

    Keeps only facts from annual reports (10-K, 10-K/A, 20-F/40-F are ignored on purpose:
    the universe is US large caps). Flow concepts are restricted to ~1-year durations.
    """
    cik = int(companyfacts["cik"])
    usgaap = companyfacts.get("facts", {}).get("us-gaap", {})
    rows = []
    for tag, concept in TAG_TO_CONCEPT.items():
        node = usgaap.get(tag)
        if not node:
            continue
        unit = "shares" if concept == "shares" else "USD"
        for f in node.get("units", {}).get(unit, []):
            form = f.get("form", "")
            if not form.startswith("10-K"):
                continue
            rows.append(
                {
                    "cik": cik,
                    "concept": concept,
                    "tag": tag,
                    "start": f.get("start"),
                    "end": f["end"],
                    "val": float(f["val"]),
                    "filed": f["filed"],
                    "form": form,
                    "accn": f.get("accn"),
                }
            )
    if not rows:
        return pd.DataFrame(columns=["cik", "concept", "tag", "start", "end", "val", "filed", "form", "accn"])
    df = pd.DataFrame(rows)
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    is_flow = df["concept"].isin(FLOW_CONCEPTS)
    duration = (df["end"] - df["start"]).dt.days
    annual_flow = is_flow & duration.between(350, 380)
    instant = ~is_flow & df["start"].isna()
    return df[annual_flow | instant].reset_index(drop=True)


# ---------------------------------------------------------------------------------------
# H2: quarterly data (10-K and 10-Q), more concepts, all durations
# ---------------------------------------------------------------------------------------
CONCEPTS_H2: dict[str, list[str]] = {
    **CONCEPTS,
    "ebit": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "assets": ["Assets"],
}
FLOW_CONCEPTS_H2 = FLOW_CONCEPTS | {"ebit", "gross_profit", "cogs"}
TAG_TO_CONCEPT_H2 = {tag: c for c, tags in CONCEPTS_H2.items() for tag in tags}
TAG_PRIORITY_H2 = {tag: i for tags in CONCEPTS_H2.values() for i, tag in enumerate(tags)}
FACTS_H2_FILE = PROCESSED / "fundamentals_h2_long.parquet"


def extract_facts_h2(companyfacts: dict) -> pd.DataFrame:
    """Like extract_facts, but keeps 10-Q filings and every duration (quarters, year-to-date)."""
    cik = int(companyfacts["cik"])
    usgaap = companyfacts.get("facts", {}).get("us-gaap", {})
    rows = []
    for tag, concept in TAG_TO_CONCEPT_H2.items():
        node = usgaap.get(tag)
        if not node:
            continue
        unit = "shares" if concept == "shares" else "USD"
        for f in node.get("units", {}).get(unit, []):
            form = f.get("form", "")
            if not (form.startswith("10-K") or form.startswith("10-Q")):
                continue
            rows.append((cik, concept, tag, f.get("start"), f["end"], float(f["val"]), f["filed"], form))
    cols = ["cik", "concept", "tag", "start", "end", "val", "filed", "form"]
    df = pd.DataFrame(rows, columns=cols)
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col])
    is_flow = df["concept"].isin(FLOW_CONCEPTS_H2)
    keep = (is_flow & df["start"].notna()) | (~is_flow & df["start"].isna())
    return df[keep].drop_duplicates(["concept", "tag", "start", "end", "filed", "val"]).reset_index(drop=True)


def download_all_h2(ciks: list[int], client: SecClient, cache_dir: Path | None = None) -> None:
    cache_dir = cache_dir or RAW / "sec_h2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, cik in enumerate(sorted(set(ciks)), 1):
        part = cache_dir / f"{cik}.parquet"
        if not part.exists():
            facts = client.get_json(FACTS_URL.format(cik=cik))
            df = extract_facts_h2(facts) if facts else extract_facts_h2({"cik": cik, "facts": {}})
            df.to_parquet(part, index=False)
        frames.append(pd.read_parquet(part))
        if i % 100 == 0:
            print(f"  SEC (H2): {i}/{len(set(ciks))} companies")
    pd.concat([f for f in frames if len(f)], ignore_index=True).to_parquet(FACTS_H2_FILE, index=False)


def normalize_share_scale(facts: pd.DataFrame) -> pd.DataFrame:
    """Repair share counts reported in thousands or millions instead of units.

    Some filings tag e.g. 351.8 (meaning 351.8 million) - PACCAR 2019, McDonald's from 2024.
    A share fact that is off from the company's median share count by a factor of ~300 or
    more is rescaled by the nearest power of 1,000. Companies that report in thousands
    consistently are caught later by `fix_share_scale_with_price`.
    """
    f = facts.copy()
    m = (f["concept"] == "shares") & (f["val"] > 0)
    logv = np.log10(f.loc[m, "val"])
    med = logv.groupby(f.loc[m, "cik"]).transform("median")
    diff = med - logv
    # only deviations of ~300x or more: stock splits (NVDA: 40:1 since 2021) must not trigger it
    k = np.where(diff.abs() > 2.5, np.round(diff / 3), 0.0)
    f.loc[m, "val"] = f.loc[m, "val"] * (1000.0 ** k)
    return f


def fix_share_scale_with_price(shares: pd.Series, price: pd.Series, floor: float = 2e8) -> pd.Series:
    """An implied market cap below ~$200m is implausibly small for an S&P 500 member, so the
    share count is assumed to be in thousands (or millions): multiply by 1,000 until the
    implied market cap clears the floor. (Heuristic, not verified against historical index data.)"""
    s = shares.astype(float).copy()
    for _ in range(2):
        low = (s * price < floor) & (s > 0)
        s[low] = s[low] * 1000
    return s


def download_all(ciks: list[int], client: SecClient, cache_dir: Path | None = None) -> None:
    """Download company facts + submissions (for the SIC industry code) for all CIKs."""
    cache_dir = cache_dir or RAW / "sec"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames, infos = [], []
    for i, cik in enumerate(sorted(set(ciks)), 1):
        part = cache_dir / f"{cik}.parquet"
        info_part = cache_dir / f"{cik}_info.json"
        if not part.exists():
            facts = client.get_json(FACTS_URL.format(cik=cik))
            df = extract_facts(facts) if facts else extract_facts({"cik": cik, "facts": {}})
            df.to_parquet(part, index=False)
        if not info_part.exists():
            sub = client.get_json(SUBMISSIONS_URL.format(cik=cik)) or {}
            info = {"cik": cik, "name": sub.get("name"), "sic": sub.get("sic"), "tickers": sub.get("tickers", [])}
            info_part.write_text(json.dumps(info), encoding="utf-8")
        frames.append(pd.read_parquet(part))
        infos.append(json.loads(info_part.read_text(encoding="utf-8")))
        if i % 50 == 0:
            print(f"  SEC: {i}/{len(set(ciks))} companies")
    facts = pd.concat([f for f in frames if len(f)], ignore_index=True)
    facts.to_parquet(FACTS_FILE, index=False)
    info = pd.DataFrame(infos)
    info["sic"] = pd.to_numeric(info["sic"], errors="coerce")
    info["tickers"] = info["tickers"].apply(lambda t: ",".join(t) if isinstance(t, list) else "")
    info.to_parquet(CIK_INFO_FILE, index=False)
