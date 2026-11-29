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
