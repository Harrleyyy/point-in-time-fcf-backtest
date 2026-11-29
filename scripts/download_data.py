"""Step 1: download all raw data (~15-30 min, mostly SEC requests at <10/s).

Usage:  python scripts/download_data.py
Needs SEC_USER_AGENT in the environment or in .env (see README).
"""
from pitbt import prices, sec, universe
from pitbt.config import load_config
from pitbt.pipeline import norm


def main() -> None:
    cfg = load_config()
    print("1/4 S&P 500 point-in-time membership")
    membership = universe.download_membership()
    tickers = universe.tickers_since(membership, cfg["period"]["start"])
    print(f"    {len(tickers)} tickers were index members at some point since {cfg['period']['start']}")

    print("2/4 SEC ticker -> CIK map")
    client = sec.SecClient()
    tmap = sec.download_ticker_map(client)
    lookup = dict(zip(tmap["ticker"].map(norm), tmap["cik"]))
    ciks = sorted({int(lookup[norm(t)]) for t in tickers if norm(t) in lookup})
    print(f"    {len(ciks)} of {len(tickers)} tickers map to a CIK (the rest no longer trade under that ticker)")

    print("3/4 SEC XBRL company facts + SIC codes")
    sec.download_all(ciks, client)

    print("4/4 Prices, benchmarks, EURUSD")
    prices.download_prices(tickers)
    prices.download_benchmarks(cfg["benchmarks"], cfg["fx"])
    print("done.")


if __name__ == "__main__":
    main()
