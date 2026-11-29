"""H2 data: quarterly SEC facts, extra benchmark ETFs and Fama-French factors.

Run after scripts/download_data.py.  Usage:  python scripts/download_data_h2.py
"""
import pandas as pd

from pitbt import french, prices, sec
from pitbt.config import load_config


def main() -> None:
    cfg = load_config()
    print("1/3 SEC XBRL facts incl. 10-Q (same companies as H1)")
    ciks = pd.read_parquet(sec.CIK_INFO_FILE)["cik"].astype(int).tolist()
    sec.download_all_h2(ciks, sec.SecClient())

    print("2/3 benchmark ETFs (adds LRGF)")
    prices.download_benchmarks(cfg["benchmarks"], cfg["fx"])

    print("3/3 Fama-French 5 factors + momentum (US, monthly)")
    for f in french.REGRESSION_FILES.values():
        french.download(f)
    print("done.")


if __name__ == "__main__":
    main()
