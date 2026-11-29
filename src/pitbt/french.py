"""Kenneth French Data Library: download and parse monthly portfolio returns.

https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
Each CSV holds several blocks (value-weighted monthly, equal-weighted monthly, annual, ...).
We always use the FIRST block: value-weighted monthly returns, in percent.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from .config import RAW

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"

# region -> {leg: (file, column selector)}
FILES = {
    "US": {
        "value_cfp": "6_Portfolios_ME_CFP_2x3_CSV.zip",
        "value_bm": "6_Portfolios_2x3_CSV.zip",
        "quality_op": "6_Portfolios_ME_OP_2x3_CSV.zip",
        "momentum": "6_Portfolios_ME_Prior_12_2_CSV.zip",
        "factors": "F-F_Research_Data_Factors_CSV.zip",
    },
    "Developed ex US": {
        "value_bm": "Developed_ex_US_6_Portfolios_ME_BE-ME_CSV.zip",
        "quality_op": "Developed_ex_US_6_Portfolios_ME_OP_CSV.zip",
        "momentum": "Developed_ex_US_6_Portfolios_ME_Prior_12_2_CSV.zip",
        "factors": "Developed_ex_US_3_Factors_CSV.zip",
    },
}


REGRESSION_FILES = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
}


def load_ff5_mom() -> pd.DataFrame:
    """US monthly factors (decimal): Mkt-RF, SMB, HML, RMW, CMA, RF, Mom."""
    ff5 = parse_first_monthly_block(download(REGRESSION_FILES["ff5"]))
    mom = parse_first_monthly_block(download(REGRESSION_FILES["mom"]))
    mom.columns = ["Mom"]
    return ff5.join(mom, how="inner")


def parse_first_monthly_block(text: str) -> pd.DataFrame:
    """Parse the first block of YYYYMM rows. Returns decimal returns (not percent)."""
    lines = text.splitlines()
    header, rows = None, []
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.split(",")]
        is_data = len(cells[0]) == 6 and cells[0].isdigit()
        if is_data:
            if header is None:
                header = [c.strip() for c in lines[i - 1].split(",")]
            rows.append(cells)
        elif rows:
            break  # end of the first block
    if not rows:
        raise ValueError("no monthly data block found")
    cols = header[1:] if len(header) == len(rows[0]) else [f"c{j}" for j in range(1, len(rows[0]))]
    df = pd.DataFrame([r[1:] for r in rows], columns=cols, index=[r[0] for r in rows]).astype(float)
    df = df.replace([-99.99, -999], np.nan) / 100.0
    df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    return df


def big_high(df: pd.DataFrame) -> pd.Series:
    """Column 'BIG High' of a 2x3 sort = the last of the six columns (big size, top tercile)."""
    if df.shape[1] != 6:
        raise ValueError(f"expected 6 portfolios, got {list(df.columns)}")
    name = df.columns[-1]
    if not name.upper().startswith(("BIG", "ME2")):
        raise ValueError(f"unexpected last column {name!r}")
    return df.iloc[:, -1]


def download(file: str) -> str:
    cache = RAW / "french" / file
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(BASE + file, timeout=120)
        resp.raise_for_status()
        cache.write_bytes(resp.content)
    with zipfile.ZipFile(io.BytesIO(cache.read_bytes())) as z:
        return z.read(z.namelist()[0]).decode("latin-1")


def load_region(region: str) -> pd.DataFrame:
    """Monthly decimal returns: one column per long leg + 'market' + 'rf'."""
    out = {}
    for leg, file in FILES[region].items():
        df = parse_first_monthly_block(download(file))
        if leg == "factors":
            out["market"] = df["Mkt-RF"] + df["RF"]
            out["rf"] = df["RF"]
        else:
            out[leg] = big_high(df)
    return pd.DataFrame(out)
