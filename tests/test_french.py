import pandas as pd
import pytest

from pitbt.french import big_high, parse_first_monthly_block

SAMPLE = """This file was created using the 202609 CRSP database.
  Average Value Weighted Returns -- Monthly
,SMALL LoBM,ME1 BM2,SMALL HiBM,BIG LoBM,ME2 BM2,BIG HiBM
196307,   1.00,   2.00,   3.00,   4.00,   5.00,   6.00
196308,  -1.00, -99.99,   1.50,   2.00,   2.50,  -3.00

  Average Equal Weighted Returns -- Monthly
,SMALL LoBM,ME1 BM2,SMALL HiBM,BIG LoBM,ME2 BM2,BIG HiBM
196307,  99.00,  99.00,  99.00,  99.00,  99.00,  99.00
"""


def test_parses_only_first_block_as_decimals():
    df = parse_first_monthly_block(SAMPLE)
    assert len(df) == 2
    assert df.index[0] == pd.Timestamp("1963-07-31")
    assert df.loc["1963-08-31", "BIG HiBM"] == pytest.approx(-0.03)
    assert pd.isna(df.loc["1963-08-31", "ME1 BM2"])


def test_big_high_is_last_column():
    s = big_high(parse_first_monthly_block(SAMPLE))
    assert s.name == "BIG HiBM"
    assert s.iloc[0] == pytest.approx(0.06)
