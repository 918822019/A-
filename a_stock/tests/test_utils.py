import pandas as pd

from scripts.download_bs import _format_baostock_symbol
from scripts.utils import normalize_df


def test_normalize_df_handles_chinese_columns_and_symbol_normalization():
    df = pd.DataFrame(
        {
            "日期": ["2024-01-02"],
            "开盘": ["10.1"],
            "最高": ["10.8"],
            "最低": ["9.9"],
            "收盘": ["10.6"],
            "成交量": ["1000"],
            "成交额": ["10000"],
        }
    )

    normalized = normalize_df(df, "ak", symbol="sh.600000")

    assert normalized.columns.tolist() == [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
    ]
    assert normalized.loc[0, "symbol"] == "600000"
    assert str(normalized.loc[0, "date"]) == "2024-01-02"
    assert normalized.loc[0, "close"] == 10.6
    assert normalized.loc[0, "volume"] == 1000


def test_format_baostock_symbol_supports_plain_codes():
    assert _format_baostock_symbol("600000") == "sh.600000"
    assert _format_baostock_symbol("000001") == "sz.000001"
    assert _format_baostock_symbol("sh.600000") == "sh.600000"
