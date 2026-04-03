import pandas as pd

from scripts.db import df_to_sql
from scripts.pipeline_service import (
    persist_clean_dataframe,
    run_source_download,
    validate_symbol_data,
)


def test_run_source_download_success_writes_rows_and_log(sqlite_db):
    def fetcher(symbol, start_date, end_date):
        return pd.DataFrame(
            {
                "日期": ["2024-01-02", "2024-01-03"],
                "开盘": [10.1, 10.5],
                "最高": [10.8, 10.9],
                "最低": [9.9, 10.0],
                "收盘": [10.6, 10.4],
                "成交量": [1000, 1200],
                "成交额": [10000, 12000],
            }
        )

    result = run_source_download("ak", "sh.600000", fetcher)

    assert result.ok is True
    assert result.row_count == 2

    written = pd.read_sql(
        "SELECT symbol, date, close FROM daily_ak ORDER BY date",
        sqlite_db,
    )
    assert written["symbol"].tolist() == ["600000", "600000"]
    assert written["close"].tolist() == [10.6, 10.4]

    logs = pd.read_sql(
        ("SELECT source, status, row_count, error " "FROM download_log ORDER BY id"),
        sqlite_db,
    )
    assert logs.to_dict(orient="records") == [
        {"source": "ak", "status": "success", "row_count": 2, "error": None}
    ]


def test_run_source_download_failure_records_error(sqlite_db):
    def fetcher(symbol, start_date, end_date):
        raise RuntimeError("network error")

    result = run_source_download("bs", "600000", fetcher)

    assert result.ok is False
    assert result.error == "network error"

    logs = pd.read_sql(
        ("SELECT source, status, row_count, error " "FROM download_log ORDER BY id"),
        sqlite_db,
    )
    assert logs.to_dict(orient="records") == [
        {
            "source": "bs",
            "status": "fail",
            "row_count": 0,
            "error": "network error",
        }
    ]


def test_validate_symbol_data_detects_anomalies(sqlite_db):
    df_to_sql(
        pd.DataFrame(
            [
                {"symbol": "600000", "date": "2024-01-02", "close": 10.0},
                {"symbol": "600000", "date": "2024-01-03", "close": 11.0},
            ]
        ),
        "daily_ak",
    )
    df_to_sql(
        pd.DataFrame(
            [
                {"symbol": "600000", "date": "2024-01-02", "close": 10.1},
                {"symbol": "600000", "date": "2024-01-03", "close": 10.0},
            ]
        ),
        "daily_bs",
    )

    anomalies = validate_symbol_data("600000", threshold=0.05)

    assert anomalies is not None
    assert anomalies["date"].astype(str).tolist() == ["2024-01-03"]
    assert anomalies["diff_pct"].iloc[0] == 0.1


def test_persist_clean_dataframe_prefers_ak_and_falls_back_to_bs(sqlite_db):
    df_to_sql(
        pd.DataFrame(
            [
                {
                    "symbol": "600000",
                    "date": "2024-01-02",
                    "open": 10.0,
                    "high": 11.0,
                    "low": 9.8,
                    "close": 10.5,
                    "volume": 1000,
                    "amount": 10000,
                }
            ]
        ),
        "daily_ak",
    )
    df_to_sql(
        pd.DataFrame(
            [
                {
                    "symbol": "600000",
                    "date": "2024-01-02",
                    "open": 9.9,
                    "high": 10.9,
                    "low": 9.7,
                    "close": 10.2,
                    "volume": 900,
                    "amount": 9000,
                },
                {
                    "symbol": "600000",
                    "date": "2024-01-03",
                    "open": 10.6,
                    "high": 11.2,
                    "low": 10.4,
                    "close": 10.8,
                    "volume": 1100,
                    "amount": 11000,
                },
            ]
        ),
        "daily_bs",
    )

    clean = persist_clean_dataframe("600000")

    assert clean["date"].astype(str).tolist() == ["2024-01-02", "2024-01-03"]
    assert clean["close"].tolist() == [10.5, 10.8]

    stored = pd.read_sql(
        "SELECT symbol, date, close FROM daily_clean ORDER BY date",
        sqlite_db,
    )
    assert stored.to_dict(orient="records") == [
        {"symbol": "600000", "date": "2024-01-02", "close": 10.5},
        {"symbol": "600000", "date": "2024-01-03", "close": 10.8},
    ]
