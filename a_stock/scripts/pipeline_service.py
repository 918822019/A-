from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

import pandas as pd
from sqlalchemy import text

from scripts.db import df_to_sql, ensure_database, execute, get_engine
from scripts.utils import adjust_qfq_placeholder, normalize_df

DownloadFetcher = Callable[[str, Optional[str], Optional[str]], pd.DataFrame]

TABLE_BY_SOURCE = {
    "ak": "daily_ak",
    "bs": "daily_bs",
}
PRICE_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
ALLOWED_COLUMNS = {"symbol", "date", *PRICE_COLUMNS}


@dataclass(frozen=True)
class DownloadResult:
    source: str
    symbol: str
    status: str
    row_count: int = 0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "success" and self.error is None


def get_table_name(source: str) -> str:
    try:
        return TABLE_BY_SOURCE[source]
    except KeyError as exc:
        raise ValueError(f"unsupported source: {source}") from exc


def log_download(
    symbol: str,
    source: str,
    status: str,
    row_count: int = 0,
    error: Optional[str] = None,
) -> None:
    execute(
        (
            "INSERT INTO download_log "
            "(symbol, source, status, row_count, updated_at, error) "
            "VALUES (:symbol, :source, :status, :row_count, :updated_at, "
            ":error)"
        ),
        {
            "symbol": symbol,
            "source": source,
            "status": status,
            "row_count": row_count,
            "updated_at": datetime.now(),
            "error": error,
        },
    )


def get_symbols() -> list[str]:
    df = pd.read_sql(
        "SELECT symbol FROM daily_ak UNION SELECT symbol FROM daily_bs",
        get_engine(),
    )
    return df["symbol"].dropna().unique().tolist()


def load_source_rows(
    source: str,
    symbol: str,
    columns: list[str],
) -> pd.DataFrame:
    invalid_columns = [column for column in columns if column not in ALLOWED_COLUMNS]
    if invalid_columns:
        invalid = ", ".join(invalid_columns)
        raise ValueError(f"unsupported columns requested: {invalid}")

    select_clause = ", ".join(columns)
    query = text(
        f"SELECT {select_clause} FROM {get_table_name(source)} "
        "WHERE symbol = :symbol ORDER BY date"
    )
    return pd.read_sql_query(query, get_engine(), params={"symbol": symbol})


def run_source_download(
    source: str,
    symbol: str,
    fetcher: DownloadFetcher,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> DownloadResult:
    ensure_database()

    try:
        df = fetcher(symbol, start_date, end_date)
    except Exception as exc:
        error = str(exc)
        log_download(symbol, source, "fail", row_count=0, error=error)
        return DownloadResult(
            source=source,
            symbol=symbol,
            status="fail",
            error=error,
        )

    if df is None or len(df) == 0:
        log_download(symbol, source, "success", row_count=0)
        return DownloadResult(
            source=source,
            symbol=symbol,
            status="success",
            row_count=0,
        )

    try:
        table_name = get_table_name(source)
        normalized = normalize_df(df, source, symbol=symbol)
        normalized = adjust_qfq_placeholder(normalized)

        if not normalized.empty:
            normalized_symbol = normalized["symbol"].iloc[0]
            execute(
                f"DELETE FROM {table_name} WHERE symbol = :symbol",
                {"symbol": normalized_symbol},
            )
            df_to_sql(normalized, table_name, if_exists="append")

        row_count = len(normalized)
        log_download(symbol, source, "success", row_count=row_count)
        return DownloadResult(
            source=source,
            symbol=symbol,
            status="success",
            row_count=row_count,
        )
    except Exception as exc:
        error = str(exc)
        log_download(symbol, source, "fail", row_count=0, error=error)
        return DownloadResult(
            source=source,
            symbol=symbol,
            status="fail",
            error=error,
        )


def validate_symbol_data(
    symbol: str,
    threshold: float = 0.02,
) -> Optional[pd.DataFrame]:
    df_ak = load_source_rows("ak", symbol, ["date", "close"]).rename(
        columns={"close": "close_ak"}
    )
    df_bs = load_source_rows("bs", symbol, ["date", "close"]).rename(
        columns={"close": "close_bs"}
    )

    if df_ak.empty and df_bs.empty:
        return None

    df = pd.merge(df_ak, df_bs, on="date")
    if df.empty:
        return None

    df["diff_abs"] = (df["close_ak"] - df["close_bs"]).abs()
    df["diff_pct"] = df["diff_abs"] / df["close_bs"].replace(0, pd.NA)
    anomalies = df[df["diff_pct"] > threshold].copy()
    if anomalies.empty:
        return anomalies
    return anomalies.reset_index(drop=True)


def build_clean_dataframe(symbol: str) -> pd.DataFrame:
    df_ak = load_source_rows("ak", symbol, ["date", *PRICE_COLUMNS]).rename(
        columns=lambda column: f"{column}_ak" if column != "date" else column
    )
    df_bs = load_source_rows("bs", symbol, ["date", *PRICE_COLUMNS]).rename(
        columns=lambda column: f"{column}_bs" if column != "date" else column
    )

    if df_ak.empty and df_bs.empty:
        return pd.DataFrame(columns=["symbol", "date", *PRICE_COLUMNS])

    df = pd.merge(df_ak, df_bs, on="date", how="outer").sort_values("date")
    df["symbol"] = symbol

    for column in PRICE_COLUMNS:
        df[column] = df[f"{column}_ak"].fillna(df[f"{column}_bs"])

    df_clean = df[["symbol", "date", *PRICE_COLUMNS]].copy()
    df_clean = df_clean.dropna(subset=["close"])
    return df_clean.reset_index(drop=True)


def persist_clean_dataframe(symbol: str) -> pd.DataFrame:
    df_clean = build_clean_dataframe(symbol)
    execute(
        "DELETE FROM daily_clean WHERE symbol = :symbol",
        {"symbol": symbol},
    )

    if not df_clean.empty:
        df_to_sql(df_clean, "daily_clean", if_exists="append")

    return df_clean
