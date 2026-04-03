from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd

from scripts.pipeline_service import run_source_download


def _get_akshare_module():
    try:
        import akshare as ak
    except ImportError as exc:
        raise RuntimeError(
            "akshare is not installed. Run `pip install akshare`."
        ) from exc
    return ak


def fetch_ak(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Try common akshare functions to fetch daily data."""
    # AkShare symbol formats vary. Try a couple of common calls.
    ak = _get_akshare_module()
    attempts = []
    try:
        # try qfq adjust via stock_zh_a_daily
        df = ak.stock_zh_a_daily(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
        return df
    except Exception as e:
        attempts.append(e)

    try:
        # fallback: stock_zh_a_hist
        df = ak.stock_zh_a_hist(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            adjust="qfq",
        )
        return df
    except Exception as e:
        attempts.append(e)

    # if both failed, raise the last
    raise RuntimeError(f"akshare fetch failed for {symbol}; attempts: {attempts}")


def run(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    result = run_source_download("ak", symbol, fetch_ak, start_date, end_date)
    if result.error:
        print(f"[ERROR] ak download {symbol}: {result.error}")
        return result

    if result.row_count == 0:
        print(f"[WARN] no data for {symbol}")
        return result

    print(f"[OK] wrote {result.row_count} rows for {symbol} to daily_ak")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--symbol", required=True, help="stock symbol, e.g. 600000 or sh600000"
    )
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()

    run(args.symbol, args.start_date, args.end_date)


if __name__ == "__main__":
    main()
