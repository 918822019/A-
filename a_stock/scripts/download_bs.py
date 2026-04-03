from __future__ import annotations

import argparse
from typing import Optional

import pandas as pd

from scripts.pipeline_service import run_source_download


def _get_baostock_module():
    try:
        import baostock as bs
    except ImportError as exc:
        raise RuntimeError(
            "baostock is not installed. Run `pip install baostock`."
        ) from exc
    return bs


def _format_baostock_symbol(symbol: str) -> str:
    # Accept 600000 or sh.600000 and normalize to baostock's market prefix.
    if "." in symbol:
        return symbol
    if len(symbol) == 6 and symbol[0] == "6":
        return f"sh.{symbol}"
    if len(symbol) == 6 and symbol[0] in ("0", "3"):
        return f"sz.{symbol}"
    return symbol


def fetch_bs(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    bs = _get_baostock_module()
    code = _format_baostock_symbol(symbol)
    login_result = bs.login()
    login_error_code = getattr(login_result, "error_code", "0")
    login_error_msg = getattr(login_result, "error_msg", "")
    if login_error_code not in ("0", 0):
        raise RuntimeError(f"baostock login failed: {login_error_msg}")

    try:
        fields = "date,open,high,low,close,volume,amount"
        query_result = bs.query_history_k_data_plus(
            code,
            fields,
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="3",
        )
        if query_result is None:
            raise RuntimeError("baostock query returned no result")

        query_error_code = getattr(query_result, "error_code", "0")
        query_error_msg = getattr(query_result, "error_msg", "")
        if query_error_code not in ("0", 0):
            raise RuntimeError(f"baostock query failed: {query_error_msg}")

        data_list: list[list[str]] = []
        while query_result.next():
            data_list.append(list(query_result.get_row_data()))
        fields_list = list(getattr(query_result, "fields", []))
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    if not data_list:
        return pd.DataFrame()
    df = pd.DataFrame(data_list, columns=fields_list)
    return df


def run(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
):
    result = run_source_download("bs", symbol, fetch_bs, start_date, end_date)
    if result.error:
        print(f"[ERROR] bs download {symbol}: {result.error}")
        return result

    if result.row_count == 0:
        print(f"[WARN] no data for {symbol} (baostock)")
        return result

    print(f"[OK] wrote {result.row_count} rows for {symbol} to daily_bs")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--symbol",
        required=True,
        help="stock symbol, e.g. 600000 or sh.600000",
    )
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    args = parser.parse_args()

    run(args.symbol, args.start_date, args.end_date)


if __name__ == "__main__":
    main()
