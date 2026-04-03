import pandas as pd


def normalize_df(df: pd.DataFrame, source: str, symbol: str = None) -> pd.DataFrame:
    """Normalize dataframe column names and types to unified schema.

    Returns columns: symbol, date (python date), open, high, low, close, volume, amount
    """
    df = df.copy()

    # ensure date column
    if "date" not in df.columns:
        # try index
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            if "index" in df.columns:
                df.rename(columns={"index": "date"}, inplace=True)
        else:
            for c in ["日期", "date", "交易日期"]:
                if c in df.columns:
                    df.rename(columns={c: "date"}, inplace=True)
                    break

    # common column mapping (Chinese -> english)
    mapping = {
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
        "open": "open",
        "high": "high",
        "low": "low",
        "close": "close",
        "volume": "volume",
        "amount": "amount",
    }
    for k, v in mapping.items():
        if k in df.columns and k != v:
            df.rename(columns={k: v}, inplace=True)

    # symbol normalization: prefer the provided symbol (normalize to 6-digit code)
    def _norm_code(s):
        if s is None:
            return None
        s = str(s)
        if "." in s:
            s = s.split(".")[-1]
        # remove non-digits
        s = "".join(ch for ch in s if ch.isdigit())
        if len(s) >= 6:
            return s[-6:]
        return s

    if "symbol" not in df.columns:
        if symbol is not None:
            df["symbol"] = _norm_code(symbol)
        elif "代码" in df.columns:
            df.rename(columns={"代码": "symbol"}, inplace=True)
            df["symbol"] = df["symbol"].apply(_norm_code)
    else:
        df["symbol"] = df["symbol"].apply(_norm_code)

    # ensure date type
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    cols = ["symbol", "date", "open", "high", "low", "close", "volume", "amount"]
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA

    df = df[cols]

    # cast numeric
    for c in ["open", "high", "low", "close", "volume", "amount"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def adjust_qfq_placeholder(df: pd.DataFrame) -> pd.DataFrame:
    """占位函数：如需实现前复权（qfq），在这里集成复权逻辑或调用 akshare/其它接口的复权接口。

    当前实现不做修改，仅返回原 df。
    """
    return df
