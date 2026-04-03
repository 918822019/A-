import argparse
from scripts.pipeline_service import get_symbols, persist_clean_dataframe


def build_for_symbol(symbol: str):
    df_clean = persist_clean_dataframe(symbol)
    print(f"[OK] built clean for {symbol}, {len(df_clean)} rows")
    return df_clean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else get_symbols()
    for s in symbols:
        build_for_symbol(s)


if __name__ == "__main__":
    main()
