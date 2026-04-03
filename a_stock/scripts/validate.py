import argparse
from scripts.pipeline_service import get_symbols, validate_symbol_data


def validate_symbol(symbol: str, threshold: float = 0.02):
    return validate_symbol_data(symbol, threshold)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else get_symbols()
    total = len(symbols)
    bad = 0
    for s in symbols:
        a = validate_symbol(s, args.threshold)
        if a is None or a.empty:
            continue
        bad += 1
        print(f"ANOMALY: {s} -> {len(a)} rows differ " f"(>{args.threshold*100:.2f}%)")
        print(a.head(5).to_string(index=False))

    print(f"Checked {total} symbols, {bad} symbols with anomalies")


if __name__ == "__main__":
    main()
