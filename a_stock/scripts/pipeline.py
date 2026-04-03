from __future__ import annotations

import argparse
from typing import Dict, List, Optional

from scripts import download_ak, download_bs, init_db
from scripts.build_clean import build_for_symbol
from scripts.pipeline_service import get_symbols, validate_symbol_data


def parse_sources(raw_sources: str) -> list[str]:
    seen = set()
    sources = []

    for source in raw_sources.split(","):
        source = source.strip().lower()
        if not source:
            continue
        if source not in {"ak", "bs"}:
            raise ValueError(f"unsupported source: {source}")
        if source in seen:
            continue
        seen.add(source)
        sources.append(source)

    if not sources:
        raise ValueError("at least one source must be provided")
    return sources


def run_pipeline(
    symbol: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sources: Optional[List[str]] = None,
    threshold: float = 0.02,
    skip_download: bool = False,
    skip_validate: bool = False,
    skip_build_clean: bool = False,
) -> dict:
    init_db.main()

    active_sources = sources or ["ak", "bs"]
    if not skip_download and not symbol:
        raise ValueError("--symbol is required unless the download stage is skipped")

    runners = {
        "ak": download_ak.run,
        "bs": download_bs.run,
    }
    downloads = []
    validated_symbols = 0
    symbols_with_anomalies: Dict[str, int] = {}
    clean_rows: Dict[str, int] = {}

    if not skip_download:
        assert symbol is not None
        for source in active_sources:
            downloads.append(
                runners[source](
                    symbol,
                    start_date=start_date,
                    end_date=end_date,
                )
            )

    target_symbols = [symbol] if symbol else get_symbols()

    if not skip_validate:
        validated_symbols = len(target_symbols)
        for target_symbol in target_symbols:
            anomalies = validate_symbol_data(target_symbol, threshold)
            if anomalies is None or anomalies.empty:
                continue
            symbols_with_anomalies[target_symbol] = len(anomalies)

    if not skip_build_clean:
        for target_symbol in target_symbols:
            clean_df = build_for_symbol(target_symbol)
            clean_rows[target_symbol] = len(clean_df)

    return {
        "downloads": downloads,
        "validated_symbols": validated_symbols,
        "symbols_with_anomalies": symbols_with_anomalies,
        "clean_rows": clean_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--sources", default="ak,bs")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-validate", action="store_true")
    parser.add_argument("--skip-build-clean", action="store_true")
    args = parser.parse_args()

    try:
        summary = run_pipeline(
            symbol=args.symbol,
            start_date=args.start_date,
            end_date=args.end_date,
            sources=parse_sources(args.sources),
            threshold=args.threshold,
            skip_download=args.skip_download,
            skip_validate=args.skip_validate,
            skip_build_clean=args.skip_build_clean,
        )
    except ValueError as exc:
        parser.error(str(exc))

    for result in summary["downloads"]:
        if result.error:
            print(
                f"[ERROR] {result.source} download " f"{result.symbol}: {result.error}"
            )
        elif result.row_count == 0:
            print(f"[WARN] no data for {result.symbol} from {result.source}")
        else:
            table_name = f"daily_{result.source}"
            print(
                f"[OK] wrote {result.row_count} rows for "
                f"{result.symbol} to {table_name}"
            )

    if not args.skip_validate:
        anomaly_count = len(summary["symbols_with_anomalies"])
        print(
            f"Checked {summary['validated_symbols']} symbols, "
            f"{anomaly_count} symbols with anomalies"
        )
        for target_symbol, row_count in summary["symbols_with_anomalies"].items():
            print(
                f"ANOMALY: {target_symbol} -> {row_count} rows differ "
                f"(>{args.threshold*100:.2f}%)"
            )

    if not args.skip_build_clean:
        total_rows = sum(summary["clean_rows"].values())
        print(f"Built clean rows: {total_rows}")


if __name__ == "__main__":
    main()
