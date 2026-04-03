from types import SimpleNamespace

import pandas as pd
import pytest

from scripts import pipeline


def test_run_pipeline_requires_symbol_for_download():
    with pytest.raises(ValueError, match="--symbol"):
        pipeline.run_pipeline(skip_download=False)


def test_run_pipeline_orchestrates_all_stages(monkeypatch):
    calls = []

    def fake_init_db() -> None:
        calls.append(("init-db",))

    def fake_download_ak(symbol, start_date=None, end_date=None):
        calls.append(("ak", symbol, start_date, end_date))
        return SimpleNamespace(
            source="ak",
            symbol=symbol,
            status="success",
            row_count=2,
            error=None,
        )

    def fake_download_bs(symbol, start_date=None, end_date=None):
        calls.append(("bs", symbol, start_date, end_date))
        return SimpleNamespace(
            source="bs",
            symbol=symbol,
            status="success",
            row_count=1,
            error=None,
        )

    def fake_validate(symbol, threshold):
        calls.append(("validate", symbol, threshold))
        return pd.DataFrame([{"date": "2024-01-02"}])

    def fake_build(symbol):
        calls.append(("build", symbol))
        return pd.DataFrame([{"symbol": symbol}, {"symbol": symbol}])

    monkeypatch.setattr(pipeline.init_db, "main", fake_init_db)
    monkeypatch.setattr(pipeline.download_ak, "run", fake_download_ak)
    monkeypatch.setattr(pipeline.download_bs, "run", fake_download_bs)
    monkeypatch.setattr(pipeline, "validate_symbol_data", fake_validate)
    monkeypatch.setattr(pipeline, "build_for_symbol", fake_build)

    summary = pipeline.run_pipeline(
        symbol="600000",
        start_date="2024-01-01",
        end_date="2024-01-31",
        sources=["ak", "bs"],
        threshold=0.05,
    )

    assert summary["validated_symbols"] == 1
    assert summary["symbols_with_anomalies"] == {"600000": 1}
    assert summary["clean_rows"] == {"600000": 2}
    assert calls == [
        ("init-db",),
        ("ak", "600000", "2024-01-01", "2024-01-31"),
        ("bs", "600000", "2024-01-01", "2024-01-31"),
        ("validate", "600000", 0.05),
        ("build", "600000"),
    ]
