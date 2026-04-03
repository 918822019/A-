import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture()
def sqlite_db(monkeypatch, tmp_path):
    from scripts import db, init_db

    monkeypatch.setenv("USE_SQLITE", "1")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "test.sqlite"))
    db._engine = None
    db._backend = None

    init_db.main()
    yield db.get_engine()

    db._engine = None
    db._backend = None
