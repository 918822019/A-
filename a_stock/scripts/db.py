import os
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from scripts.config import get_mysql_url, get_mysql_params

_engine = None
_backend = None  # 'mysql' or 'sqlite'


def _create_sqlite_engine(path: str):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    url = f"sqlite:///{p.as_posix()}"
    return create_engine(url, connect_args={"check_same_thread": False})


def get_backend():
    return _backend


def get_engine():
    global _engine
    if _engine is None:
        ensure_database()
    return _engine


def ensure_database():
    """Try to ensure MySQL database exists. If MySQL connection fails, fall back to SQLite local file.

    Returns the active engine.
    """
    global _engine, _backend

    # allow explicit force to use sqlite for demos
    use_sqlite = os.getenv("USE_SQLITE", "0").lower() in ("1", "true", "yes")
    sqlite_path = os.getenv("SQLITE_PATH", "data/sqlite.db")

    if use_sqlite:
        _engine = _create_sqlite_engine(sqlite_path)
        _backend = "sqlite"
        return _engine

    params = get_mysql_params()
    user = params["user"]
    password = params["password"]
    host = params["host"]
    port = params["port"]
    db = params["db"]
    from urllib.parse import quote_plus

    pw = quote_plus(password)
    admin_url = f"mysql+pymysql://{user}:{pw}@{host}:{port}/?charset=utf8mb4"
    try:
        engine_admin = create_engine(admin_url)
        with engine_admin.connect() as conn:
            conn.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS `{db}` CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;"
                )
            )
        # success, create application engine
        _engine = create_engine(get_mysql_url(), pool_pre_ping=True)
        _backend = "mysql"
        return _engine
    except (OperationalError, SQLAlchemyError, Exception) as e:
        # fallback to sqlite
        print(f"[WARN] MySQL init failed: {e}; falling back to SQLite at {sqlite_path}")
        _engine = _create_sqlite_engine(sqlite_path)
        _backend = "sqlite"
        return _engine


def df_to_sql(
    df: pd.DataFrame,
    name: str,
    if_exists: str = "append",
    index: bool = False,
    chunksize: int = 1000,
):
    engine = get_engine()
    # pandas to_sql will choose appropriate behavior for sqlite/mysql
    df.to_sql(
        name,
        engine,
        if_exists=if_exists,
        index=index,
        chunksize=chunksize,
        method="multi",
    )


def execute(sql: str, params: dict = None):
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text(sql), params or {})


def read_sql(query: str):
    engine = get_engine()
    return pd.read_sql(query, engine)
