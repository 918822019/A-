from sqlalchemy import text
from scripts.db import ensure_database, get_engine, get_backend


def main():
    # create database if missing (mysql) or fallback to sqlite
    ensure_database()

    engine = get_engine()
    backend = get_backend()

    if backend == "mysql":
        statements = [
            """
            CREATE TABLE IF NOT EXISTS daily_ak (
                symbol VARCHAR(32) NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                amount DOUBLE,
                PRIMARY KEY (symbol, date)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS daily_bs (
                symbol VARCHAR(32) NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                amount DOUBLE,
                PRIMARY KEY (symbol, date)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS daily_clean (
                symbol VARCHAR(32) NOT NULL,
                date DATE NOT NULL,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                volume BIGINT,
                amount DOUBLE,
                PRIMARY KEY (symbol, date)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS download_log (
                id BIGINT AUTO_INCREMENT PRIMARY KEY,
                symbol VARCHAR(32),
                source VARCHAR(16),
                status VARCHAR(16),
                row_count INT,
                updated_at DATETIME,
                error TEXT
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_dailyclean_symbol_date ON daily_clean(symbol, date);
            """,
        ]
    else:
        # sqlite-compatible statements
        statements = [
            """
            CREATE TABLE IF NOT EXISTS daily_ak (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                amount REAL,
                PRIMARY KEY (symbol, date)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS daily_bs (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                amount REAL,
                PRIMARY KEY (symbol, date)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS daily_clean (
                symbol TEXT NOT NULL,
                date TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume INTEGER,
                amount REAL,
                PRIMARY KEY (symbol, date)
            );
            """,
            """
            CREATE TABLE IF NOT EXISTS download_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT,
                source TEXT,
                status TEXT,
                row_count INTEGER,
                updated_at TEXT,
                error TEXT
            );
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_dailyclean_symbol_date ON daily_clean(symbol, date);
            """,
        ]

    with engine.begin() as conn:
        for s in statements:
            conn.execute(text(s))

    print(f"数据库与表初始化完成 （backend={backend}）")


if __name__ == "__main__":
    main()
