import os
from urllib.parse import quote_plus


def get_mysql_params():
    return {
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.getenv("MYSQL_PORT", 3306)),
        "db": os.getenv("MYSQL_DB", "quant"),
    }


def get_mysql_url():
    env = os.getenv("MYSQL_URL")
    if env:
        return env
    p = get_mysql_params()
    pw = quote_plus(p["password"])
    return f"mysql+pymysql://{p['user']}:{pw}@{p['host']}:{p['port']}/{p['db']}?charset=utf8mb4"
