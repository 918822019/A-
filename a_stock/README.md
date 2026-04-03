# 量化数据工程（AkShare + BaoStock）——MySQL 存储实现

快速说明：本项目用 MySQL 存储三层数据：`daily_ak`、`daily_bs`、`daily_clean`，并包含下载、验证与构建脚本。

环境变量（优先使用 MySQL，失败则回退到本地 SQLite）：

- `MYSQL_USER`（默认 root）
- `MYSQL_PASSWORD`
- `MYSQL_HOST`（默认 127.0.0.1）
- `MYSQL_PORT`（默认 3306）
- `MYSQL_DB`（默认 quant）

回退/调试选项：

- `USE_SQLITE=1`：强制使用本地 SQLite（用于快速 demo）
- `SQLITE_PATH`：指定 SQLite 文件路径，默认 `data/sqlite.db`

快速使用示例：

建议先切到当前目录再执行命令：

```bash
cd /Users/wangzeyu.67/A-/a_stock
```

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 导出数据库环境变量（示例）：

```bash
export MYSQL_USER=root
export MYSQL_PASSWORD=yourpassword
export MYSQL_HOST=127.0.0.1
export MYSQL_PORT=3306
export MYSQL_DB=quant
```

3. 初始化数据库与表：

```bash
# 默认尝试连接 MySQL（需导出 MYSQL_* 环境变量）
python -m scripts.init_db

# 或者强制使用 SQLite（演示用）
USE_SQLITE=1 python -m scripts.init_db
```

4. 下载示例（以单个股票为例）：

```bash
# BaoStock
python -m scripts.download_bs --symbol 600000

# AkShare
python -m scripts.download_ak --symbol 600000
```

也可以直接跑统一流水线，一次完成初始化、双源下载、校验和 clean 构建：

```bash
USE_SQLITE=1 python -m scripts.pipeline --symbol 600000
```

5. 验证差异：

```bash
python -m scripts.validate --threshold 0.02
```

6. 构建 clean 数据：

```bash
python -m scripts.build_clean --symbol 600000
```

文件位置概览：

- [scripts/db.py](scripts/db.py)
- [scripts/init_db.py](scripts/init_db.py)
- [scripts/download_ak.py](scripts/download_ak.py)
- [scripts/download_bs.py](scripts/download_bs.py)
- [scripts/validate.py](scripts/validate.py)
- [scripts/build_clean.py](scripts/build_clean.py)
- [scripts/pipeline.py](scripts/pipeline.py)

测试：

```bash
pip install -r requirements-dev.txt
pytest tests
```

如果你希望我帮你：

- 运行初始化（我需要有数据库访问权限），或
- 调整下载脚本以处理你的股票清单。
