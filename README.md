# 项目目录总览

当前仓库已按用途拆分为两个独立目录：

- `a_stock/`：A 股数据工程（AkShare + BaoStock 数据抓取、校验、清洗）。
- `edge_inference/`：端侧推理相关（ONNX 导出 notebook、Android NNAPI 示例）。

## A 股数据工程

入口：`a_stock/`

```bash
cd /Users/wangzeyu.67/A-/a_stock
pip install -r requirements.txt
python -m scripts.init_db
```

## 端侧推理

入口：`edge_inference/`

```bash
cd /Users/wangzeyu.67/A-/edge_inference/deploy/vivo_onnx_android
python3 prepare_models.py
```

这样可以避免 A 股数据工程与端侧推理文件混在一起，后续维护会更清晰。
