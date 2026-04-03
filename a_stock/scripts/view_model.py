#!/usr/bin/env python3
"""
通用模型查看工具：支持 pickle/joblib/PyTorch/Keras/ONNX 的加载与简单评估。
尽量在缺少库时给出友好提示并回退到最小可用评估。
"""
import os
import pickle
import numpy as np

try:
    import pandas as pd
except Exception:
    pd = None


def detect_format(path):
    _, ext = os.path.splitext(path)
    return ext.lower()


def load_model(path):
    ext = detect_format(path)
    if ext in (".pkl", ".pickle", ".sav"):
        with open(path, "rb") as f:
            try:
                return pickle.load(f)
            except Exception as e:
                raise RuntimeError(f"Failed to unpickle model: {e}")
    elif ext in (".joblib",):
        try:
            import joblib
        except Exception:
            raise RuntimeError(
                "joblib not installed. Install with `pip install joblib`"
            )
        return joblib.load(path)
    elif ext in (".pt", ".pth"):
        try:
            import torch
        except Exception:
            raise RuntimeError(
                "PyTorch not installed. Install with `pip install torch`"
            )
        return torch.load(path, map_location="cpu")
    elif ext in (".h5", ".keras"):
        try:
            from tensorflow import keras
        except Exception:
            raise RuntimeError(
                "TensorFlow/Keras not installed. Install with `pip install tensorflow`"
            )
        return keras.models.load_model(path)
    elif ext in (".onnx",):
        try:
            import onnxruntime as ort
        except Exception:
            raise RuntimeError(
                "onnxruntime not installed. Install with `pip install onnxruntime`"
            )
        sess = ort.InferenceSession(path)
        return sess
    else:
        raise RuntimeError(f"Unknown model file extension: {ext}")


def load_data(path, target_col=None):
    if path is None:
        return None, None
    if pd is None:
        import csv

        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return None, None
            if target_col is None:
                for candidate in ("label", "target", "y", "class"):
                    if candidate in rows[0]:
                        target_col = candidate
                        break
            if target_col:
                y = [r[target_col] for r in rows]
                X = [{k: v for k, v in r.items() if k != target_col} for r in rows]
                return X, y
            else:
                return rows, None
    else:
        df = pd.read_csv(path)
        if target_col and target_col in df.columns:
            y = df[target_col].values
            X = df.drop(columns=[target_col])
            return X, y
        if target_col is None:
            for candidate in ("label", "target", "y", "class"):
                if candidate in df.columns:
                    target_col = candidate
                    y = df[target_col].values
                    X = df.drop(columns=[target_col])
                    return X, y
        return df, None


def is_classifier(y):
    if y is None:
        return False
    try:
        unique = len(set(y))
        return unique <= 20
    except Exception:
        return False


def safe_predict(model, X):
    import numpy as _np

    try:
        # ONNX runtime session
        if hasattr(model, "run") and hasattr(model, "get_inputs"):
            sess = model
            inp_names = [i.name for i in sess.get_inputs()]
            if hasattr(X, "to_dict"):
                arr = X.to_dict(orient="list")
                feed = {k: _np.array(v) for k, v in arr.items() if k in inp_names}
            elif isinstance(X, list):
                keys = X[0].keys()
                feed = {
                    k: _np.array([r.get(k) for r in X]) for k in keys if k in inp_names
                }
            else:
                feed = {}
            out = sess.run(None, feed)
            return out[0]
        if hasattr(model, "predict"):
            return model.predict(X)
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        if hasattr(model, "forward"):
            return model.forward(X)
        raise RuntimeError("Model does not expose a recognizable prediction interface.")
    except Exception as e:
        raise RuntimeError(f"Prediction failed: {e}")


def classification_metrics(y_true, y_pred):
    metrics = {}
    try:
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )

        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["report"] = classification_report(y_true, y_pred, output_dict=True)
        metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred).tolist()
    except Exception:
        correct = sum(1 for a, b in zip(y_true, y_pred) if str(a) == str(b))
        metrics["accuracy"] = correct / max(1, len(y_true))
        metrics["note"] = "sklearn not available; only accuracy computed."
    return metrics


def regression_metrics(y_true, y_pred):
    metrics = {}
    try:
        from sklearn.metrics import mean_squared_error, r2_score

        metrics["mse"] = float(mean_squared_error(y_true, y_pred))
        metrics["r2"] = float(r2_score(y_true, y_pred))
    except Exception:
        y_true = [float(v) for v in y_true]
        y_pred = [float(v) for v in y_pred]
        mse = sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
        metrics["mse"] = mse
        metrics["note"] = "sklearn not available; computed mse only."
    return metrics


def view_model_summary(model_path, data_path=None, target_col=None, sample_count=5):
    out = {}
    out["model_path"] = model_path
    try:
        model = load_model(model_path)
    except Exception as e:
        out["error"] = f"Failed to load model: {e}"
        return out
    out["model_type"] = type(model).__name__
    X, y = None, None
    if data_path:
        try:
            X, y = load_data(data_path, target_col=target_col)
        except Exception as e:
            out["data_error"] = f"Failed to load data: {e}"
    if X is not None:
        try:
            preds = safe_predict(model, X)
            out["n_samples"] = len(preds) if hasattr(preds, "__len__") else None
            if y is not None:
                if is_classifier(y):
                    out["metrics"] = classification_metrics(y, preds)
                else:
                    out["metrics"] = regression_metrics(y, preds)
            try:
                if pd is not None and hasattr(X, "head"):
                    sample_X = X.head(sample_count)
                else:
                    sample_X = X[:sample_count]
                sample_preds = list(preds[:sample_count])
                out["samples"] = {
                    "inputs": (
                        sample_X.to_dict(orient="records")
                        if hasattr(sample_X, "to_dict")
                        else sample_X
                    ),
                    "preds": sample_preds,
                }
            except Exception:
                out["samples"] = {"preds": list(preds[:sample_count])}
        except Exception as e:
            out["prediction_error"] = str(e)
    else:
        out["note"] = "No data provided; model loaded successfully."
    return out


def pretty_print_summary(d):
    import json

    print(json.dumps(d, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--data", "-d", default=None)
    parser.add_argument("--target", "-t", default=None)
    parser.add_argument("--samples", "-s", type=int, default=5)
    args = parser.parse_args()
    res = view_model_summary(
        args.model_path, args.data, args.target, sample_count=args.samples
    )
    pretty_print_summary(res)
