#!/usr/bin/env python3
"""Print model architecture for local Qwen3-VL model directory.

Examples:
  /Users/wangzeyu.67/A-/.venv/bin/python edge_inference/print_qwen3_vl_structure.py
  /Users/wangzeyu.67/A-/.venv/bin/python edge_inference/print_qwen3_vl_structure.py --config-only
  /Users/wangzeyu.67/A-/.venv/bin/python edge_inference/print_qwen3_vl_structure.py --max-depth 3
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple


def iter_children_with_prefix(module, prefix: str = "", depth: int = 0):
    """Yield (name, child_module, depth) for a readable module tree."""
    for name, child in module.named_children():
        full_name = f"{prefix}.{name}" if prefix else name
        yield full_name, child, depth
        yield from iter_children_with_prefix(child, full_name, depth + 1)


def count_parameters(model) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def print_header(config, model_dir: Path) -> None:
    arch = getattr(config, "architectures", None)
    print("=" * 80)
    print("Qwen3-VL model summary")
    print(f"model_dir        : {model_dir}")
    print(f"model_type       : {getattr(config, 'model_type', 'unknown')}")
    print(f"architectures    : {arch if arch else 'N/A'}")
    print(f"hidden_size      : {getattr(config, 'hidden_size', 'N/A')}")
    print(f"num_hidden_layers: {getattr(config, 'num_hidden_layers', 'N/A')}")
    print(f"num_attention_heads: {getattr(config, 'num_attention_heads', 'N/A')}")
    print("=" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print local Qwen3-VL model structure")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "Qwen3-2B",
        help="Local model directory (default: edge_inference/Qwen3-2B)",
    )
    parser.add_argument(
        "--config-only",
        action="store_true",
        help="Only print config summary, do not instantiate model class",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=2,
        help="Max depth for printing module tree (default: 2)",
    )
    args = parser.parse_args()

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency 'transformers'. Install with: pip install transformers torch"
        ) from exc

    config = AutoConfig.from_pretrained(str(args.model_dir), trust_remote_code=True)
    print_header(config, args.model_dir)

    if args.config_only:
        return

    # Build architecture from config to avoid loading full weights into memory.
    model = AutoModel.from_config(config, trust_remote_code=True)

    total, trainable = count_parameters(model)
    print(f"model_class      : {model.__class__.__name__}")
    print(f"params_total     : {total:,}")
    print(f"params_trainable : {trainable:,}")
    print("-" * 80)
    print("Module tree:")

    for name, child, depth in iter_children_with_prefix(model):
        if depth > args.max_depth:
            continue
        indent = "  " * depth
        print(f"{indent}- {name}: {child.__class__.__name__}")


if __name__ == "__main__":
    main()
