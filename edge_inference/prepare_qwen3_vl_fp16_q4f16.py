#!/usr/bin/env python3
"""Prepare Qwen3-VL artifacts:
1) Convert vision/projector ONNX to FP16
2) Quantize LLM to q4f16 via mlc_llm

Example:
  /Users/wangzeyu.67/A-/.venv/bin/python edge_inference/prepare_qwen3_vl_fp16_q4f16.py \
    --model-dir edge_inference/Qwen3-2B \
    --vision-onnx /path/to/vision_tower.onnx \
    --projector-onnx /path/to/projector_resampler.onnx \
    --out-dir edge_inference/artifacts
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def convert_onnx_fp16(src: Path, dst: Path) -> None:
    from onnx import load_model, save
    from onnxconverter_common import float16

    print(f"[INFO] FP16 convert: {src} -> {dst}")
    model = load_model(str(src))
    converted = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    save(converted, str(dst))


def ensure_exists(path: Path, desc: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing {desc}: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert vision/projector to FP16 and quantize LLM to q4f16"
    )
    parser.add_argument("--model-dir", type=Path, required=True, help="HF model dir")
    parser.add_argument(
        "--vision-onnx", type=Path, required=True, help="vision_tower.onnx path"
    )
    parser.add_argument(
        "--projector-onnx",
        type=Path,
        required=True,
        help="projector_resampler.onnx path",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="output root dir")
    parser.add_argument(
        "--mlc-python",
        type=str,
        default=sys.executable,
        help="Python executable with mlc_llm installed",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="q4f16_0",
        help="MLC quantization preset, default q4f16_0",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Only convert vision/projector FP16",
    )
    args = parser.parse_args()

    ensure_exists(args.model_dir, "model dir")
    ensure_exists(args.vision_onnx, "vision onnx")
    ensure_exists(args.projector_onnx, "projector onnx")

    out_vision = args.out_dir / "vision" / "vision_tower.fp16.onnx"
    out_projector = args.out_dir / "vision" / "projector_resampler.fp16.onnx"

    convert_onnx_fp16(args.vision_onnx, out_vision)
    convert_onnx_fp16(args.projector_onnx, out_projector)

    # Copy metadata used by preprocess/runtime if present.
    for name in [
        "export_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ]:
        src = args.model_dir / name
        if src.exists():
            dst = args.out_dir / "vision" / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    if args.skip_llm:
        print("[DONE] Vision/projector FP16 completed (LLM skipped).")
        return

    llm_out = args.out_dir / "llm" / f"mlc-{args.quantization}"
    llm_out.parent.mkdir(parents=True, exist_ok=True)

    run(
        [
            args.mlc_python,
            "-m",
            "mlc_llm",
            "convert_weight",
            str(args.model_dir),
            "--source-format",
            "huggingface-safetensor",
            "--output",
            str(llm_out),
            "--quantization",
            args.quantization,
            "--model-type",
            "qwen3_vl",
        ]
    )

    run(
        [
            args.mlc_python,
            "-m",
            "mlc_llm",
            "gen_config",
            str(args.model_dir),
            "--quantization",
            args.quantization,
            "--conv-template",
            "qwen",
            "--output",
            str(llm_out),
        ]
    )

    print("[DONE] All artifacts are ready.")
    print(f"       Vision FP16   : {out_vision}")
    print(f"       Projector FP16: {out_projector}")
    print(f"       LLM q4f16     : {llm_out}")


if __name__ == "__main__":
    main()
