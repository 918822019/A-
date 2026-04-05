#!/usr/bin/env python3
"""Run local Qwen3-VL pipeline end-to-end with idempotent steps.

This script fixes the local workflow into one reproducible entry point:
0) Download Qwen3-VL-2B from ModelScope (if missing)
1) Export vision/projector ONNX (if missing)
2) Vision -> projector ONNX smoke test
3) Repack text-only weights (if missing)
4) MLC convert_weight to q4f16_0 (if missing)
5) MLC gen_config (if missing)
6) MLC compile CPU dylib (if missing)
7) MLCEngine single-turn generation smoke test
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import onnxruntime as ort

DEFAULT_MODELSCOPE_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"


def maybe_download_model(model_dir: Path, python_bin: str, model_id: str) -> None:
    """Download Qwen3-VL-2B from ModelScope if not present."""
    if model_dir.exists() and any(model_dir.glob("*.safetensors")):
        print(f"[SKIP] Model already exists: {model_dir}")
        return
    print(f"[INFO] Downloading {model_id} from ModelScope to {model_dir} ...")
    model_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            python_bin,
            "-c",
            (
                "from modelscope import snapshot_download; "
                f"snapshot_download('{model_id}', local_dir='{model_dir}')"
            ),
        ]
    )


def run(
    cmd: Sequence[str], cwd: Path | None = None, env: dict[str, str] | None = None
) -> None:
    cmd_text = " ".join(cmd)
    print(f"[RUN] {cmd_text}")
    subprocess.run(list(cmd), cwd=str(cwd) if cwd else None, check=True, env=env)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    return "metal" if sys.platform == "darwin" else "cpu"


def file_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def dir_has_files(path: Path, glob_expr: str) -> bool:
    return path.exists() and any(path.glob(glob_expr))


def maybe_export_vision(
    model_dir: Path, vision_dir: Path, python_bin: str, force: bool
) -> tuple[Path, Path]:
    vision_onnx = vision_dir / "vision_tower.onnx"
    projector_onnx = vision_dir / "projector_resampler.onnx"
    if force or not (file_exists(vision_onnx) and file_exists(projector_onnx)):
        run(
            [
                python_bin,
                str(
                    Path(__file__).resolve().parent
                    / "export_qwen3_vl_vision_projector_fp16.py"
                ),
                "--model-dir",
                str(model_dir),
                "--out-dir",
                str(vision_dir),
            ]
        )
    else:
        print("[SKIP] Existing ONNX found, skip export")
    return vision_onnx, projector_onnx


def vision_projector_smoke(
    vision_onnx: Path, projector_onnx: Path, seed: int = 42
) -> None:
    np.random.seed(seed)

    vision_sess = ort.InferenceSession(
        str(vision_onnx), providers=["CPUExecutionProvider"]
    )
    projector_sess = ort.InferenceSession(
        str(projector_onnx), providers=["CPUExecutionProvider"]
    )

    vision_inputs = vision_sess.get_inputs()
    if not vision_inputs:
        raise RuntimeError("Vision ONNX has no inputs")

    input_hidden = vision_inputs[0]

    patch_dim = input_hidden.shape[1]
    if isinstance(patch_dim, str) or patch_dim is None:
        raise RuntimeError("Cannot infer patch_dim from ONNX input shape")

    out_shape0 = vision_sess.get_outputs()[0].shape[0]
    if isinstance(out_shape0, int):
        seq_len = out_shape0
    else:
        seq_len = 128
    hidden = np.random.randn(seq_len, int(patch_dim)).astype(np.float16)
    grid = np.array([[2, 8, 8]], dtype=np.int64)

    vision_out_name = vision_sess.get_outputs()[0].name
    vision_feed = {input_hidden.name: hidden}
    if len(vision_inputs) >= 2:
        vision_feed[vision_inputs[1].name] = grid
    vision_out = vision_sess.run([vision_out_name], vision_feed)[0]

    projector_in_name = projector_sess.get_inputs()[0].name
    projector_out_name = projector_sess.get_outputs()[0].name
    projector_out = projector_sess.run(
        [projector_out_name], {projector_in_name: vision_out}
    )[0]

    print(
        "[OK] ONNX smoke:",
        f"vision_in={hidden.shape}/{hidden.dtype}",
        f"vision_out={vision_out.shape}/{vision_out.dtype}",
        f"projector_out={projector_out.shape}/{projector_out.dtype}",
    )


def maybe_repack_text_weights(repo_root: Path, force: bool, python_bin: str) -> Path:
    tmp_text_dir = repo_root / "edge_inference" / "artifacts" / "tmp_qwen3_text_weights"
    cfg = tmp_text_dir / "config.json"
    has_safetensor = dir_has_files(tmp_text_dir, "*.safetensors")
    if force or not (file_exists(cfg) and has_safetensor):
        run(
            [
                python_bin,
                str(
                    repo_root
                    / "edge_inference"
                    / "artifacts"
                    / "repack_qwen3_text_weights.py"
                ),
            ]
        )
    else:
        print("[SKIP] Existing repacked text weights found")
    return tmp_text_dir


def maybe_convert_weight(
    mlc_python: str, text_weight_dir: Path, llm_dir: Path, quant: str, force: bool
) -> None:
    has_params = dir_has_files(llm_dir, "params_shard_*.bin")
    if force or not has_params:
        run(
            [
                mlc_python,
                "-m",
                "mlc_llm",
                "convert_weight",
                str(text_weight_dir),
                "--source-format",
                "huggingface-safetensor",
                "--output",
                str(llm_dir),
                "--quantization",
                quant,
                "--model-type",
                "qwen3",
            ]
        )
    else:
        print("[SKIP] Existing quantized params found")


def maybe_gen_config(
    mlc_python: str, text_weight_dir: Path, llm_dir: Path, quant: str, force: bool
) -> None:
    cfg = llm_dir / "mlc-chat-config.json"
    if force or not file_exists(cfg):
        run(
            [
                mlc_python,
                "-m",
                "mlc_llm",
                "gen_config",
                str(text_weight_dir),
                "--quantization",
                quant,
                "--conv-template",
                "qwen2",
                "--output",
                str(llm_dir),
            ]
        )
    else:
        print("[SKIP] Existing mlc-chat-config.json found")


def maybe_compile_cpu(
    mlc_python: str,
    llm_dir: Path,
    quant: str,
    out_lib: Path,
    force: bool,
    device: str,
    compile_overrides: str | None = None,
) -> None:
    if force or not file_exists(out_lib):
        cmd = [
            mlc_python,
            "-m",
            "mlc_llm",
            "compile",
            str(llm_dir),
            "--device",
            device,
            "--quantization",
            quant,
            "--model-type",
            "qwen3",
            "--output",
            str(out_lib),
        ]
        if compile_overrides:
            cmd.extend(["--overrides", compile_overrides])
        run(cmd)
    else:
        print("[SKIP] Existing compiled CPU library found")


def llm_smoke(
    mlc_python: str,
    llm_dir: Path,
    out_lib: Path,
    device: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    expect_substring: str | None,
    engine_mode: str,
) -> None:
    code = r"""
from mlc_llm import MLCEngine
import os
import time

model_dir = os.environ["PIPELINE_MODEL_DIR"]
model_lib = os.environ["PIPELINE_MODEL_LIB"]
device = os.environ["PIPELINE_DEVICE"]
prompt = os.environ["PIPELINE_PROMPT"]
max_tokens = int(os.environ["PIPELINE_MAX_TOKENS"])
temperature = float(os.environ["PIPELINE_TEMPERATURE"])
expect_substring = os.environ.get("PIPELINE_EXPECT_SUBSTRING", "")
engine_mode = os.environ.get("PIPELINE_ENGINE_MODE", "local")

engine = MLCEngine(
    model_dir,
    device=device,
    model_lib=model_lib,
    mode=engine_mode,
)
try:
    started_at = time.perf_counter()
    resp = engine.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=False,
    )
    elapsed = time.perf_counter() - started_at
    text = (resp.choices[0].message.content or "").strip()
    print("[OK] LLM smoke finish_reason=", resp.choices[0].finish_reason)
    print("[OK] LLM smoke elapsed_seconds=", round(elapsed, 3))
    print("[OK] LLM smoke text_repr=", repr(text))
    if expect_substring and expect_substring not in text:
        raise RuntimeError(
            "LLM smoke validation failed: expected substring "
            f"{expect_substring!r}, got {text!r}"
        )
finally:
    engine.terminate()
"""
    env = os.environ.copy()
    env["PIPELINE_MODEL_DIR"] = str(llm_dir)
    env["PIPELINE_MODEL_LIB"] = str(out_lib)
    env["PIPELINE_DEVICE"] = device
    env["PIPELINE_PROMPT"] = prompt
    env["PIPELINE_MAX_TOKENS"] = str(max_tokens)
    env["PIPELINE_TEMPERATURE"] = str(temperature)
    env["PIPELINE_ENGINE_MODE"] = engine_mode
    if expect_substring:
        env["PIPELINE_EXPECT_SUBSTRING"] = expect_substring
    run([mlc_python, "-c", code], cwd=llm_dir, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run local Qwen3-VL pipeline end-to-end"
    )
    parser.add_argument(
        "--repo-root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument(
        "--model-dir", type=Path, default=Path(__file__).resolve().parent / "Qwen3-2B"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=os.environ.get("MODELSCOPE_MODEL_ID", DEFAULT_MODELSCOPE_MODEL_ID),
        help="ModelScope model id used when downloading missing model files.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "artifacts",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python used for export/repack",
    )
    parser.add_argument(
        "--mlc-python",
        type=str,
        default=sys.executable,
        help="Python with mlc_llm installed",
    )
    parser.add_argument("--quantization", type=str, default="q4f16_0")
    parser.add_argument(
        "--force", action="store_true", help="Re-run all steps even if outputs exist"
    )
    parser.add_argument("--skip-llm-smoke", action="store_true")
    parser.add_argument("--skip-vision-smoke", action="store_true")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "metal"],
        help="Target device for compile and runtime. auto prefers metal on macOS.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="请严格只回复：测试成功",
    )
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--engine-mode",
        type=str,
        default="local",
        choices=["local", "interactive", "server"],
        help="MLC engine mode. local is faster/lighter for smoke tests.",
    )
    parser.add_argument(
        "--compile-overrides",
        type=str,
        default="context_window_size=2048;prefill_chunk_size=128;max_batch_size=1",
        help="Overrides passed to mlc_llm compile for faster local smoke.",
    )
    parser.add_argument(
        "--expect-substring",
        type=str,
        default="测试成功",
        help="Validate LLM output contains this substring",
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    model_dir = args.model_dir.resolve()
    artifacts_dir = args.artifacts_dir.resolve()
    vision_dir = artifacts_dir / "vision"
    llm_dir = artifacts_dir / "llm" / f"mlc-{args.quantization}"
    resolved_device = resolve_device(args.device)
    metal_fail_marker = llm_dir / ".metal_compile_failed"
    if resolved_device == "metal" and metal_fail_marker.exists() and not args.force:
        print(
            "[SKIP] Known metal compile failure marker found; fallback to CPU.",
        )
        resolved_device = "cpu"
    out_lib = llm_dir / f"libqwen3_{args.quantization}_{resolved_device}_fast.dylib"

    maybe_download_model(model_dir, args.python_bin, args.model_id)

    if not model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {model_dir}")

    vision_dir.mkdir(parents=True, exist_ok=True)
    llm_dir.mkdir(parents=True, exist_ok=True)

    vision_onnx, projector_onnx = maybe_export_vision(
        model_dir, vision_dir, args.python_bin, args.force
    )

    if not args.skip_vision_smoke:
        vision_projector_smoke(vision_onnx, projector_onnx)

    text_weight_dir = maybe_repack_text_weights(repo_root, args.force, args.python_bin)
    maybe_convert_weight(
        args.mlc_python, text_weight_dir, llm_dir, args.quantization, args.force
    )
    maybe_gen_config(
        args.mlc_python, text_weight_dir, llm_dir, args.quantization, args.force
    )
    runtime_device = resolved_device
    runtime_lib = out_lib
    try:
        maybe_compile_cpu(
            args.mlc_python,
            llm_dir,
            args.quantization,
            out_lib,
            args.force,
            resolved_device,
            args.compile_overrides,
        )
    except subprocess.CalledProcessError:
        if resolved_device != "metal":
            raise
        # Some mlc/tvm revisions fail on qwen3 metal compile. Fallback to cpu.
        metal_fail_marker.write_text("metal compile failed for this environment\n")
        runtime_device = "cpu"
        runtime_lib = llm_dir / f"libqwen3_{args.quantization}_cpu_fast.dylib"
        print(
            "[WARN] Metal compile failed on this environment, fallback to CPU:",
            runtime_lib,
        )
        maybe_compile_cpu(
            args.mlc_python,
            llm_dir,
            args.quantization,
            runtime_lib,
            args.force,
            runtime_device,
            args.compile_overrides,
        )

    if not args.skip_llm_smoke:
        llm_smoke(
            args.mlc_python,
            llm_dir,
            runtime_lib,
            device=runtime_device,
            prompt=args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            expect_substring=args.expect_substring,
            engine_mode=args.engine_mode,
        )

    print("[DONE] Local pipeline finished")
    print(f"       vision onnx : {vision_onnx}")
    print(f"       projector   : {projector_onnx}")
    print(f"       llm dir     : {llm_dir}")
    print(f"       device      : {runtime_device}")
    print(f"       model lib   : {runtime_lib}")


if __name__ == "__main__":
    main()
