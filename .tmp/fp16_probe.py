from pathlib import Path
import tempfile
import traceback

import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers import float16 as float16_module

SOURCE = Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx")
MODEL = onnx.load(str(SOURCE))

VARIANTS = [
    (
        "current_project_settings",
        dict(
            keep_io_types=True,
            force_fp16_initializers=True,
        ),
    ),
    (
        "no_force_initializers",
        dict(
            keep_io_types=True,
            force_fp16_initializers=False,
        ),
    ),
    (
        "default_block_list",
        dict(
            keep_io_types=True,
            force_fp16_initializers=False,
            op_block_list=float16_module.DEFAULT_OP_BLOCK_LIST,
        ),
    ),
    (
        "default_block_list_disable_shape_infer",
        dict(
            keep_io_types=True,
            force_fp16_initializers=False,
            op_block_list=float16_module.DEFAULT_OP_BLOCK_LIST,
            disable_shape_infer=True,
        ),
    ),
]

for name, kwargs in VARIANTS:
    print(f"=== {name} ===")
    try:
        converted = convert_float_to_float16(MODEL, **kwargs)
        with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
            path = Path(handle.name)
        try:
            onnx.save_model(converted, str(path))
            print("size_mb", round(path.stat().st_size / (1024**2), 1))
            session = ort.InferenceSession(
                str(path), providers=["CPUExecutionProvider"]
            )
            print("SESSION_OK")
            print(
                "inputs",
                [(item.name, item.type, item.shape) for item in session.get_inputs()],
            )
            print(
                "outputs",
                [(item.name, item.type, item.shape) for item in session.get_outputs()],
            )
        finally:
            if path.exists():
                path.unlink()
    except Exception as exc:
        print("SESSION_FAIL", type(exc).__name__, exc)
        traceback.print_exc(limit=2)
    print()
