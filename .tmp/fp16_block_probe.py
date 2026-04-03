from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16

SOURCE = Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx")
MODEL = onnx.load(str(SOURCE))
PIXEL_VALUES = np.zeros((1, 3, 980, 980), dtype=np.float32)

VARIANTS = [
    ("block_scatter_only", ["/vision_tower/embeddings/ScatterND"]),
    (
        "block_cast_and_scatter",
        ["/vision_tower/embeddings/Cast", "/vision_tower/embeddings/ScatterND"],
    ),
    (
        "block_position_index_chain",
        [
            "/vision_tower/embeddings/Cast",
            "/vision_tower/embeddings/ScatterND",
            "/vision_tower/embeddings/Cast_1",
            "/vision_tower/embeddings/position_embedding/Gather",
        ],
    ),
]

for name, node_block_list in VARIANTS:
    print(f"=== {name} ===")
    converted = convert_float_to_float16(
        MODEL,
        keep_io_types=True,
        force_fp16_initializers=True,
        node_block_list=node_block_list,
    )
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
        path = Path(handle.name)
    try:
        onnx.save_model(converted, str(path))
        print("size_mb", round(path.stat().st_size / (1024**2), 1))
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(
            str(path), sess_options=so, providers=["CPUExecutionProvider"]
        )
        start = time.time()
        output = session.run(None, {"pixel_values": PIXEL_VALUES})[0]
        print(
            "RUN_OK", output.shape, output.dtype, "sec", round(time.time() - start, 3)
        )
        print("preview", output.reshape(-1)[:8].tolist())
    except Exception as exc:
        print("RUN_FAIL", type(exc).__name__, exc)
    finally:
        if path.exists():
            path.unlink()
    print()
