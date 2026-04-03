from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, TensorProto
import onnxruntime as ort

TARGET_OUTPUT = "/vision_tower/embeddings/Cast_1_output_0"
MODELS = {
    "original": Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx"),
    "fp16": Path(
        "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
    ),
}

pixel_values = np.zeros((1, 3, 980, 980), dtype=np.float32)

for label, source in MODELS.items():
    print(f"=== {label} ===")
    model = onnx.load(str(source))
    graph = model.graph
    del graph.output[:]
    graph.output.append(
        helper.make_tensor_value_info(TARGET_OUTPUT, TensorProto.INT64, None)
    )
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        onnx.save_model(model, str(temp_path))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(
            str(temp_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        indices = session.run([TARGET_OUTPUT], {"pixel_values": pixel_values})[0]
        indices = session.run(None, {"pixel_values": pixel_values})[0]
        print("shape", indices.shape, "dtype", indices.dtype)
        flat = indices.reshape(-1)
        print("min", int(flat.min()), "max", int(flat.max()))
        print("head", flat[:16].tolist())
        print("tail", flat[-16:].tolist())
        print("sorted_tail", np.sort(flat)[-16:].tolist())
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print()
