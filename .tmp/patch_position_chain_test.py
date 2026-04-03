from pathlib import Path
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort

source = Path(
    "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
)
projector_path = Path(
    "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/projector_resampler.onnx"
)
model = onnx.load(str(source))

for value_info in list(model.graph.value_info):
    if value_info.name in {
        "/vision_tower/embeddings/Constant_4_output_0",
        "/vision_tower/embeddings/Cast_output_0",
        "/vision_tower/embeddings/ScatterND_output_0",
    }:
        value_info.type.tensor_type.elem_type = TensorProto.FLOAT

for node in model.graph.node:
    if node.name == "/vision_tower/embeddings/Constant_4":
        for attr in node.attribute:
            if attr.name == "value":
                arr = numpy_helper.to_array(attr.t).astype(np.float32)
                attr.t.CopyFrom(numpy_helper.from_array(arr))
    if node.name == "/vision_tower/embeddings/Cast":
        for attr in node.attribute:
            if attr.name == "to":
                attr.i = TensorProto.FLOAT

with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as handle:
    path = Path(handle.name)
try:
    onnx.save_model(model, str(path))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    projector = ort.InferenceSession(
        str(projector_path), providers=["CPUExecutionProvider"]
    )
    pixel_values = np.zeros((1, 3, 980, 980), dtype=np.float32)
    start = time.time()
    output = session.run(None, {"pixel_values": pixel_values})[0]
    vision_sec = round(time.time() - start, 3)
    start = time.time()
    projected = projector.run(
        None, {"vision_hidden_states": output.astype(np.float32, copy=False)}
    )[0]
    projector_sec = round(time.time() - start, 3)
    print("VISION_OK", output.shape, output.dtype, "sec", vision_sec)
    print("PROJECTOR_OK", projected.shape, projected.dtype, "sec", projector_sec)
    print("vision_preview", output.reshape(-1)[:8].tolist())
    print("projector_preview", projected.reshape(-1)[:8].tolist())
except Exception as exc:
    print("RUN_FAIL", type(exc).__name__, exc)
finally:
    if path.exists():
        path.unlink()
