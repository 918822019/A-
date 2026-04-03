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
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    pixel_values = np.zeros((1, 3, 980, 980), dtype=np.float32)
    start = time.time()
    output = session.run(None, {"pixel_values": pixel_values})[0]
    print("RUN_OK", output.shape, output.dtype, "sec", round(time.time() - start, 3))
    print("preview", output.reshape(-1)[:8].tolist())
except Exception as exc:
    print("RUN_FAIL", type(exc).__name__, exc)
finally:
    if path.exists():
        path.unlink()
