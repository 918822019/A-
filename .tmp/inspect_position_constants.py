from pathlib import Path
import onnx
from onnx import numpy_helper

MODEL_PATHS = {
    "original": Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx"),
    "fp16": Path(
        "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
    ),
}

TARGET_NAMES = [
    "/vision_tower/embeddings/Constant_5",
    "/vision_tower/embeddings/Constant_7",
    "/vision_tower/embeddings/Constant_8",
    "/vision_tower/embeddings/Constant_9",
    "/vision_tower/embeddings/Constant_10",
    "/vision_tower/embeddings/Constant_11",
]

for label, path in MODEL_PATHS.items():
    print(f"=== {label} ===")
    model = onnx.load(str(path))
    for node in model.graph.node:
        if node.name in TARGET_NAMES:
            print("node", node.name, node.op_type)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR:
                    arr = numpy_helper.to_array(attr.t)
                    print(
                        " attr",
                        attr.name,
                        "dtype",
                        arr.dtype,
                        "shape",
                        arr.shape,
                        "values",
                        arr.reshape(-1).tolist(),
                    )
                else:
                    print(" attr", attr.name, "type", attr.type)
    print()
