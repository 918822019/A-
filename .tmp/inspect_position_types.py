from pathlib import Path
import onnx
from onnx import numpy_helper

MODEL_PATHS = {
    "original": Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx"),
    "fp16": Path(
        "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
    ),
}

for label, path in MODEL_PATHS.items():
    print(f"=== {label} ===")
    model = onnx.load(str(path))
    for node in model.graph.node:
        if node.name in {
            "/vision_tower/embeddings/Constant_4",
            "/vision_tower/embeddings/Cast",
            "/vision_tower/embeddings/Cast_1",
        }:
            print("node", node.name, node.op_type)
            print(" inputs", list(node.input))
            print(" outputs", list(node.output))
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.INT:
                    print(" attr", attr.name, "int", attr.i)
                elif attr.type == onnx.AttributeProto.TENSOR:
                    arr = numpy_helper.to_array(attr.t)
                    print(
                        " attr",
                        attr.name,
                        "tensor_dtype",
                        arr.dtype,
                        "shape",
                        arr.shape,
                        "preview",
                        arr.reshape(-1)[:8].tolist(),
                    )
                else:
                    print(" attr", attr.name, "type", attr.type)
            print("---")
    print()
