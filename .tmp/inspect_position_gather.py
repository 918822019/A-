from pathlib import Path
import onnx
from onnx import numpy_helper

TARGET_SUBSTRING = "position_embedding"
TRACE_VALUES = {
    "/vision_tower/embeddings/Cast_1_output_0",
    "/vision_tower/embeddings/position_embedding/Gather_output_0",
    "/vision_tower/embeddings/Range_output_0",
    "/vision_tower/embeddings/Add_output_0",
    "/vision_tower/embeddings/Sub_output_0",
    "/vision_tower/embeddings/Unsqueeze_output_0",
}
MODEL_PATHS = {
    "original": Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx"),
    "fp16": Path(
        "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
    ),
}

for label, path in MODEL_PATHS.items():
    print(f"=== {label} ===")
    model = onnx.load(str(path))
    graph = model.graph
    initializers = {item.name: item for item in graph.initializer}
    value_infos = {
        item.name: item
        for item in list(graph.value_info) + list(graph.input) + list(graph.output)
    }
    matched = False
    for node in graph.node:
        if (
            TARGET_SUBSTRING in node.name
            or any(TARGET_SUBSTRING in value for value in node.input)
            or any(TARGET_SUBSTRING in value for value in node.output)
            or any(value in TRACE_VALUES for value in node.input)
            or any(value in TRACE_VALUES for value in node.output)
        ):
            matched = True
            print("node_name", node.name)
            print("node_op", node.op_type)
            print("inputs", list(node.input))
            print("outputs", list(node.output))
            for name in node.input:
                if name in initializers:
                    arr = numpy_helper.to_array(initializers[name])
                    print("initializer", name, "dtype", arr.dtype, "shape", arr.shape)
                    flat = arr.reshape(-1)
                    print("preview", flat[:8].tolist())
                if name in value_infos:
                    tensor_type = value_infos[name].type.tensor_type
                    shape = [dim.dim_value for dim in tensor_type.shape.dim]
                    print(
                        "value_info",
                        name,
                        "elem_type",
                        tensor_type.elem_type,
                        "shape",
                        shape,
                    )
            print("---")
    if not matched:
        print("no matched nodes")

    matched_initializers = [name for name in initializers if TARGET_SUBSTRING in name]
    print("matched_initializers", matched_initializers)
    print()
