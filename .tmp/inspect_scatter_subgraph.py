from pathlib import Path
import onnx

MODEL_PATHS = {
    "original": Path("/Users/wangzeyu.67/Downloads/mini/onnx_vision/vision_tower.onnx"),
    "fp16": Path(
        "/Users/wangzeyu.67/A-/edge_inference/models/staged_models/vision_tower.onnx"
    ),
}

TRACE = {
    "/vision_tower/embeddings/ScatterND_output_0",
    "/vision_tower/embeddings/Cast_1_output_0",
    "/vision_tower/embeddings/Concat_1_output_0",
    "/vision_tower/embeddings/Reshape_2_output_0",
    "/vision_tower/embeddings/Expand_output_0",
    "/vision_tower/embeddings/Add_output_0",
}

for label, path in MODEL_PATHS.items():
    print(f"=== {label} ===")
    model = onnx.load(str(path))
    value_infos = {
        item.name: item
        for item in list(model.graph.value_info)
        + list(model.graph.input)
        + list(model.graph.output)
    }
    for node in model.graph.node:
        if (
            any(value in TRACE for value in node.input)
            or any(value in TRACE for value in node.output)
            or "ScatterND" in node.name
        ):
            print("node", node.name, node.op_type)
            print(" inputs", list(node.input))
            print(" outputs", list(node.output))
            for name in list(node.input) + list(node.output):
                if name in value_infos:
                    tensor_type = value_infos[name].type.tensor_type
                    shape = [dim.dim_value for dim in tensor_type.shape.dim]
                    print(
                        "  value",
                        name,
                        "elem_type",
                        tensor_type.elem_type,
                        "shape",
                        shape,
                    )
            print("---")
    print()
