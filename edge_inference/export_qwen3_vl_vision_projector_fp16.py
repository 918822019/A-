#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModel


class VisionTowerWrapper(torch.nn.Module):
    def __init__(self, visual_module: torch.nn.Module):
        super().__init__()
        self.visual = visual_module

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        out = self.visual(hidden_states, grid_thw)
        return out.last_hidden_state


class ProjectorWrapper(torch.nn.Module):
    def __init__(self, projector_module: torch.nn.Module):
        super().__init__()
        self.projector = projector_module

    def forward(self, vision_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.projector(vision_hidden_states)


def export_onnx(
    model: torch.nn.Module,
    out_path: Path,
    args,
    input_names,
    output_names,
    dynamic_axes,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        args,
        str(out_path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def to_fp16_if_needed(path: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(path))
    try:
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            disable_shape_infer=False,
        )
        onnx.save(model_fp16, str(path))
    except ValueError as exc:
        # onnxconverter_common raises if the model is already fp16.
        if "already converted to float16" in str(exc):
            return
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Qwen3-VL vision/projector ONNX in FP16"
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--t", type=int, default=2, help="dummy temporal tokens")
    parser.add_argument("--h", type=int, default=8, help="dummy grid height")
    parser.add_argument("--w", type=int, default=8, help="dummy grid width")
    args = parser.parse_args()

    model = AutoModel.from_pretrained(
        str(args.model_dir),
        trust_remote_code=True,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    model.eval()

    vision_wrapper = VisionTowerWrapper(model.visual).eval()
    projector_wrapper = ProjectorWrapper(model.visual.merger).eval()

    patch_dim = (
        model.config.vision_config.in_channels
        * model.config.vision_config.temporal_patch_size
        * model.config.vision_config.patch_size
        * model.config.vision_config.patch_size
    )

    seq = args.t * args.h * args.w
    dummy_hidden = torch.randn((seq, patch_dim), dtype=torch.float16)
    dummy_grid = torch.tensor([[args.t, args.h, args.w]], dtype=torch.int64)

    with torch.no_grad():
        dummy_vision_out = vision_wrapper(dummy_hidden, dummy_grid)

    vision_path = args.out_dir / "vision_tower.onnx"
    projector_path = args.out_dir / "projector_resampler.onnx"

    export_onnx(
        vision_wrapper,
        vision_path,
        (dummy_hidden, dummy_grid),
        input_names=["hidden_states", "grid_thw"],
        output_names=["vision_hidden_states"],
        dynamic_axes={
            "hidden_states": {0: "seq_len"},
            "grid_thw": {0: "num_images_or_videos"},
            "vision_hidden_states": {0: "seq_len"},
        },
    )

    export_onnx(
        projector_wrapper,
        projector_path,
        (dummy_vision_out,),
        input_names=["vision_hidden_states"],
        output_names=["projected_vision_embeddings"],
        dynamic_axes={
            "vision_hidden_states": {0: "seq_len"},
            "projected_vision_embeddings": {0: "merged_seq_len"},
        },
    )

    to_fp16_if_needed(vision_path)
    to_fp16_if_needed(projector_path)

    print(f"Exported: {vision_path}")
    print(f"Exported: {projector_path}")


if __name__ == "__main__":
    main()
