import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

root = Path("/Users/wangzeyu.67/A-/edge_inference/Qwen3-2B")
out = Path("/Users/wangzeyu.67/A-/edge_inference/artifacts/tmp_qwen3_text_weights")
out.mkdir(parents=True, exist_ok=True)

MAX_SHARD_BYTES = 1_200_000_000  # ~1.2GB per shard

# Build flattened text config
cfg = json.loads((root / "config.json").read_text())
text = cfg["text_config"]
flat = dict(text)
flat["model_type"] = "qwen3"
flat["architectures"] = ["Qwen3ForCausalLM"]
flat["tie_word_embeddings"] = cfg.get("tie_word_embeddings", True)
(out / "config.json").write_text(json.dumps(flat, indent=2))

for name in [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
    "chat_template.json",
]:
    src = root / name
    if src.exists():
        dst = out / name
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except Exception:
                import shutil

                shutil.copy2(src, dst)

weight_map = {}
metadata_total = 0

with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
    keys = [k for k in f.keys() if k.startswith("model.language_model.")]

    state = {
        "shard_idx": 1,
        "shard_tensors": {},
        "shard_bytes": 0,
    }

    def flush_shard() -> None:
        if not state["shard_tensors"]:
            return
        shard_name = f"model-{state['shard_idx']:05d}-of-xxxxx.safetensors"
        save_file(state["shard_tensors"], str(out / shard_name))
        for k in state["shard_tensors"].keys():
            weight_map[k] = shard_name
        state["shard_idx"] += 1
        state["shard_tensors"] = {}
        state["shard_bytes"] = 0

    for src_key in keys:
        dst_key = "model." + src_key[len("model.language_model.") :]
        t = f.get_tensor(src_key)
        size = t.numel() * t.element_size()

        if state["shard_bytes"] + size > MAX_SHARD_BYTES and state["shard_tensors"]:
            flush_shard()

        state["shard_tensors"][dst_key] = t
        state["shard_bytes"] += size
        metadata_total += size

    flush_shard()

# rename shard names with final count
created = sorted(out.glob("model-*.safetensors"))
final_count = len(created)
new_weight_map = {}
for i, p in enumerate(created, start=1):
    new_name = f"model-{i:05d}-of-{final_count:05d}.safetensors"
    if p.name != new_name:
        p.rename(out / new_name)
    old_name = p.name
    for k, v in weight_map.items():
        if v == old_name or v == new_name:
            new_weight_map[k] = new_name

index = {
    "metadata": {"total_size": metadata_total},
    "weight_map": new_weight_map,
}
(out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

print(f"keys={len(new_weight_map)} shards={final_count} out={out}")
