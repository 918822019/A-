import json
from pathlib import Path

root = Path("/Users/wangzeyu.67/A-/edge_inference/Qwen3-2B")
out = Path("/Users/wangzeyu.67/A-/edge_inference/artifacts/tmp_qwen3_text_weights")
out.mkdir(parents=True, exist_ok=True)

index_path = root / "model.safetensors.index.json"
if index_path.exists():
    idx = json.loads(index_path.read_text())
else:
    from safetensors import safe_open

    wm = {}
    with safe_open(str(root / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            wm[k] = "model.safetensors"
    idx = {
        "metadata": {"total_size": (root / "model.safetensors").stat().st_size},
        "weight_map": wm,
    }

new_wm = {}
for k, v in idx["weight_map"].items():
    if k.startswith("model.language_model."):
        new_k = "model." + k[len("model.language_model.") :]
        new_wm[new_k] = v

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

sf = out / "model.safetensors"
if not sf.exists():
    try:
        sf.symlink_to(root / "model.safetensors")
    except Exception:
        import shutil

        shutil.copy2(root / "model.safetensors", sf)

new_idx = {
    "metadata": {"total_size": (root / "model.safetensors").stat().st_size},
    "weight_map": new_wm,
}
(out / "model.safetensors.index.json").write_text(json.dumps(new_idx, indent=2))

print(f"mapped_keys={len(new_wm)}")
print(f"output={out}")
