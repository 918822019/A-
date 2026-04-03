#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "========== 编译 q4f16_0 to CPU =========="
python -m mlc_llm compile \
  artifacts/llm/mlc-q4f16_0 \
  --device cpu \
  --quantization q4f16_0 \
  --model-type qwen3 \
  --output artifacts/llm/mlc-q4f16_0/libqwen3_q4f16_0_cpu.dylib \
  --overrides "context_window_size=2048;prefill_chunk_size=128;max_batch_size=1"

echo ""
echo "========== 推理基准测试 =========="
python << 'PYTHON_EOF'
from mlc_llm import MLCEngine
import time

engine = MLCEngine(
    "artifacts/llm/mlc-q4f16_0",
    device="cpu",
    model_lib="artifacts/llm/mlc-q4f16_0/libqwen3_q4f16_0_cpu.dylib",
    mode="local",
)

start = time.perf_counter()
resp = engine.chat.completions.create(
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=1,
    temperature=0.0,
)
elapsed = time.perf_counter() - start

output = resp.choices[0].message.content or ""
print(f"✓ 1-token时间: {elapsed:.2f}s")
print(f"✓ 输出: {repr(output)}")
engine.terminate()
PYTHON_EOF

echo "========== 完成 =========="
