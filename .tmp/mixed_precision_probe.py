from pathlib import Path
import time

import numpy as np
import onnxruntime as ort

orig_dir = Path('/Users/wangzeyu.67/Downloads/mini/onnx_vision')
staged_dir = Path('/Users/wangzeyu.67/A-/edge_inference/models/staged_models')

vision = ort.InferenceSession(str(orig_dir / 'vision_tower.onnx'), providers=['CPUExecutionProvider'])
projector = ort.InferenceSession(str(staged_dir / 'projector_resampler.onnx'), providers=['CPUExecutionProvider'])

pixel_values = np.zeros((1, 3, 980, 980), dtype=np.float32)

start = time.time()
vision_out = vision.run(None, {'pixel_values': pixel_values})[0]
vision_cost = time.time() - start

start = time.time()
projected = projector.run(None, {'vision_hidden_states': vision_out.astype(np.float32, copy=False)})[0]
projector_cost = time.time() - start

print('vision_shape', vision_out.shape, 'vision_sec', round(vision_cost, 3))
print('projected_shape', projected.shape, 'projector_sec', round(projector_cost, 3))
print('preview', projected.reshape(-1)[:8].tolist())
