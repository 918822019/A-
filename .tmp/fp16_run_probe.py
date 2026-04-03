from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

model_dir = Path('/Users/wangzeyu.67/A-/edge_inference/models/staged_models')
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL

vision = ort.InferenceSession(str(model_dir / 'vision_tower.onnx'), sess_options=so, providers=['CPUExecutionProvider'])
projector = ort.InferenceSession(str(model_dir / 'projector_resampler.onnx'), sess_options=so, providers=['CPUExecutionProvider'])

pixel_values = np.zeros((1, 3, 980, 980), dtype=np.float32)
start = time.time()
vision_out = vision.run(None, {'pixel_values': pixel_values})[0]
vision_cost = time.time() - start
print('vision_shape', vision_out.shape, 'dtype', vision_out.dtype, 'sec', round(vision_cost, 3))

start = time.time()
projected = projector.run(None, {'vision_hidden_states': vision_out.astype(np.float32, copy=False)})[0]
projector_cost = time.time() - start
print('projected_shape', projected.shape, 'dtype', projected.dtype, 'sec', round(projector_cost, 3))
print('preview', projected.reshape(-1)[:8].tolist())
