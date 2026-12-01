"""check_gpu.py - does onnxruntime really run on the GPU? (temporary diagnostic)"""
import glob
import os

import common                      # adds the NVIDIA DLL folders (see common.py)
import onnxruntime as ort

print("NVIDIA DLL folders found:", len(common.GPU_DLL_DIRS))
model = glob.glob(os.path.expanduser("~/.cache/rtmlib/hub/checkpoints/rtmpose-x*halpe26*.onnx"))[0]
s = ort.InferenceSession(model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print("providers in use:", s.get_providers())