"""Regression check after the ultralytics upgrade: pose weights still load and the keypoint API still matches tracker.py."""
import sys
import traceback

import numpy as np
import torch

print(f"[*] torch {torch.__version__} / cuda available: {torch.cuda.is_available()}")

from ultralytics import YOLO
import ultralytics

print(f"[*] ultralytics {ultralytics.__version__}")

model = YOLO(r"M:\MT\models\yolov8x-pose.pt")
print(f"[*] loaded task={model.task} params={sum(p.numel() for p in model.model.parameters()):,}")
print(f"[*] kpt_shape={getattr(model.model, 'kpt_shape', None)}")

frame = np.zeros((480, 640, 3), dtype=np.uint8)
results = model(source=frame, stream=False, verbose=False, device="cpu")
r = results[0]
kp = getattr(r, "keypoints", None)
print(f"[*] result keypoints type={type(kp).__name__} shape={None if kp is None else tuple(kp.data.shape)}")
flat = None if kp is None or kp.data.numel() == 0 else kp.data[0].cpu().numpy().flatten()
print(f"[*] flatten len={None if flat is None else len(flat)} (tracker expects 51)")

for name in ["src.config", "src.modules.tracker", "src.modules.refiner", "src.modules.gloss_text"]:
    try:
        __import__(name)
        print(f"[v] import ok: {name}")
    except Exception as exc:
        print(f"[!] import fail: {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=2)

import py_compile

for path in [r"M:\MT\main.py", r"M:\MT\src\app.py", r"M:\MT\src\config.py", r"M:\MT\src\modules\train_refiner.py"]:
    try:
        py_compile.compile(path, doraise=True)
        print(f"[v] compile ok: {path}")
    except Exception as exc:
        print(f"[!] compile fail: {path}: {exc}")

print("[v] regression check finished")
