"""
Yolanda 更新模型（weights 裡的 .pt）後執行：python make_onnx.py
會重做網站用的 .onnx 檔，並用範例照片確認兩種格式的結果一樣。需要 ultralytics。
"""
import os

from PIL import Image
from ultralytics import YOLO

import backend
import onnx_engine

w = onnx_engine.WEIGHTS
YOLO(os.path.join(w, "detector.pt"), task="detect").export(format="onnx", imgsz=640, dynamic=True, simplify=True)
YOLO(os.path.join(w, "classifier.pt"), task="classify").export(format="onnx", imgsz=224, simplify=True)
onnx_engine._sessions.cache_clear()

rec = backend._yolanda()
det, cls = rec._models()
diffs = 0
for name in backend.samples():
    img = Image.open(os.path.join(backend.SAMPLE_DIR, name)).convert("RGB")
    a, b = rec.detect(det, img, 0.4, "cpu"), onnx_engine.detect(img, 0.4)
    diffs += sorted(a) != sorted(b)
    for box in a:
        crop = backend._crop_box(img, box)
        diffs += rec.classify(cls, crop, "cpu")[0] != onnx_engine.classify(crop)[0]
print("ONNX matches the .pt models" if diffs == 0 else f"WARNING: {diffs} differences between ONNX and .pt")
