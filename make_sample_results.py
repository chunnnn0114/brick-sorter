"""
重做範例照片的辨識結果 samples/results.json（網站上沒有模型時會用到）。
Yolanda 或 Olivia 更新程式後執行一次：python make_sample_results.py
"""
import json
import os

import backend

results = {}
for name in backend.samples():
    results[name] = backend.recognize_file(os.path.join(backend.SAMPLE_DIR, name))
    known = sum(d["color_id"] != backend.UNKNOWN_COLOR for d in results[name])
    print(f"{name}: {len(results[name])} bricks, {known} with a known color")
with open(os.path.join(backend.SAMPLE_DIR, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=1)
