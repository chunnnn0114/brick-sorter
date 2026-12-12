"""LEGO 零件辨識（組員 A）：偵測＋分類＋顏色，輸出零件清單。

  from recognize import recognize
  recognize("photo.jpg", device="cpu")
  # [{"part": "3001", "conf": 0.93, "box": [x1, y1, x2, y2], "color": "red", "color_conf": 0.82}, ...]

分類信心度低於 UNKNOWN_CONF（config.py）標成 "unknown"。
顏色：這個資料夾裡有組員 B 的 color_module.py 就用它，沒有就用 color_stub.py（一律回傳 "unknown"）。
命令列試跑：python recognize.py 照片.jpg
"""
import json
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))   # 從別的資料夾 import 時也找得到 config／color 模組
from config import WEIGHTS, CLS_IMGSZ, DET_IMGSZ, UNKNOWN_CONF

try:
    from color_module import detect_color   # 組員 B 的顏色模組
except ImportError:
    from color_stub import detect_color


@lru_cache(maxsize=1)
def _models():
    return (YOLO(str(WEIGHTS["detector"]), task="detect"),
            YOLO(str(WEIGHTS["classifier"]), task="classify"))


def detect(detector, img, det_conf=0.4, device=None):
    res = detector.predict(img, conf=det_conf, imgsz=DET_IMGSZ, device=device, verbose=False)[0]
    return [tuple(map(int, b)) for b in res.boxes.xyxy.cpu().numpy()]


def crop_box(img, box, crop_margin=0.05):
    """偵測框每邊往外多留 crop_margin，超出照片就切齊邊緣。"""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * crop_margin, (y2 - y1) * crop_margin
    return img.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                     min(img.width, int(x2 + mx)), min(img.height, int(y2 + my))))


def classify(classifier, crop, device=None):
    p = classifier.predict(crop, imgsz=CLS_IMGSZ, device=device, verbose=False)[0].probs
    return classifier.names[int(p.top1)], float(p.top1conf)


def recognize(image_path, det_conf=0.4, crop_margin=0.05, device=None):
    """device=None 自動選（有 GPU 用 GPU）；沒有 GPU 的電腦用 device="cpu"。"""
    detector, classifier = _models()
    img = Image.open(image_path).convert("RGB")
    items = []
    for box in detect(detector, img, det_conf, device):
        crop = crop_box(img, box, crop_margin)
        part, conf = classify(classifier, crop, device)
        color = detect_color(crop)
        items.append({"part": part if conf >= UNKNOWN_CONF else "unknown",
                      "conf": round(conf, 3),
                      "box": list(box),
                      "color": color["color"],
                      "color_conf": round(float(color["conf"]), 3)})
    return items


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("用法：python recognize.py 照片.jpg")
    items = recognize(sys.argv[1], device="cpu")
    print(json.dumps(items, indent=2, ensure_ascii=False))
    print("零件清單：", Counter((i["part"], i["color"]) for i in items))
