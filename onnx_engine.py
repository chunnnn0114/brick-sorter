"""
網站用的辨識引擎：用 onnxruntime 跑 Yolanda 的模型（ONNX 格式），不需要 PyTorch，記憶體省很多。
前處理和後處理照 ultralytics 的做法寫，結果和用 .pt 跑的一樣（make_onnx.py 會比對）。
自己的電腦有裝 ultralytics 時不會用到這個檔案。
"""
import ast
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "lego_recognizer", "weights")
DET_SIZE, CLS_SIZE, STRIDE = 640, 224, 32
NMS_IOU = 0.7


def available():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return all(os.path.exists(os.path.join(WEIGHTS, f)) for f in ("detector.onnx", "classifier.onnx"))


@lru_cache(maxsize=1)
def _sessions():
    import onnxruntime as ort
    opts = ort.SessionOptions()
    det = ort.InferenceSession(os.path.join(WEIGHTS, "detector.onnx"), opts, providers=["CPUExecutionProvider"])
    cls = ort.InferenceSession(os.path.join(WEIGHTS, "classifier.onnx"), opts, providers=["CPUExecutionProvider"])
    names = ast.literal_eval(cls.get_modelmeta().custom_metadata_map["names"])
    return det, cls, {int(k): v for k, v in names.items()}


def _letterbox(rgb):
    h, w = rgb.shape[:2]
    r = min(DET_SIZE / h, DET_SIZE / w)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    dw, dh = (DET_SIZE - nw) % STRIDE / 2, (DET_SIZE - nh) % STRIDE / 2
    if (w, h) != (nw, nh):
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    rgb = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return rgb, r, (left, top)


def _nms(boxes, scores, iou):
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0]); yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2]); yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
        order = order[1:][inter / (area(boxes[i]) + area(boxes[order[1:]]) - inter + 1e-9) <= iou]
    return keep


def detect(img, det_conf=0.4):
    """img：PIL RGB。回傳 [(x1, y1, x2, y2), ...]，和 Yolanda 的 detect() 一樣是整數。"""
    det, _, _ = _sessions()
    rgb = np.asarray(img.convert("RGB"))
    padded, r, (left, top) = _letterbox(rgb)
    x = padded.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    out = det.run(None, {det.get_inputs()[0].name: x})[0][0]          # (5, N)：cx, cy, w, h, score
    out = out.T[out[4] > det_conf]
    if not len(out):
        return []
    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
    keep = _nms(boxes, out[:, 4], NMS_IOU)
    boxes, scores = boxes[keep], out[keep, 4]
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - left) / r).clip(0, rgb.shape[1])
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - top) / r).clip(0, rgb.shape[0])
    return [tuple(int(v) for v in b) for b in boxes]


def classify(crop):
    """crop：PIL RGB。回傳 (類別名稱, 信心值)。"""
    _, cls, names = _sessions()
    w, h = crop.size
    if w <= h:
        size = (CLS_SIZE, int(CLS_SIZE * h / w))
    else:
        size = (int(CLS_SIZE * w / h), CLS_SIZE)
    im = crop.convert("RGB").resize(size, Image.BILINEAR)
    left = int(round((im.width - CLS_SIZE) / 2.0)); top = int(round((im.height - CLS_SIZE) / 2.0))
    im = im.crop((left, top, left + CLS_SIZE, top + CLS_SIZE))
    x = np.asarray(im, np.float32).transpose(2, 0, 1)[None] / 255.0
    p = cls.run(None, {cls.get_inputs()[0].name: x})[0][0]
    i = int(p.argmax())
    return names[i], float(p[i])
