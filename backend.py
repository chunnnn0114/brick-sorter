"""
網頁和組員程式之間的接口。app.py 只會呼叫這裡的 detect() 和 recommend()。

辨識：Yolanda 的 lego_recognizer 資料夾（找積木、認零件）
     + Olivia 的 color_recognizer 資料夾（認顏色，回傳 Rebrickable 色號）。
     Olivia 傳新版時，把新版的 src 和 references 蓋掉 color_recognizer 裡的同名資料夾就好。
     自己的電腦：用 ultralytics 跑 .pt 模型（和 Yolanda 的 recognize() 完全一樣）。
     免費網站：沒有 PyTorch，改用 onnx_engine.py 跑 .onnx 模型，結果相同、記憶體省很多。
     Yolanda 更新模型後，執行 python make_onnx.py 重做 .onnx 檔。
推薦：Amy 的 recommender.py + data 資料夾。
"""
import json
import os
import sys
import io
import tempfile
from collections import Counter
from functools import lru_cache

import cv2
from PIL import Image

try:    # Linux（網站）上限制記憶體區塊數，連續處理大照片時記憶體才不會越用越多
    import ctypes
    ctypes.CDLL("libc.so.6").mallopt(-8, 2)   # -8 是 M_ARENA_MAX
except (OSError, AttributeError):
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
RECOGNIZER_DIR = os.path.join(HERE, "lego_recognizer")
COLOR_DIR = os.path.join(HERE, "color_recognizer")
SAMPLE_DIR = os.path.join(HERE, "samples")
DATA_DIR = os.path.join(HERE, "data")


def _has_model():
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(os.path.join(RECOGNIZER_DIR, "weights", "detector.pt"))


import onnx_engine  # noqa: E402

ENGINE = "pt" if _has_model() else ("onnx" if onnx_engine.available() else None)
MODEL_READY = ENGINE is not None
# data 資料夾裡有 Rebrickable 的 CSV 就用 Amy 的推薦，沒有就用假資料
USE_MOCK_RECOMMEND = not os.path.exists(os.path.join(DATA_DIR, "sets.csv"))

CONFIDENCE_THRESHOLD = 0.5
MIN_PARTS = 10         # Amy 建議：網頁上不推薦 10 片以下的小套組
# 網站上如果上傳照片會當掉（記憶體不夠），把這個改成 False：網站只顯示範例照片的結果
ALLOW_ONLINE_UPLOADS = True
MAX_WEB_SIDE = 4160         # 網站版把比這個大的照片縮小，免得記憶體不夠（一般手機照片不受影響）  # 和 lego_recognizer/config.py 的 UNKNOWN_CONF 一樣

# 我們辨識的 24 種零件：型號 -> 顯示名稱（型號用 Rebrickable 的寫法）
PARTS = {
    # Brick
    "3001": "Brick 2x4", "3010": "Brick 1x4", "3003": "Brick 2x2",
    "3622": "Brick 1x3", "3005": "Brick 1x1", "2357": "Brick 2x2 Corner",
    # Plate
    "3021": "Plate 2x3", "3666": "Plate 1x6", "3795": "Plate 2x6", "6141": "Plate Round 1x1",
    # Tile
    "3068b": "Tile 2x2", "3069b": "Tile 1x2", "2431": "Tile 1x4", "87079": "Tile 2x4",
    # Slope（名稱的第一個數字是深度，第二個是寬度）
    "3039": "Slope 45 2x2", "3040b": "Slope 45 2x1", "3037": "Slope 45 2x4",
    "54200": "Slope 30 1x1", "85984": "Slope 30 1x2",
    "3660": "Slope Inverted 45 2x2", "3665": "Slope Inverted 45 2x1",
    # Curved
    "15068": "Slope Curved 2x2", "11477": "Slope Curved 2x1", "93273": "Slope Curved 4x1 Double",
}

# 模型輸出的型號和 Rebrickable 不同時，在這裡轉換
PART_ALIASES = {"3068": "3068b", "3069": "3069b", "3040": "3040b"}

# Rebrickable 的 color_id -> (名稱, 顯示用色碼)，從 Olivia 的候選色清單讀進來
UNKNOWN_COLOR = -1
ANY_COLOR = -2      # 「any color」層級的缺件清單用這個表示「什麼顏色都可以」


def _load_colors():
    colors = {UNKNOWN_COLOR: ("Unknown color", "#D5DADE"), ANY_COLOR: ("Any color", "#D5DADE")}
    path = os.path.join(COLOR_DIR, "references", "color_mapping.csv")
    if os.path.exists(path):
        import csv
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("palette_candidate") == "1":
                    colors[int(row["color_id"])] = (row["color_name"], "#" + row["hex_rgb"].strip())
    return colors


COLORS = _load_colors()

# Olivia 的 group_only：確定色系、不確定精確色號。網頁表格裡每個色系用一個專用代號（負數，不會和色號重疊）；
# 交給 Amy 時轉成她的格式：color_id 留空、color 填色系名稱。
FAMILIES = ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "brown", "tan"]
FAMILY_IDS = {f: -100 - i for i, f in enumerate(FAMILIES)}
_FAMILY_HEX = {"black": "#05131D", "white": "#FFFFFF", "gray": "#A0A5A9", "red": "#C91A09",
               "orange": "#FE8A18", "yellow": "#F2CD37", "green": "#237841", "blue": "#0055BF",
               "brown": "#582A12", "tan": "#E4CD9E"}
for _f, _cid in FAMILY_IDS.items():
    COLORS[_cid] = (f"{_f.title()} (exact shade unsure)", _FAMILY_HEX[_f])
if len(COLORS) == 2:    # 沒有 Olivia 的資料夾時，至少有常見的顏色可以選
    COLORS.update({0: ("Black", "#05131D"), 15: ("White", "#FFFFFF"), 4: ("Red", "#C91A09"),
                   14: ("Yellow", "#F2CD37"), 1: ("Blue", "#0055BF"), 2: ("Green", "#237841"),
                   25: ("Orange", "#FE8A18"), 19: ("Tan", "#E4CD9E"), 70: ("Reddish Brown", "#582A12"),
                   71: ("Light Bluish Gray", "#A0A5A9"), 72: ("Dark Bluish Gray", "#6C6E68")})


# ---------------------------------------------------------------- 對外的兩個函式

def detect(image, raw, sample_name=None):
    """
    image：轉正後的 PIL 圖片（RGB），raw：原始檔案的 bytes
    輸出：每塊積木一個 dict
        {"box": [x1, y1, x2, y2], "part_num": "3001", "color_id": 4, "confidence": 0.92}
    自己的電腦：都現場辨識。網站：範例照片用事先跑好的結果（一樣的結果，比較快），上傳的照片現場辨識。
    沒有模型、又不是範例照片時回傳 None。
    """
    if ENGINE == "pt":
        return _real_detect(image, raw)
    if sample_name and sample_name in _sample_results():
        return _sample_results()[sample_name]
    if MODEL_READY and ALLOW_ONLINE_UPLOADS:
        return _real_detect(image, raw)
    return None


def samples():
    """範例照片的檔名，依序排好。"""
    if not os.path.isdir(SAMPLE_DIR):
        return []
    return sorted(f for f in os.listdir(SAMPLE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def recommend(parts):
    """
    輸入：{("3001", 4): 2, ...}，也就是 (part_num, color_id) -> 數量
    輸出：每個模型一個 dict，缺最少的排前面
        {"set_num": "demo-1", "name": "Small House", "missing_count": 0,
         "missing": [{"part_num": "3003", "color_id": 2, "qty": 1}]}
    可以多給兩個欄位（沒有也能跑）：
        "total_parts"：這個模型總共幾片，會顯示進度條
        "img_url"：sets.csv 裡的圖片網址，會顯示在卡片上
    """
    if USE_MOCK_RECOMMEND:
        return _mock_recommend(parts)
    return _real_recommend(parts)


# ---------------------------------------------------------------- Amy 的推薦

@lru_cache(maxsize=1)
def _load_bom():
    import recommender
    return recommender.load_bom(DATA_DIR)


@lru_cache(maxsize=1)
def _color_groups():
    """Olivia 的 color_mapping.csv -> 色系（Amy 的 load_color_groups），再加上 group_only 的色系代號"""
    import recommender
    path = os.path.join(COLOR_DIR, "references", "color_mapping.csv")
    if not os.path.exists(path):
        return None
    return recommender.load_color_groups(path)


def _owned(parts):
    """
    網頁的 {(part_num, color_id): 數量} -> Amy 的 owned 表（part_num, color_id, color, have）。
    color_id 留空 = 沒有精確色號；color = Olivia 的色系（group_only 靠這欄做同色系比對）。
    """
    import pandas as pd
    groups = _color_groups() or {}
    family_of = {cid: fam for fam, cid in FAMILY_IDS.items()}
    rows = []
    for (p, c), q in parts.items():
        if c in family_of:                       # group_only
            rows.append((p, None, family_of[c], q))
        elif c == UNKNOWN_COLOR:                 # unknown
            rows.append((p, None, "unknown", q))
        else:                                    # matched / group_unknown / 手動選的色號
            rows.append((p, c, groups.get(c, "unknown"), q))
    df = pd.DataFrame(rows, columns=["part_num", "color_id", "color", "have"])
    df["part_num"] = df["part_num"].astype(str)
    return df.groupby(["part_num", "color_id", "color"], as_index=False, dropna=False)["have"].sum()


def _real_recommend(parts, limit=12):
    """
    照 Amy 的 recommend_tiers() 呼叫（exact -> same color family -> any color），recommender.py 不用改。
    supported_parts 用 PARTS 的 24 種：和 Amy 的 SUPPORTED_PARTS 一樣，只是 2x2 平滑磚用 Rebrickable 的 3068b。
    """
    import recommender

    bom, sets = _load_bom()
    groups = _color_groups()
    owned = _owned(parts)
    direct, almost = recommender.recommend_tiers(
        bom, sets, owned, color_groups=groups, supported_parts=list(PARTS), min_parts=MIN_PARTS)
    results = []
    for _, row in list(direct.iterrows()) + list(almost.iterrows()):
        if len(results) >= limit:     # 網頁最多顯示 12 個，只算這些的缺件清單
            break
        level = row["color_match"]
        opts = recommender.color_options(level, groups)
        gone = recommender.missing_parts(bom, owned, row["set_num"], supported_parts=list(PARTS), **opts)
        missing = []
        for _, m in gone.iterrows():
            if not opts["use_color"]:
                color = ANY_COLOR
            elif opts["color_map"]:
                color = str(m["color_id"])          # 色系名稱（例如 "gray"），或沒有色系的原色號
                color = int(color) if color.lstrip("-").isdigit() else color
            else:
                color = int(m["color_id"])
            missing.append({"part_num": str(m["part_num"]), "color_id": color, "qty": int(m["missing"])})
        results.append({
            "set_num": row["set_num"],
            "name": row["name"],
            "missing_count": int(row["total_missing"]),
            "missing": missing,
            "total_parts": int(row["total_need"]),
            "img_url": row["img_url"] if isinstance(row["img_url"], str) else "",
            "color_match": level,
            "unsupported": int(row.get("unsupported", 0) or 0),
        })
    return results


def closest(parts, n=6):
    """都推不出來時的備案：Amy 的 closest_sets()，只看零件形狀（any color）。"""
    if USE_MOCK_RECOMMEND:
        return []
    import recommender
    bom, sets = _load_bom()
    owned = _owned(parts)
    near = recommender.closest_sets(bom, sets, owned, n=n, use_color=False,
                                    supported_parts=list(PARTS), min_parts=MIN_PARTS)
    results = []
    for _, row in near.iterrows():
        gone = recommender.missing_parts(bom, owned, row["set_num"], use_color=False, supported_parts=list(PARTS))
        results.append({
            "set_num": row["set_num"], "name": row["name"],
            "missing_count": int(row["total_missing"]),
            "missing": [{"part_num": str(m["part_num"]), "color_id": ANY_COLOR, "qty": int(m["missing"])}
                        for _, m in gone.iterrows()],
            "total_parts": int(row["total_need"]),
            "img_url": row["img_url"] if isinstance(row["img_url"], str) else "",
            "color_match": "any color",
            "unsupported": int(row.get("unsupported", 0) or 0),
        })
    return results


# ---------------------------------------------------------------- Yolanda 的辨識

def _part_id(name):
    name = str(name).strip()
    return PART_ALIASES.get(name, name)


@lru_cache(maxsize=1)
def _sample_results():
    path = os.path.join(SAMPLE_DIR, "results.json")
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}


@lru_cache(maxsize=1)
def _detect_color():
    """載入 Olivia 的 detect_color；沒有她的資料夾就回傳 None。"""
    folder = os.path.join(COLOR_DIR, "src")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        from color_module import detect_color
    except ImportError:
        return None
    return detect_color


@lru_cache(maxsize=1)
def _yolanda():
    if RECOGNIZER_DIR not in sys.path:
        sys.path.insert(0, RECOGNIZER_DIR)
    import recognize
    return recognize


def _crop_box(img, box, crop_margin=0.05):
    """和 Yolanda 的 crop_box() 一樣：框每邊往外多留 5%，超出照片就切齊邊緣。"""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * crop_margin, (y2 - y1) * crop_margin
    return img.crop((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                     min(img.width, int(x2 + mx)), min(img.height, int(y2 + my))))


def _color_of(detect_color, crop):
    """
    Olivia v0.2 的四種 status：
      matched        -> 精確色號
      group_unknown  -> 精確色號（沒有色系，只做精確比對）
      group_only     -> 只有色系，用 FAMILY_IDS 的代號（只做同色系比對）
      unknown        -> 顏色未知
    """
    if detect_color is None:
        return UNKNOWN_COLOR
    # 和 Yolanda 的 recognize.py 一樣：Olivia 的 GrabCut 有隨機性，固定種子讓同一張照片每次結果相同
    cv2.setRNGSeed(42)
    result = detect_color(crop)
    status = result.get("status")
    if status in ("matched", "group_unknown") and result.get("color_id") is not None:
        return int(result["color_id"])
    if status == "group_only" and result.get("color") in FAMILY_IDS:
        return FAMILY_IDS[result["color"]]
    return UNKNOWN_COLOR


def recognize_file(path):
    """
    和 Yolanda 的 recognize() 步驟、參數都一樣（det_conf=0.4、crop_margin=0.05），
    只是顏色改拿 Olivia 回傳的精確色號 color_id，Amy 的推薦要用這個。
    """
    detect_color = _detect_color()
    img = Image.open(path).convert("RGB")
    if ENGINE == "pt":
        rec = _yolanda()
        detector, classifier = rec._models()
        boxes = rec.detect(detector, img, 0.4, "cpu")
        classify = lambda crop: rec.classify(classifier, crop, "cpu")  # noqa: E731
    else:
        boxes = onnx_engine.detect(img, 0.4)
        classify = onnx_engine.classify
    found = []
    for box in boxes:
        crop = _crop_box(img, box, 0.05)
        part, conf = classify(crop)
        found.append({"box": [int(v) for v in box],
                      "part_num": _part_id(part) if conf >= CONFIDENCE_THRESHOLD else "unknown",
                      "color_id": _color_of(detect_color, crop),
                      "confidence": round(float(conf), 3)})
    return found


def _real_detect(image, raw):
    original = Image.open(io.BytesIO(raw))
    rotated = original.getexif().get(274, 1) not in (0, 1)
    rotated = rotated or max(original.size) != max(image.size)     # 網站版有把大照片縮小
    # 照片沒有旋轉、沒縮小就直接用原檔（重新存檔會讓結果和 Yolanda 那邊不一樣）；
    # 有旋轉或縮小的，存成 PNG，框才會對到網頁上的照片
    fd, path = tempfile.mkstemp(suffix=".png" if rotated else ".jpg")
    try:
        with os.fdopen(fd, "wb") as f:
            if rotated:
                image.save(f, "PNG")
            else:
                f.write(raw)
        return recognize_file(path)
    finally:
        os.remove(path)
        _free_memory()


def _free_memory():
    """處理完大照片後，把用不到的記憶體還給系統（網站的記憶體有限）。"""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):    # Windows / Mac 沒有這個功能，略過
        pass


# ---------------------------------------------------------------- 假推薦（沒有 data 資料夾時）

_DEMO_BOM = {
    "Small House": {("3001", 4): 2, ("3003", 14): 2, ("3039", 1): 2},
    "Small Car": {("3001", 4): 1, ("3795", 0): 1, ("3005", 0): 4},
    "Tree": {("3003", 2): 2, ("3005", 70): 2},
}


def _mock_recommend(parts):
    have = Counter(parts)
    results = []
    for i, (name, bom) in enumerate(_DEMO_BOM.items(), start=1):
        missing = [
            {"part_num": p, "color_id": c, "qty": need - have[(p, c)]}
            for (p, c), need in bom.items() if need > have[(p, c)]
        ]
        results.append({"set_num": f"demo-{i}", "name": name,
                        "missing_count": sum(m["qty"] for m in missing), "missing": missing,
                        "total_parts": sum(bom.values())})
    return sorted(results, key=lambda r: r["missing_count"])
