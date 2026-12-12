"""LEGO B module integration API (v0.1, provisional).
Input: PIL image or uint8 RGB array. For OpenCV BGR, set input_order='BGR'.
conf is an uncalibrated heuristic, NOT a probability.
"""
from pathlib import Path
from functools import lru_cache
from io import StringIO
import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from color_palette import load_palette
from color_recognition import ColorRecognizer, METHODS

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'red', 'blue', 'yellow', 'green', 'orange', 'white', 'black', 'gray', 'tan', 'brown'}
MAX_SIDE = 512  # 降低大尺寸影像的 GrabCut 運算量；小圖保持原始尺寸
MAX_DELTA_E = 35.0  # 初始拒絕門檻，尚未驗證
MIN_MARGIN = 3.0   # 初始拒絕門檻，尚未驗證


@lru_cache(maxsize=8)
def _load_recognizer(method, max_delta_e, min_margin):
    # 使用交接資料中標註的候選色，保留非十類顏色以免強制配對。
    mapping = pd.read_csv(ROOT / 'references' / 'color_mapping.csv', dtype={'hex_rgb': str})
    selected = mapping.loc[mapping['palette_candidate'].eq(1)].copy()
    if selected['color_id'].duplicated().any():
        raise ValueError('Duplicate candidate color IDs in color_mapping.csv')
    if not set(selected['color_group']).issubset(GROUPS | {'unknown'}):
        raise ValueError('Unexpected color group in color_mapping.csv')
    palette = load_palette(ROOT / 'references' / 'colors.csv', selected['color_id'].tolist())
    check = selected.set_index('color_id').loc[palette['color_id']]
    if list(check['hex_rgb'].str.upper()) != list(palette['hex_rgb']):
        raise ValueError('Reference HEX values do not agree between mapping and colors.csv')
    # 原本 ColorRecognizer 使用 pandas.read_csv，可直接接收記憶體 CSV。
    # 不修改原始五支程式，也不依賴 outputs/hsv 的舊 20 色色票。
    recognizer = ColorRecognizer(StringIO(palette.to_csv(index=False)), method,
                                 max_delta_e, min_margin)
    groups = selected.set_index('color_id')[['color_group', 'group_status']].to_dict('index')
    return recognizer, groups


def _unknown(reason, method):
    return {'color': 'unknown', 'conf': 0.0, 'color_id': None,
            'color_name': 'Unknown', 'status': 'unknown', 'reason': reason,
            'method': method, 'delta_e': None, 'margin': None,
            'estimated_hex': None, 'group_status': None, 'candidates': []}


def detect_color(crop, *, input_order='RGB', method='K-means',
                 max_delta_e=MAX_DELTA_E, min_margin=MIN_MARGIN):
    """Return A's color/conf plus exact Rebrickable fields for C.

    PIL images always use RGB. NumPy arrays default to RGB; explicitly specify BGR
    for OpenCV. Exact Color ID and broad group are separate. If a match is outside
    the ten broad groups, preserve its exact ID but return color='unknown'.
    Rejected/invalid crops return color_id=None. No model training or files written.
    Thresholds and score are provisional and must be validated before deployment.
    """
    if input_order not in ('RGB', 'BGR'):
        raise ValueError('input_order must be RGB or BGR')
    if method not in METHODS:
        raise ValueError(f'method must be one of {METHODS}')
    # 設定檔錯誤直接報錯，避免默默將整批辨識標記為 unknown。
    recognizer, groups = _load_recognizer(method, max_delta_e, min_margin)
    try:
        if isinstance(crop, Image.Image):
            rgb = np.asarray(ImageOps.exif_transpose(crop).convert('RGB'))
        else:
            rgb = np.asarray(crop)
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                return _unknown('Expected nonempty uint8 H x W x 3 image', method)
            if input_order == 'BGR':
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        if rgb.size == 0 or min(rgb.shape[:2]) < 12:
            return _unknown('Empty crop or image side shorter than 12 pixels', method)
        h, w = rgb.shape[:2]
        if max(h, w) > MAX_SIDE:
            scale = MAX_SIDE / max(h, w)
            rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA)
        result = recognizer.predict(np.ascontiguousarray(rgb), input_order='RGB')
    except (ValueError, TypeError, cv2.error) as exc:
        return _unknown(str(exc), method)
    color_id = result.get('color_id')
    group_info = groups.get(color_id, {})
    group = group_info.get('color_group', 'unknown')
    distance = result.get('delta_e')
    margin = result.get('margin')
    # 越接近標準色、與第二名距離越大，分數越高。不是校準機率。
    conf = (math.exp(-distance / 30.0) * (1.0 - math.exp(-margin / 10.0))
            if group != 'unknown' and distance is not None and margin is not None else 0.0)
    result['color'] = group
    result['conf'] = round(float(np.clip(conf, 0.0, 1.0)), 4)
    result['group_status'] = group_info.get('group_status')
    if color_id is not None and group == 'unknown':
        result['status'] = 'group_unknown'
        result['reason'] = 'Exact candidate has no approved/proposed broad group'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--method', choices=METHODS, default='K-means')
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = detect_color(image, method=args.method)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    out = ROOT / 'outputs' / 'integration'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'{args.image.stem}_module_prediction.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Saved: {path}')


if __name__ == '__main__':
    main()
