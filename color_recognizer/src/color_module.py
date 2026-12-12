"""LEGO B color integration v0.2. PIL or uint8 RGB; OpenCV BGR via input_order.
Broad family and exact ID are separately gated; conf is NOT a probability.
"""
from pathlib import Path
from functools import lru_cache
import argparse
import json
import math
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from color_palette import load_palette, rgb_to_lab
from color_recognition import METHODS
from pixel_filter import filter_pixels
from dominant_color import estimate_colors, rgb_hex

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'red','blue','yellow','green','orange','white','black','gray','tan','brown'}
MAX_SIDE = 512
MAX_DELTA_E = 35.0
MIN_MARGIN = 1.0       # 不同色系門檻
EXACT_MIN_MARGIN = 3.0 # 精確色號維持較保守的門檻
LIGHTNESS_WEIGHT = 0.5
BRIGHTNESS_GAIN = 1.3  # 渲染圖開發實驗的補償值；真實照片仍待驗證
UNKNOWN_TIE = 3.0      # 只在非十色候選色本身不明確時允許廣義色系競爭
DEFAULT_METHOD = 'Mean'

@lru_cache(maxsize=1)
def _load_palette():
    mapping = pd.read_csv(ROOT/'references'/'color_mapping.csv', dtype={'hex_rgb':str})
    selected = mapping.loc[mapping.palette_candidate.eq(1)].copy()
    if selected.color_id.duplicated().any() or not set(selected.color_group).issubset(GROUPS|{'unknown'}):
        raise ValueError('Invalid color mapping')
    palette = load_palette(ROOT/'references'/'colors.csv',selected.color_id.tolist())
    info = selected.set_index('color_id').loc[palette.color_id]
    if list(info.hex_rgb.str.upper()) != list(palette.hex_rgb):
        raise ValueError('Reference HEX mismatch')
    return palette, rgb_to_lab(palette[['R','G','B']].to_numpy(dtype=np.float32)), info.color_group.to_numpy(), info.group_status.to_numpy()

def _unknown(reason, method):
    return {'color':'unknown','conf':0.0,'color_id':None,'color_name':'Unknown','status':'unknown','reason':reason,'method':method,'delta_e':None,'margin':None,'exact_margin':None,'exact_status':'unknown','estimated_hex':None,'group_status':None,'candidates':[]}

def _score(d,m):
    return round(float(np.clip(math.exp(-d/30)*(1-math.exp(-max(0,m)/10)),0,1)),4)

def _match(raw, method, max_delta_e, min_margin, brightness_gain, lightness_weight):
    palette, ref_lab, groups, statuses = _load_palette()
    corrected = np.clip(np.asarray(raw,dtype=np.float32)*brightness_gain,0,255)
    lab = rgb_to_lab(corrected)
    # delta_e 保留標準 CIE76 的定義；weighted_distance 才是新決策依據。
    raw_dist = np.linalg.norm(ref_lab-lab,axis=1)
    dist = np.linalg.norm((ref_lab-lab)*np.array([lightness_weight,1,1]),axis=1)
    order = np.argsort(dist,kind='stable'); best, second = map(int,order[:2]); exact_margin=float(dist[second]-dist[best]); exact_ok=bool(dist[best]<=max_delta_e and exact_margin>=EXACT_MIN_MARGIN)
    known=np.flatnonzero(groups!='unknown'); known_best=int(known[np.argmin(dist[known])]); chosen=best
    # 保留 12 個無色系色的精確比對；只有精確候選本身模糊且已知色系非常接近，才允許色系備援。
    if groups[best]=='unknown' and not exact_ok and dist[known_best]-dist[best]<=UNKNOWN_TIE:
        chosen=known_best
    group=str(groups[chosen]); other=known[groups[known]!=group]
    group_margin=float(np.min(dist[other])-dist[chosen]) if len(other) else 0.0
    group_ok=bool(group!='unknown' and dist[chosen]<=max_delta_e and group_margin>=min_margin)
    # 色系正確不代表精確色號正確，前兩名同色系時允許 group_only，不把猜測送進精確 BOM。
    exact_ok=exact_ok and (groups[best]=='unknown' or group_ok) and chosen==best
    if group_ok and exact_ok:
        status='matched'; reason=''
    elif group_ok:
        status='group_only'; reason='Broad family matched; exact color ID ambiguous or unavailable'
    elif exact_ok and groups[best]=='unknown':
        status='group_unknown'; reason='Exact ID matched; no approved broad family'
    else:
        status='unknown'; reason='Distance or different-family margin below acceptance requirements'
    cand=[]
    for i in order[:3]:
        row=palette.iloc[int(i)]; cand.append({'color_id':int(row.color_id),'color_name':str(row.color_name),'reference_hex':'#'+str(row.hex_rgb).lstrip('#'),'delta_e':float(raw_dist[i]),'weighted_distance':float(dist[i])})
    row=palette.iloc[best]
    return {'method':method,'estimated_rgb':[float(x) for x in raw],'estimated_hex':rgb_hex(raw),'estimated_lab':[float(x) for x in rgb_to_lab(np.asarray(raw,dtype=np.float32))],
            'corrected_hex':rgb_hex(corrected),'corrected_lab':[float(x) for x in lab],
            'color_id':int(row.color_id) if exact_ok else None,'color_name':str(row.color_name) if exact_ok else 'Unknown',
            'delta_e':float(raw_dist[chosen]),'weighted_distance':float(dist[chosen]),'margin':group_margin if group_ok or group!='unknown' else exact_margin,'exact_margin':exact_margin,
            'candidates':cand,'status':status,'reason':reason,'color':group if group_ok else 'unknown',
            'conf':_score(float(dist[chosen]),group_margin) if group_ok else 0.0,
            'group_status':str(statuses[chosen]) if group_ok or exact_ok else None,'exact_status':'matched' if exact_ok else 'unknown',
            'brightness_gain':float(brightness_gain),'lightness_weight':float(lightness_weight)}

def detect_color(crop, *, input_order='RGB', method=DEFAULT_METHOD, max_delta_e=MAX_DELTA_E, min_margin=MIN_MARGIN, brightness_gain=BRIGHTNESS_GAIN, lightness_weight=LIGHTNESS_WEIGHT):
    """Same calling API as v0.1. status=unknown/group_only has no exact ID.
    group_unknown keeps a reliable exact ID but has no broad color family.
    min_margin and max_delta_e apply to weighted Lab distances in v0.2.
    """
    if input_order not in ('RGB','BGR'): raise ValueError('input_order must be RGB or BGR')
    if method not in METHODS: raise ValueError(f'method must be one of {METHODS}')
    for x in (max_delta_e,min_margin,brightness_gain,lightness_weight):
        if not np.isfinite(x) or x<0: raise ValueError('Parameters must be finite and nonnegative')
    if brightness_gain<=0 or lightness_weight<=0: raise ValueError('Gain and lightness weight must be positive')
    _load_palette() # 設定錯誤應明確報錯，不應吞成 unknown
    try:
        if isinstance(crop,Image.Image): rgb=np.asarray(ImageOps.exif_transpose(crop).convert('RGB'))
        else:
            rgb=np.asarray(crop)
            if rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8: return _unknown('Expected uint8 H x W x 3 image',method)
            if input_order=='BGR': rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
        if rgb.size==0 or min(rgb.shape[:2])<12: return _unknown('Empty crop or image side shorter than 12 pixels',method)
        h,w=rgb.shape[:2]
        if max(h,w)>MAX_SIDE:
            s=MAX_SIDE/max(h,w); rgb=cv2.resize(rgb,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_AREA)
        filtered=filter_pixels(np.ascontiguousarray(rgb)); p=filtered['retained_rgb']
        # Mean/Median 不需跑 K-means，降低 demo 運算量。
        if method=='Mean': raw=p.mean(axis=0,dtype=np.float64)
        elif method=='Median': raw=np.median(p,axis=0)
        else: raw=estimate_colors(p)['colors']['K-means']
        result=_match(raw,method,max_delta_e,min_margin,brightness_gain,lightness_weight); result['retained_pixels']=int(len(p)); return result
    except (ValueError,TypeError,cv2.error) as exc: return _unknown(str(exc),method)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('image',type=Path); p.add_argument('--method',choices=METHODS,default=DEFAULT_METHOD); p.add_argument('--brightness-gain',type=float,default=BRIGHTNESS_GAIN); p.add_argument('--lightness-weight',type=float,default=LIGHTNESS_WEIGHT); args=p.parse_args()
    with Image.open(args.image) as im: result=detect_color(im,method=args.method,brightness_gain=args.brightness_gain,lightness_weight=args.lightness_weight)
    s=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False); print(s); out=ROOT/'outputs'/'integration'; out.mkdir(parents=True,exist_ok=True); path=out/f'{args.image.stem}_module_prediction.json'; path.write_text(s,encoding='utf-8'); print('Saved:',path)

if __name__=='__main__': main()
