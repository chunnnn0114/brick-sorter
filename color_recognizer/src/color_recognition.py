"""LEGO color recognition: dominant RGB -> CIE Lab -> Rebrickable Color ID.

CLI: python src/color_recognition.py samples/sample_3001.png
Integration: from color_recognition import ColorRecognizer
            recognizer = ColorRecognizer()
            result = recognizer.predict(crop_bgr, input_order='BGR')
"""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from color_palette import rgb_to_lab
from pixel_filter import read_rgb, filter_pixels
from dominant_color import estimate_colors, rgb_hex

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'hsv'
PALETTE = OUTPUT_DIR / 'color_palette.csv'
METHODS = ('Mean', 'Median', 'K-means')


class ColorRecognizer:
    """載入一次標準色票，重複辨識單顆積木；預設 K-means 尚待實驗驗證。"""
    def __init__(self, palette_path=PALETTE, method='K-means', max_delta_e=None, min_margin=None):
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        for value in (max_delta_e, min_margin):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError('Thresholds must be finite and nonnegative.')
        self.method = method
        self.max_delta_e = max_delta_e
        self.min_margin = min_margin
        self.palette = pd.read_csv(palette_path, dtype={'hex_rgb': str})
        required = {'color_id', 'color_name', 'hex_rgb', 'R', 'G', 'B'}
        if not required.issubset(self.palette.columns):
            raise ValueError(f'Missing palette columns: {required - set(self.palette.columns)}')
        if len(self.palette) < 2 or self.palette.color_id.duplicated().any():
            raise ValueError('Palette must contain at least two unique colors.')
        # 每次以同一個轉換函式計算參考色及查詢色，避免 Lab 數值格式不同。
        self.lab = rgb_to_lab(self.palette[['R','G','B']].to_numpy(dtype=np.float32))

    def match_rgb(self, rgb, method=None):
        """CIE76 色差；最小距離為候選色，不是機率。"""
        rgb = np.asarray(rgb, dtype=np.float32)
        if rgb.shape != (3,):
            raise ValueError('Expected one RGB triplet.')
        lab = rgb_to_lab(rgb)
        distances = np.linalg.norm(self.lab - lab, axis=1)
        order = np.argsort(distances, kind='stable')
        candidates = []
        for i in order[:3]:
            row = self.palette.iloc[int(i)]
            candidates.append({'color_id': int(row.color_id), 'color_name': str(row.color_name),
                               'reference_hex': '#' + str(row.hex_rgb).lstrip('#'),
                               'delta_e': float(distances[i])})
        best, second = candidates[:2]
        margin = second['delta_e'] - best['delta_e']
        reasons = []
        if self.max_delta_e is not None and best['delta_e'] > self.max_delta_e:
            reasons.append('distance above threshold')
        if self.min_margin is not None and margin < self.min_margin:
            reasons.append('ambiguous nearest colors')
        return {'method': method or self.method, 'estimated_rgb': [float(v) for v in rgb],
                'estimated_hex': rgb_hex(rgb), 'estimated_lab': [float(v) for v in lab],
                'color_id': None if reasons else best['color_id'],
                'color_name': 'Unknown' if reasons else best['color_name'],
                'delta_e': best['delta_e'], 'margin': margin, 'candidates': candidates,
                'status': 'unknown' if reasons else 'matched',
                'reason': '; '.join(reasons)}

    def predict(self, image, input_order='BGR', foreground_mask=None):
        """直接接收 YOLO 裁切圖 (uint8 H×W×3)。不必先產出中間 CSV。"""
        if input_order not in ('RGB','BGR'):
            raise ValueError('input_order must be RGB or BGR.')
        try:
            image = np.asarray(image)
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError('Expected uint8 H x W x 3 image.')
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if input_order == 'BGR' else image
            filtered = filter_pixels(rgb, mask=foreground_mask)
            estimates = estimate_colors(filtered['retained_rgb'])
            result = self.match_rgb(estimates['colors'][self.method])
            result['retained_pixels'] = int(estimates['n'])
            return result
        except (ValueError, cv2.error) as exc:
            # 分割失敗不要猜測顏色，也不要把背景當成積木送到 BOM。
            return {'method': self.method, 'color_id': None, 'color_name': 'Unknown',
                    'status': 'unknown', 'reason': str(exc), 'delta_e': None,
                    'margin': None, 'candidates': []}


def save_preview(image, results, path):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout='constrained')
    brown = '#51392E'
    axes[0,0].imshow(image); axes[0,0].set_title('Original image', color=brown, fontweight='bold')
    axes[0,0].axis('off')
    axes[0,1].axis('off'); axes[0,2].axis('off')
    axes[0,1].text(.05,.85,'Matching method',fontweight='bold',fontsize=13,color=brown)
    axes[0,1].text(.05,.65,'RGB → CIE Lab → ΔE76\nNearest candidate color',fontsize=11,color=brown,linespacing=1.7)
    axes[0,2].text(.05,.85,'Interpretation',fontweight='bold',fontsize=13,color=brown)
    axes[0,2].text(.05,.65,'Lower ΔE = closer color\nNot a probability or accuracy',fontsize=11,color=brown,linespacing=1.7)
    for ax,r in zip(axes[1],results):
        ax.set_title(r['method'],fontweight='bold',color=brown,fontsize=13); ax.axis('off')
        best=r['candidates'][0]
        for x,he,label in ((.06,r['estimated_hex'],'Estimated'),(.53,best['reference_hex'],'Reference')):
            ax.add_patch(Rectangle((x,.43),.41,.35,facecolor=he,edgecolor=brown))
            ax.text(x+.205,.83,label,ha='center',color=brown,fontsize=10)
            ax.text(x+.205,.36,he,ha='center',color=brown,fontsize=10)
        ax.text(.5,.23,f"{r['color_name']} | ID: {r['color_id']}",ha='center',color=brown,fontweight='bold',fontsize=12)
        ax.text(.5,.08,f"ΔE76 = {r['delta_e']:.2f}",ha='center',color=brown,fontsize=12)
        ax.set(xlim=(0,1),ylim=(0,1))
    fig.suptitle('Lab Color Matching | ' + path.stem.replace('_color_matching',''),fontsize=17,fontweight='bold',color=brown)
    fig.savefig(path,dpi=180,facecolor='white'); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image',type=Path)
    p.add_argument('--palette',type=Path,default=PALETTE)
    p.add_argument('--dominant-csv',type=Path,help='Override previous dominant color CSV')
    p.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    p.add_argument('--method',choices=METHODS,default='K-means')
    p.add_argument('--max-delta-e',type=float,default=None)
    p.add_argument('--min-margin',type=float,default=None)
    args=p.parse_args()
    try:
        recognizer=ColorRecognizer(args.palette,args.method,args.max_delta_e,args.min_margin)
        source=args.dominant_csv or OUTPUT_DIR / f'{args.image.stem}_dominant_colors.csv'
        data=pd.read_csv(source).set_index('method')
        results=[recognizer.match_rgb(data.loc[m,['R','G','B']].to_numpy(dtype=float),m) for m in METHODS]
        out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
        stem=args.image.stem
        rows=[]
        for r in results:
            rows.append({k:r[k] for k in ('method','estimated_hex','color_id','color_name','delta_e','margin','status','reason')} | {'reference_hex':r['candidates'][0]['reference_hex'],'second_color':r['candidates'][1]['color_name']})
            print(f"{r['method']:8s} {r['color_name']} (ID={r['color_id']}) | ΔE76={r['delta_e']:.2f} | margin={r['margin']:.2f}")
        csv_path=out/f'{stem}_color_matching.csv'; pd.DataFrame(rows).to_csv(csv_path,index=False,encoding='utf-8-sig',float_format='%.4f')
        chosen=next(r for r in results if r['method']==args.method)
        json_path=out/f'{stem}_color_prediction.json'; json_path.write_text(json.dumps(chosen,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        png_path=out/f'{stem}_color_matching.png'; save_preview(read_rgb(args.image),results,png_path)
        print('Selected method (provisional):',args.method)
        print('Color ID:',chosen['color_id'],'| Color Name:',chosen['color_name'])
        for path in (csv_path,json_path,png_path): print('Saved:',path)
    except (OSError,ValueError,KeyError,cv2.error) as exc:
        p.exit(1,f'Color matching failed: {exc}\n')


if __name__=='__main__':
    main()
