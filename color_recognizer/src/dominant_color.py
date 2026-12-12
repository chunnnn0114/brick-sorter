"""Compare dominant RGB color estimators on an existing retained-pixel mask.
Usage: python src/dominant_color.py samples/sample_3001.png
"""
from pathlib import Path
import argparse
import csv
import cv2
import numpy as np
from PIL import Image
from pixel_filter import read_rgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'hsv'


def rgb_hex(rgb):
    return '#' + ''.join(f'{v:02X}' for v in np.clip(np.rint(rgb), 0, 255).astype(int))


def estimate_colors(pixels, k=3, seed=42):
    """Return RGB estimates and diagnostics; K-means uses Euclidean RGB distance."""
    pixels = np.asarray(pixels)
    if pixels.ndim != 2 or pixels.shape[1] != 3 or len(pixels) == 0:
        raise ValueError('Expected nonempty (N, 3) retained RGB pixels.')
    if not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 255)):
        raise ValueError('RGB pixels must be finite and in [0, 255].')
    if k < 1:
        raise ValueError('k must be at least 1.')
    # 平均與中位數皆使用完整保留像素，不包含背景填充色。
    data = pixels.astype(np.float32)
    mean = data.mean(axis=0, dtype=np.float64)
    median = np.median(data, axis=0)
    # 大圖最多抽五萬個像素擬合分群，避免不必要的記憶體與運算成本。
    rng = np.random.default_rng(seed)
    fit = data if len(data) <= 50000 else data[rng.choice(len(data), 50000, replace=False)]
    actual_k = min(k, len(np.unique(fit, axis=0)))
    cv2.setRNGSeed(seed)
    if actual_k == 1:
        centers = fit.mean(axis=0, keepdims=True)
    else:
        _, _, centers = cv2.kmeans(np.ascontiguousarray(fit), actual_k, None,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1),
            10, cv2.KMEANS_PP_CENTERS)
    # 用全部保留像素重新計算各群所占比例，分批以節省記憶體。
    counts = np.zeros(actual_k, dtype=np.int64)
    for start in range(0, len(data), 50000):
        batch = data[start:start+50000]
        labels = ((batch[:, None, :] - centers[None, :, :])**2).sum(axis=2).argmin(axis=1)
        counts += np.bincount(labels, minlength=actual_k)
    order = np.argsort(-counts, kind='stable')
    centers, counts = centers[order], counts[order]
    return {'colors': {'Mean': mean, 'Median': median, 'K-means': centers[0]},
            'centers': centers, 'counts': counts, 'n': len(data)}


def save_results(rgb, mask, result, stem, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for method, color in result['colors'].items():
        rows.append({'method': method, 'R': round(float(color[0]), 4),
                     'G': round(float(color[1]), 4), 'B': round(float(color[2]), 4),
                     'hex_rgb': rgb_hex(color), 'retained_pixels': result['n'],
                     'dominant_cluster_pct': round(100*result['counts'][0]/result['n'], 2) if method == 'K-means' else ''})
    csv_path = output_dir / f'{stem}_dominant_colors.csv'
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    clusters_path = output_dir / f'{stem}_color_clusters.csv'
    with clusters_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f); writer.writerow(['cluster_rank','R','G','B','hex_rgb','pixel_count','pixel_pct'])
        for i, (center, count) in enumerate(zip(result['centers'], result['counts']), 1):
            writer.writerow([i, *[round(float(x),4) for x in center], rgb_hex(center), int(count), round(100*count/result['n'],2)])
    # 薄荷巧克力配色僅用於圖表文字與裝飾；色票忠實呈現實際 RGB。
    fig = plt.figure(figsize=(10, 6.3), layout='constrained')
    gs = fig.add_gridspec(2, 6, height_ratios=[1, .8])
    filtered = np.full_like(rgb, 235); filtered[mask] = rgb[mask]
    for slot, pic, title in [(gs[0,:2],rgb,'Original image'),(gs[0,2:4],filtered,'Retained pixels')]:
        ax = fig.add_subplot(slot); ax.imshow(pic); ax.set_title(title, color='#51392E', fontweight='bold'); ax.axis('off')
    ax = fig.add_subplot(gs[0,4:]); ax.axis('off'); ax.set_title('K-means clusters', color='#51392E', fontweight='bold')
    y = .83
    for center, count in zip(result['centers'],result['counts']):
        pct = 100*count/result['n']
        ax.add_patch(Rectangle((.06,y-.09),.22,.13,facecolor=rgb_hex(center),edgecolor='#51392E',linewidth=.8))
        ax.text(.34,y-.02,f'{rgb_hex(center)}  |  {pct:.1f}%',va='center',color='#51392E',fontsize=10)
        y -= min(.22, .78/len(result['counts']))
    ax.set(xlim=(0,1),ylim=(0,1))
    for i,row in enumerate(rows):
        ax = fig.add_subplot(gs[1,2*i:2*i+2]); ax.axis('off')
        ax.set_title(row['method'],color='#51392E',fontweight='bold',fontsize=13)
        ax.add_patch(Rectangle((.08,.34),.84,.56,facecolor=row['hex_rgb'],edgecolor='#51392E',linewidth=1))
        ax.text(.5,.22,row['hex_rgb'],ha='center',color='#51392E',fontsize=12,fontweight='bold')
        ax.text(.5,.08,'RGB ('+', '.join(str(round(row[c])) for c in 'RGB')+')',ha='center',fontsize=10,color='#51392E')
        ax.set(xlim=(0,1),ylim=(0,1))
    fig.suptitle(f'Dominant Color Extraction | {stem}\n{result["n"]:,} retained pixels · RGB estimates, not final color IDs',fontsize=15,fontweight='bold',color='#51392E')
    png_path = output_dir / f'{stem}_dominant_color.png'
    fig.savefig(png_path,dpi=180,facecolor='white'); plt.close(fig)
    for row in rows:
        print(f"{row['method']:8s} RGB=({row['R']:.2f}, {row['G']:.2f}, {row['B']:.2f}) {row['hex_rgb']}")
    print(f"Largest cluster: {rows[-1]['dominant_cluster_pct']:.2f}% (not classification confidence)")
    for path in (csv_path,clusters_path,png_path): print('Saved:',path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',type=Path)
    parser.add_argument('--mask',type=Path,help='Override path to retained pixel mask')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT_DIR)
    parser.add_argument('--k',type=int,choices=range(1,5),default=3)
    args = parser.parse_args()
    mask_path = args.mask or OUTPUT_DIR / f'{args.image.stem}_retained_mask.png'
    try:
        rgb = read_rgb(args.image)
        with Image.open(mask_path) as im: mask = np.asarray(im.convert('L')) > 127
        if mask.shape != rgb.shape[:2]: raise ValueError('Mask and image dimensions differ.')
        if not mask.any(): raise ValueError('No retained pixels; inspect the pixel filter.')
        result = estimate_colors(rgb[mask], k=args.k)
        print('Retained pixels:',result['n'])
        save_results(rgb,mask,result,args.image.stem,args.output_dir)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1,f'Dominant color extraction failed: {exc}\n')


if __name__ == '__main__':
    main()
