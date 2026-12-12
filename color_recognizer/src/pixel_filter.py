"""Foreground segmentation and conservative HSV filtering for cropped LEGO images.

Usage: python src/pixel_filter.py samples/sample_3001.png
The mask is a heuristic, not a verified ground-truth segmentation.
"""
from pathlib import Path
import argparse
import csv

import cv2
import numpy as np
from PIL import Image, ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'hsv'


def read_rgb(path):
    """Read RGB uint8, including Windows paths and EXIF orientation."""
    with Image.open(path) as image:
        return np.array(ImageOps.exif_transpose(image).convert('RGB'))


def foreground_mask(rgb, iterations=5):
    """GrabCut baseline: assumes one brick and some background at crop edges."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected RGB uint8 image (H, W, 3).')
    h, w = rgb.shape[:2]
    if min(h, w) < 12:
        raise ValueError('Image is too small for foreground segmentation.')
    if iterations < 1:
        raise ValueError('iterations must be positive.')
    # 以窄邊框初始化背景，其餘區域由 GrabCut 估計前景與背景。
    # 不依賴固定飽和度門檻，避免直接刪除黑、白、灰積木。
    pad = max(1, round(min(h, w) * 0.02))
    labels = np.zeros((h, w), dtype=np.uint8)
    bg = np.zeros((1, 65), dtype=np.float64)
    fg = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), labels,
                (pad, pad, w - 2*pad, h - 2*pad), bg, fg,
                iterations, cv2.GC_INIT_WITH_RECT)
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def filter_pixels(rgb, mask=None, iterations=5):
    """Return foreground, retained-pixel masks, and diagnostic statistics.

    Optional mask: external foreground segmentation (boolean H x W).
    Returns a dict; retained_rgb contains RGB pixels for the next module.
    Raises on empty or suspiciously small/large foreground instead of guessing.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected RGB uint8 image (H, W, 3).')
    if mask is None:
        foreground = foreground_mask(rgb, iterations)
        method = 'GrabCut'
    else:
        foreground = np.asarray(mask, dtype=bool)
        if foreground.shape != rgb.shape[:2]:
            raise ValueError('Mask shape must match image height and width.')
        method = 'external mask'
    n = int(foreground.sum())
    fraction = n / foreground.size
    if n < 20 or fraction < 0.02 or (method == 'GrabCut' and fraction > 0.95):
        raise ValueError(f'Unreliable foreground ({fraction:.1%}); review crop or supply mask.')
    # 輕微內縮，降低積木邊緣混入背景的機會；小物件則保留原遮罩。
    inner = cv2.erode(foreground.astype(np.uint8), np.ones((3, 3), np.uint8),
                      iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    core = inner if inner.sum() >= max(20, 0.70*n) else foreground.copy()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    median_s = float(np.median(s[core]))
    median_v = float(np.median(v[core]))
    p10, p90 = np.percentile(v[core], [10, 90])
    # 相對於積木本身的明度來判斷疑似陰影，而非直接刪除所有暗像素。
    shadow = core & (v < p10) & (v < median_v - 25)
    # 只有彩色物件才以「亮且低於物件典型飽和度」判斷疑似反光。
    # 白、灰、黑不套用此條件，避免錯刪本來就低飽和的像素。
    glare = np.zeros_like(core)
    if median_s >= 45:
        glare = core & (v > p90) & (v > median_v + 15) & (s < median_s - 30)
    retained = core & ~shadow & ~glare
    if retained.sum() < max(20, 0.60*int(core.sum())):
        raise ValueError('Too few retained pixels; inspect filtering settings.')
    stats = {
        'method': method, 'total_pixels': int(foreground.size),
        'foreground_pixels': n, 'foreground_pct': round(100*fraction, 2),
        'edge_removed_pixels': int(n-core.sum()),
        'suspected_shadow_pixels': int(shadow.sum()),
        'suspected_glare_pixels': int(glare.sum()),
        'retained_pixels': int(retained.sum()),
        'retained_pct_of_foreground': round(100*retained.sum()/n, 2),
        'median_s_core': round(median_s, 2), 'median_v_core': round(median_v, 2),
    }
    return {'foreground_mask': foreground, 'retained_mask': retained,
            'retained_rgb': rgb[retained], 'shadow_mask': shadow,
            'glare_mask': glare, 'stats': stats}


def save_results(rgb, result, image_path, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem
    foreground, retained = result['foreground_mask'], result['retained_mask']
    stats = result['stats']
    # 視覺化用灰底；真正的遮罩另存，後續計算只使用 retained_rgb。
    foreground_view = np.full_like(rgb, 235)
    foreground_view[foreground] = rgb[foreground]
    filtered_view = np.full_like(rgb, 235)
    filtered_view[retained] = rgb[retained]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout='constrained')
    for ax, pic, title in zip(axes.flat,
        (rgb, foreground, foreground_view, retained, filtered_view, None),
        ('Original image', 'GrabCut foreground mask', 'Foreground only',
         'Retained pixel mask', 'Filtered image', 'Pixel summary')):
        ax.set_title(title, color='#51392E', fontweight='bold')
        ax.axis('off')
        if pic is not None:
            ax.imshow(pic, **({'cmap':'gray', 'vmin':0, 'vmax':1} if pic.ndim == 2 else {}))
        else:
            ax.text(.02,.95, '\n'.join([
                f"Total: {stats['total_pixels']:,}",
                f"Foreground: {stats['foreground_pixels']:,} ({stats['foreground_pct']:.1f}%)",
                f"Edge removed: {stats['edge_removed_pixels']:,}",
                f"Suspected shadow: {stats['suspected_shadow_pixels']:,}",
                f"Suspected glare: {stats['suspected_glare_pixels']:,}",
                f"Retained: {stats['retained_pixels']:,}",
                f"{stats['retained_pct_of_foreground']:.1f}% of foreground",
                '', 'Heuristic masks; not ground truth.'
            ]), va='top', fontsize=10, color='#51392E', linespacing=1.5, transform=ax.transAxes)
    fig.suptitle(f'Pixel Filtering | {stem}', color='#51392E', fontweight='bold', fontsize=17)
    preview = output_dir / f'{stem}_pixel_filter.png'
    fig.savefig(preview, dpi=180, facecolor='white'); plt.close(fig)
    for name, m in [('foreground_mask', foreground), ('retained_mask', retained)]:
        Image.fromarray(m.astype(np.uint8)*255).save(output_dir / f'{stem}_{name}.png')
    csv_path = output_dir / f'{stem}_pixel_stats.csv'
    row = {'image': Path(image_path).name, **stats}
    with csv_path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(row)); writer.writeheader(); writer.writerow(row)
    for key, val in row.items(): print(f'{key}: {val}')
    print(f'Saved preview: {preview}\nSaved statistics: {csv_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--iterations', type=int, default=5)
    args = parser.parse_args()
    cv2.setRNGSeed(42)
    rgb = read_rgb(args.image)
    try:
        result = filter_pixels(rgb, iterations=args.iterations)
    except (ValueError, cv2.error) as exc:
        parser.exit(1, f'Pixel filtering failed: {exc}\n')
    save_results(rgb, result, args.image, args.output_dir)


if __name__ == '__main__':
    main()
