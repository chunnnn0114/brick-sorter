"""Analyze HSV features of one cropped LEGO image (exploration only)."""
from pathlib import Path
import argparse
import csv

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'hsv'


def read_rgb(path):
    """Read an image as RGB, supporting Windows paths and EXIF orientation."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def extract_hsv(rgb):
    """OpenCV uint8 HSV: H=0..179, S and V=0..255."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected an RGB uint8 image with three channels.')
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def analyze_image(image_path, output_dir=OUTPUT_DIR, min_s=35, min_v=25):
    """Save visualizations and pixel statistics; not a foreground detector."""
    image_path, output_dir = Path(image_path), Path(output_dir)
    if not (0 <= min_s <= 255 and 0 <= min_v <= 255):
        raise ValueError('Thresholds must be within 0..255.')
    output_dir.mkdir(parents=True, exist_ok=True)
    rgb = read_rgb(image_path)
    hsv = extract_hsv(rgb)
    h, s, v = cv2.split(hsv)
    # 色相在低飽和度或非常暗的像素中不可靠，只篩選 H 統計所用像素。
    # 這不是積木的前景遮罩：白、灰、黑仍然保留在 S/V 分析中。
    valid_hue = (s >= min_s) & (v >= min_v) & (s > 0) & (v > 0)
    hue_deg = h[valid_hue].astype(np.float32) * 2
    h_counts, edges = np.histogram(hue_deg, bins=np.arange(0, 361, 10))
    peak_bin = int(np.argmax(h_counts)) if hue_deg.size else None
    peak_range = f'{int(edges[peak_bin])}-{int(edges[peak_bin+1])}' if peak_bin is not None else ''
    summary = {
        'image': image_path.name, 'width': rgb.shape[1], 'height': rgb.shape[0],
        'total_pixels': int(h.size), 'hue_valid_pixels': int(valid_hue.sum()),
        'hue_valid_pct': round(100 * float(valid_hue.mean()), 2),
        'hue_peak_bin_degrees': peak_range,
        'mean_s_0_255': round(float(s.mean()), 2),
        'mean_v_0_255': round(float(v.mean()), 2),
        'median_s_0_255': round(float(np.median(s)), 2),
        'median_v_0_255': round(float(np.median(v)), 2),
        'min_s_for_hue': min_s, 'min_v_for_hue': min_v,
    }
    # Hue map: use full S/V to display hue; unreliable pixels appear gray.
    hue_display = cv2.cvtColor(np.dstack((h, np.full_like(h, 255),
                                          np.full_like(h, 255))), cv2.COLOR_HSV2RGB)
    hue_display[~valid_hue] = (200, 200, 200)
    brown, mint = '#51392E', '#65AD96'
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout='constrained')
    for ax, pic, title, kwargs in zip(axes[0], (rgb, hue_display, s, v),
            ('Original image', 'Hue (gray = excluded)', 'Saturation (S)', 'Value (V)'),
            ({}, {}, {'cmap':'gray','vmin':0,'vmax':255}, {'cmap':'gray','vmin':0,'vmax':255})):
        ax.imshow(pic, **kwargs)
        ax.set_title(title, color=brown, fontweight='bold')
        ax.axis('off')
    ax = axes[1, 0]
    ax.imshow(valid_hue, cmap='gray', vmin=0, vmax=1)
    ax.set_title('Hue-valid pixels', color=brown, fontweight='bold')
    ax.set_xlabel(f'{summary["hue_valid_pct"]:.1f}% of image\nNot a foreground mask', color=brown)
    ax.set_xticks([]); ax.set_yticks([])
    ax = axes[1, 1]
    colors = plt.cm.hsv((edges[:-1]+5)/360)
    ax.bar(edges[:-1], h_counts, width=10, align='edge', color=colors)
    ax.set(xlim=(0,360), xticks=[0,90,180,270,360], xlabel='Hue (degrees)', ylabel='Pixels')
    ax.set_title('Hue histogram', color=brown, fontweight='bold')
    if not hue_deg.size:
        ax.text(.5,.5,'No valid hue pixels',transform=ax.transAxes,ha='center')
    for ax, channel, title, color in ((axes[1,2],s,'Saturation histogram',mint),
                                       (axes[1,3],v,'Value histogram','#BBA38B')):
        ax.hist(channel.ravel(), bins=np.linspace(0,256,33), color=color)
        ax.set(xlim=(0,255), xlabel='Intensity (0–255)', ylabel='Pixels')
        ax.set_title(title, color=brown, fontweight='bold')
    fig.suptitle(f'HSV Feature Analysis | {image_path.stem}', fontsize=17,
                 fontweight='bold', color=brown)
    for ax in axes[1,1:]:
        ax.spines[['top','right']].set_visible(False)
    prefix = image_path.stem
    png_path = output_dir / f'{prefix}_hsv.png'
    csv_path = output_dir / f'{prefix}_hsv_stats.csv'
    fig.savefig(png_path, dpi=160, facecolor='white')
    plt.close(fig)
    with csv_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader(); writer.writerow(summary)
    for k, val in summary.items():
        print(f'{k}: {val}')
    print(f'Saved: {png_path}\nSaved: {csv_path}')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='Path to one cropped LEGO image')
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--min-s', type=int, default=35)
    parser.add_argument('--min-v', type=int, default=25)
    args = parser.parse_args()
    analyze_image(args.image, args.output_dir, args.min_s, args.min_v)


if __name__ == '__main__':
    main()
