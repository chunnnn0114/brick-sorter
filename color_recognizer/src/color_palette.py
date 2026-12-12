"""Build the initial Rebrickable color palette for LEGO color recognition."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
COLORS_CSV = PROJECT_ROOT / "references" / "colors.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "hsv"

# 初始候選色：待 EDA 與組員確認後再調整，不是最終支援色清單。
DEFAULT_COLOR_IDS = (
    0, 1, 2, 4, 5, 10, 13, 14, 15, 19,
    25, 27, 70, 71, 72, 85, 272, 288, 320, 322,
)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB values in 0–255 to floating-point CIE Lab (OpenCV)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim < 1 or rgb.shape[-1] != 3:
        raise ValueError("RGB input must have three channels.")
    if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError("RGB values must be finite and between 0 and 255.")
    shape = rgb.shape
    # Float RGB requires [0, 1], returns L* in 0–100 and signed a*, b*.
    return cv2.cvtColor(
        rgb.reshape(-1, 1, 3) / 255.0, cv2.COLOR_RGB2LAB
    ).reshape(shape)


def load_palette(csv_path=COLORS_CSV, color_ids=DEFAULT_COLOR_IDS):
    """Return supported colors, retaining original Rebrickable IDs."""
    data = pd.read_csv(csv_path, dtype={"rgb": str})
    required = {"id", "name", "rgb", "is_trans"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    data["id"] = pd.to_numeric(data["id"], errors="raise").astype(int)
    if data["id"].duplicated().any():
        raise ValueError("Duplicate Rebrickable color IDs in source CSV.")
    # 只使用明確標示為非透明、非特殊代碼的顏色。
    opaque = data["is_trans"].astype(str).str.strip().str.lower().eq("false")
    valid_hex = data["rgb"].str.fullmatch(r"[0-9A-Fa-f]{6}", na=False)
    ids = list(dict.fromkeys(int(i) for i in color_ids))
    palette = data.loc[opaque & valid_hex & ~data["id"].isin([-1, 9999])
                       & data["id"].isin(ids), ["id", "name", "rgb"]].copy()
    missing = set(ids) - set(palette["id"])
    if missing:
        raise ValueError(f"Invalid or unavailable candidate color IDs: {sorted(missing)}")
    if palette.empty:
        raise ValueError("No supported colors selected.")
    palette = palette.set_index("id").loc[ids].reset_index()
    palette = palette.rename(columns={"id": "color_id", "name": "color_name",
                                      "rgb": "hex_rgb"})
    palette["hex_rgb"] = palette["hex_rgb"].str.upper()
    rgb = np.array([[int(h[i:i+2], 16) for i in (0, 2, 4)]
                    for h in palette["hex_rgb"]], dtype=np.uint8)
    palette[["R", "G", "B"]] = rgb
    palette[["L", "a", "b"]] = rgb_to_lab(rgb)
    return palette


def save_preview(palette, path):
    """Save a labeled reference swatch chart (not an evaluation result)."""
    cols = 4
    rows = (len(palette) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, rows * 1.35), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, item in zip(axes.flat, palette.itertuples(index=False)):
        ax.add_patch(Rectangle((0.04, 0.32), 0.92, 0.62,
                               facecolor="#" + item.hex_rgb,
                               edgecolor="#634A3C", linewidth=0.8))
        ax.text(0.5, 0.19, f"{item.color_id} | {item.color_name}",
                ha="center", va="center", fontsize=9, color="#49382E")
        ax.text(0.5, 0.04, "#" + item.hex_rgb, ha="center", va="center",
                fontsize=8, color="#66594F")
        ax.set(xlim=(0, 1), ylim=(0, 1))
    fig.suptitle("Rebrickable Color Palette | Initial Candidates",
                 fontsize=16, fontweight="bold", color="#49382E")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    palette = load_palette()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_out = OUTPUT_DIR / "color_palette.csv"
    png_out = OUTPUT_DIR / "color_palette.png"
    palette.to_csv(csv_out, index=False, float_format="%.4f", encoding="utf-8-sig")
    save_preview(palette, png_out)
    print(f"Source: {COLORS_CSV}")
    print(f"Reference colors in source: {len(pd.read_csv(COLORS_CSV))}")
    print(f"Selected candidate colors: {len(palette)}")
    print(palette[["color_id", "color_name", "hex_rgb"]].to_string(index=False))
    print(f"Saved: {csv_out}\nSaved: {png_out}")


if __name__ == "__main__":
    main()
