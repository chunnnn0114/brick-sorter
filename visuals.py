"""畫面用的圖：把零件型號和顏色畫成立體積木（SVG），還有全站 CSS。不影響辨識邏輯。"""
import base64
import os
import re
from html import escape

from backend import COLORS, PARTS

INK = "#14212B"
BRICK_H, PLATE_H = 1.2, 0.4


# ------------------------------------------------------------ 立體積木

def _mix(color, other, amount):
    a = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * amount):02x}" for x, y in zip(a, b))


def part_shape(part_num):
    """從名稱推出形狀，例如 'Plate 2x4' -> (4, 2, 0.4, 'plate')。換成 24 種零件後也能用。"""
    name = PARTS.get(part_num, "").lower()
    size = re.search(r"(\d+)\s*x\s*(\d+)", name)
    kind = next((k for k in ("plate", "tile", "slope") if k in name), "brick")
    a, b = (int(n) for n in size.groups()) if size else (2, 2)
    if kind == "slope":               # 斜面的名稱是「深 x 寬」
        w, d = b, a
    else:
        w, d = max(a, b), min(a, b)
    return min(w, 8), min(d, 8), PLATE_H if kind in ("plate", "tile") else BRICK_H, kind


def _p(x, y, z):
    return (x - y) * 0.866, (x + y) * 0.5 - z


def _block(part_num, color_id, x, y, z, fall="+y", ghost=False, hex_=None):
    """回傳一塊積木的圖形：('poly', 點, 填色) 或 ('stud', 中心, 上色, 側色)。"""
    w, d, h, kind = part_shape(part_num)
    base = hex_ if hex_ and color_id not in COLORS else COLORS.get(color_id, ("", "#9AA5AD"))[1]
    top, front, side = _mix(base, "#ffffff", .2), base, _mix(base, "#000000", .25)
    X, Y, Z = x + w, y + d, z + h
    lip = z + h * .15
    if kind == "slope" and fall == "+x":
        m = x + 1
        faces = [([(m, y, Z), (X, y, lip), (X, Y, lip), (m, Y, Z)], side),
                 ([(x, y, Z), (m, y, Z), (m, Y, Z), (x, Y, Z)], top),
                 ([(x, Y, z), (X, Y, z), (X, Y, lip), (m, Y, Z), (x, Y, Z)], front),
                 ([(X, y, z), (X, Y, z), (X, Y, lip), (X, y, lip)], side)]
        studs = [(x + .5, y + j + .5) for j in range(d)]
    elif kind == "slope" and fall == "-x":
        m = X - 1
        faces = [([(m, y, Z), (X, y, Z), (X, Y, Z), (m, Y, Z)], top),
                 ([(x, Y, z), (X, Y, z), (X, Y, Z), (m, Y, Z), (x, Y, lip)], front),
                 ([(X, y, z), (X, Y, z), (X, Y, Z), (X, y, Z)], side)]
        studs = [(X - .5, y + j + .5) for j in range(d)]
    elif kind == "slope":
        m = y + 1 if d > 1 else y + .15     # 只有 1 格深的是沒有凸點的小斜面
        faces = [([(x, y, Z), (X, y, Z), (X, m, Z), (x, m, Z)], top),
                 ([(x, m, Z), (X, m, Z), (X, Y, lip), (x, Y, lip)], _mix(base, "#ffffff", .08)),
                 ([(x, Y, z), (X, Y, z), (X, Y, lip), (x, Y, lip)], front),
                 ([(X, y, z), (X, Y, z), (X, Y, lip), (X, m, Z), (X, y, Z)], side)]
        studs = [(x + i + .5, y + .5) for i in range(w)] if d > 1 else []
    else:
        faces = [([(x, y, Z), (X, y, Z), (X, Y, Z), (x, Y, Z)], top),
                 ([(x, Y, z), (X, Y, z), (X, Y, Z), (x, Y, Z)], front),
                 ([(X, y, z), (X, Y, z), (X, Y, Z), (X, y, Z)], side)]
        studs = [] if kind == "tile" else [
            (x + i + .5, y + j + .5) for j in range(d) for i in range(w)]
    line = "#5C6B76" if color_id == 0 else INK
    shapes = [("poly", [_p(*c) for c in pts], fill, line, ghost) for pts, fill in faces]
    if not ghost:
        shapes += [("stud", _p(sx, sy, Z), top, front, line) for sx, sy in studs]
    return shapes


def _svg(shapes, size, label):
    xs, ys = [], []
    for s in shapes:
        pts = s[1] if s[0] == "poly" else [(s[1][0] - .4, s[1][1] - .45), (s[1][0] + .4, s[1][1])]
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    u, pad = 40, 4
    ox, oy = min(xs) * u - pad, min(ys) * u - pad
    vw, vh = max(xs) * u - ox + pad, max(ys) * u - oy + pad
    out = []
    for s in shapes:
        if s[0] == "poly":
            _, pts, fill, line, ghost = s
            points = " ".join(f"{x * u - ox:.1f},{y * u - oy:.1f}" for x, y in pts)
            look = (f'fill="#ffffff" fill-opacity=".55" stroke="#C91A22" stroke-dasharray="7 5"'
                    if ghost else f'fill="{fill}" stroke="{line}"')
            out.append(f'<polygon points="{points}" {look} stroke-width="2.5" stroke-linejoin="round"/>')
        else:
            _, (cx, cy), top, front, line = s
            x, y, rx, ry, h = cx * u - ox, cy * u - oy, .36 * u, .21 * u, .2 * u
            out.append(
                f'<path d="M{x - rx:.1f} {y - h:.1f}V{y:.1f}A{rx:.1f} {ry:.1f} 0 0 0 {x + rx:.1f} {y:.1f}V{y - h:.1f}" '
                f'fill="{front}" stroke="{line}" stroke-width="2"/>'
                f'<ellipse cx="{x:.1f}" cy="{y - h:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
                f'fill="{top}" stroke="{line}" stroke-width="2"/>')
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{vw:.0f}" height="{vh:.0f}" '
           f'viewBox="0 0 {vw:.0f} {vh:.0f}">{"".join(out)}</svg>')
    # st.html 會過濾掉 <svg>，所以包成圖片
    data = base64.b64encode(svg.encode()).decode()
    return (f'<img src="data:image/svg+xml;base64,{data}" alt="{escape(label)}" '
            f'style="width:100%;height:{size}px;object-fit:contain">')


PHOTO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "parts")


# "drawing"：用顏色畫出立體積木；"photo"：用 static/parts/型號.png 的實拍照片
PART_PICTURES = "drawing"


def part_image(part_num, color_id, hex_=None, size=76):
    if PART_PICTURES == "photo" and os.path.exists(os.path.join(PHOTO_DIR, f"{part_num}.png")):
        return (f'<img class="photo" src="app/static/parts/{escape(str(part_num))}.png" '
                f'alt="{escape(PARTS.get(part_num, str(part_num)))}" style="height:{size}px">')
    return _svg(_block(part_num, color_id, 0, 0, 0, hex_=hex_), size, PARTS.get(part_num, str(part_num)))


# 示範模型的組裝圖：(型號, 顏色, x, y, z, 斜面方向)，由下往上、由後往前排
_MODELS = {
    "demo-1": [("3001", 4, 0, 0, 0, ""), ("3003", 14, 0, 0, 1.2, ""), ("3003", 14, 2, 0, 1.2, ""),
               ("3001", 4, 0, 0, 2.4, ""), ("3039", 1, 0, 0, 3.6, "-x"), ("3039", 1, 2, 0, 3.6, "+x")],
    "demo-2": [("3005", 0, 0, 0, 0, ""), ("3005", 0, 0, 1, 0, ""), ("3005", 0, 5, 0, 0, ""),
               ("3005", 0, 5, 1, 0, ""), ("3795", 0, 0, 0, 1.2, ""), ("3001", 4, 1, 0, 1.6, "")],
    "demo-3": [("3005", 70, .5, .5, 0, ""), ("3005", 70, .5, .5, 1.2, ""),
               ("3003", 2, 0, 0, 2.4, ""), ("3003", 2, 0, 0, 3.6, "")],
}


def model_picture(result, size=150):
    """示範模型畫組裝圖，缺的零件用紅色虛線表示；真實套組改用 Amy 給的 img_url。"""
    blocks = _MODELS.get(result["set_num"])
    if blocks:
        lacking = {(m["part_num"], m["color_id"]): m["qty"] for m in result["missing"]}
        ghosts = set()
        for i in reversed(range(len(blocks))):      # 從最後裝上去的開始標成缺少
            key = blocks[i][:2]
            if lacking.get(key, 0) > 0:
                lacking[key] -= 1
                ghosts.add(i)
        shapes = []
        for i, (part, color, x, y, z, fall) in enumerate(blocks):
            shapes += _block(part, color, x, y, z, fall, ghost=i in ghosts)
        return _svg(shapes, size, result["name"])
    url = str(result.get("img_url") or "")
    if url.startswith("https://"):
        return (f'<img src="{escape(url, quote=True)}" alt="{escape(str(result["name"]))}" '
                f'style="width:100%;height:{size}px;object-fit:contain">')
    return _svg(_block("3001", 15, 0, 0, 0), size, str(result["name"]))


# ------------------------------------------------------------ HTML 元件

def hero():
    house = model_picture({"set_num": "demo-1", "name": "Small house made of bricks", "missing": []}, 210)
    return (f'<div class="hero"><div class="plate"><h1>Smart Brick Sorter</h1>'
            f'<p>Upload a photo of loose parts. See what you have and what you can build.</p></div>'
            f'<div class="hero-art">{house}</div></div>')


def step(number, title):
    return f'<div class="step"><span>{number}</span><h2>{escape(title)}</h2></div>'


def stats(found, kinds, review):
    tone = "warn" if review else ""
    return (f'<div class="stats"><div><b>{found}</b>bricks found</div>'
            f'<div><b>{kinds}</b>different parts</div>'
            f'<div class="{tone}"><b>{review}</b>to check</div></div>')


# 色系（Olivia 的 color_group）的代表色，缺件清單是「同色系」時用
FAMILY_HEX = {"black": "#05131D", "white": "#FFFFFF", "gray": "#A0A5A9", "red": "#C91A09",
              "orange": "#FE8A18", "yellow": "#F2CD37", "green": "#237841", "blue": "#0055BF",
              "brown": "#582A12", "tan": "#E4CD9E"}


def _color_info(c):
    """回傳 (名稱, 色碼)。c 可以是色號，或色系名稱（例如 "gray"）。"""
    if isinstance(c, str):
        return f"Any {c}", FAMILY_HEX.get(c, "#9AA5AD")
    if c in COLORS:
        return COLORS[c]
    return f"Color {c}", "#9AA5AD"


def brick_tray(items):
    """items：[(part_num, color_id, qty), ...]"""
    cells = []
    for p, c, q in items:
        name, hex_ = _color_info(c)
        draw_c = c if isinstance(c, int) else None
        cells.append(
            f'<div class="cell">{part_image(p, draw_c, hex_)}<b class="qty">×{q}</b>'
            f'<strong>{escape(PARTS.get(p, str(p)))}</strong>'
            f'<small><i class="dot" style="background:{hex_}"></i>{escape(name)}, no. {escape(str(p))}</small></div>')
    return f'<div class="tray">{"".join(cells)}</div>'


# Amy 的 color_match 欄位 -> 卡片上的標籤
COLOR_MATCH = {"exact": ("Exact colors", "exact"), "same color family": ("Similar colors", "family"),
               "any color": ("Needs recoloring", "recolor")}


def model_card(result):
    n = result["missing_count"]
    badge = '<span class="badge ok">Complete</span>' if n == 0 else f'<span class="badge miss">Missing {n}</span>'
    match = COLOR_MATCH.get(result.get("color_match"))
    if match:
        badge += f' <span class="tag {match[1]}">{match[0]}</span>'
    extra = result.get("unsupported") or 0
    note = f'<small class="note">Also needs {extra} part{"s" if extra > 1 else ""} we can\'t scan</small>' if extra else ""
    total = result.get("total_parts")
    bar = ""
    if total:
        have = max(0, total - n)
        bar = (f'<div class="bar"><i style="width:{have / total:.0%}"></i></div>'
               f'<small>{have} of {total} parts</small>')
    return (f'<div class="model">{model_picture(result)}<h3>{escape(str(result["name"]))}</h3>'
            f'{badge}{bar}{note}</div>')


CSS = """<style>
.stApp {background-color:#EAF6F9; background-image:radial-gradient(circle,#DDF0F5 0 7px,transparent 7.5px); background-size:36px 36px;}
[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1120px; padding-top:4rem; padding-bottom:5rem;}
.hero {position:relative; display:flex; align-items:center; justify-content:space-between; gap:24px;
  padding:26px 44px 22px 34px; border:4px solid #14212B; border-radius:18px; overflow:hidden;
  background:repeating-conic-gradient(from 4deg at 78% 60%,#4FBDD1 0 9deg,#67C9DA 9deg 18deg);}
.plate {background:#FFCF00; border:4px solid #14212B; padding:20px 28px; transform:rotate(-1.5deg); box-shadow:7px 7px 0 #14212B; max-width:600px;}
.plate h1 {font-family:'Titan One',sans-serif; font-weight:400; font-size:clamp(1.8rem,4.4vw,3rem); line-height:1.05; margin:0; padding:0; color:#14212B;}
.plate p {font-size:1.08rem; font-weight:600; margin:10px 0 0; color:#14212B; text-wrap:balance;}
.hero-art {flex:0 0 220px;}
.step {display:flex; align-items:center; gap:12px; margin:26px 0 4px;}
.step span {display:grid; place-items:center; flex:none; width:42px; height:42px; border-radius:50%; background:#FFCF00; border:3px solid #14212B; box-shadow:0 4px 0 #14212B; font:400 1.2rem 'Titan One',sans-serif;}
.step h2 {font-family:'Titan One',sans-serif; font-weight:400; font-size:1.65rem; margin:0; padding:0; color:#14212B;}
[class*="st-key-panel"], [class*="st-key-card"] {background:#fff; border:3px solid #14212B; border-radius:14px; padding:20px;}
[class*="st-key-cardon"] {background:#FFF6CC; box-shadow:6px 6px 0 #14212B;}
[data-testid="stImage"] img {border-radius:8px;}
.stats {display:grid; gap:12px;}
.stats div {border-left:8px solid #4FBDD1; padding:4px 0 4px 14px; font-weight:700;}
.stats b {display:block; font:400 2.5rem/1 'Titan One',sans-serif;}
.stats .warn {border-color:#C91A22;}
.tray {display:grid; grid-template-columns:repeat(auto-fill,minmax(138px,1fr)); gap:18px 10px;}
.cell {position:relative; text-align:center; line-height:1.25;}
.cell strong, .cell small {display:block;}
.dot {display:inline-block; width:.85em; height:.85em; border-radius:50%; border:1.5px solid #14212B; margin-right:5px; vertical-align:-1px;}
.cell .photo {max-width:100%; object-fit:contain; border-radius:8px; border:2px solid #14212B; margin-bottom:6px;}
.cell small, .model small {color:#4A5963; font-size:.84rem;}
.qty {position:absolute; top:-8px; right:4px; background:#14212B; color:#fff; border-radius:99px; padding:3px 10px; font-size:.95rem;}
.model {text-align:center;}
.model h3 {font-family:'Titan One',sans-serif; font-weight:400; font-size:1.3rem; margin:10px 0 8px; padding:0; color:#14212B;}
.badge {display:inline-block; padding:3px 14px; border-radius:99px; font-weight:800; color:#fff;}
.ok {background:#12803A;} .miss {background:#C91A22;}
.tag {display:inline-block; padding:2px 10px; border-radius:99px; font-weight:700; font-size:.85rem; border:2px solid #14212B; color:#14212B;}
.tag.exact {background:#D7F0DD;} .tag.family {background:#FFF1B8;} .tag.recolor {background:#FFFFFF; border-style:dashed;}
.model small.note {display:block; margin-top:4px;}
.bar {height:12px; border:2px solid #14212B; border-radius:99px; background:#fff; overflow:hidden; margin:14px 0 4px;}
.bar i {display:block; height:100%; background:#FFCF00;}
.stButton button {border:3px solid #14212B; border-radius:10px; background:#FFCF00; color:#14212B; font-weight:800; box-shadow:0 4px 0 #14212B;}
.stButton button:hover {background:#FFDC40; color:#14212B; border-color:#14212B;}
.stButton button:active {transform:translateY(4px); box-shadow:none; background:#FFCF00; color:#14212B;}
.stButton button:focus-visible {outline:3px solid #0055BF; outline-offset:3px;}
@media (max-width:700px) {.hero {padding:22px 18px;} .hero-art {display:none;} .plate {padding:16px 18px;}}
</style>"""
