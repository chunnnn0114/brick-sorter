"""執行：python -m streamlit run app.py"""
import base64
import hashlib
import io
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

import backend
import visuals
from backend import COLORS, CONFIDENCE_THRESHOLD, PARTS

UNKNOWN = "unknown"

st.set_page_config(page_title="Smart Brick Sorter", page_icon="🧱", layout="wide")
st.html(visuals.CSS)
st.html(visuals.hero())


def part_label(part_num):
    return f"{PARTS[part_num]} ({part_num})" if part_num in PARTS else str(part_num)


def color_label(color_id):
    return COLORS[color_id][0] if color_id in COLORS else f"Color {color_id}"


def draw_boxes(image, detections):
    out = image.copy()
    draw = ImageDraw.Draw(out)
    scale = max(image.width, image.height) / 1000
    font = ImageFont.load_default(size=max(12, int(20 * scale)))
    for i, d in enumerate(detections, start=1):
        sure = d["confidence"] >= CONFIDENCE_THRESHOLD
        line = "#14212B" if sure else "#C91A22"
        x1, y1, x2, y2 = d["box"]
        draw.rectangle([x1, y1, x2, y2], outline=line, width=max(3, int(5 * scale)))
        text = f"{i}  {d['part_num']}" if sure else f"{i}  {UNKNOWN}"
        tx, ty = x1 + 7 * scale, max(5 * scale, y1 - 24 * scale)
        l, t, r, b = draw.textbbox((tx, ty), text, font=font)
        m = 7 * scale
        draw.rectangle([l - m, t - m, r + m, b + m], fill="#FFCF00" if sure else line, outline=line,
                       width=max(2, int(3 * scale)))
        draw.text((tx, ty), text, fill="#14212B" if sure else "white", font=font)
    return out


def crop_uri(image, box):
    """把框裡的積木裁成小圖，放進表格方便對照。"""
    crop = image.crop(box)
    crop.thumbnail((96, 96))
    buf = io.BytesIO()
    crop.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ 1. Upload
st.html(visuals.step(1, "Upload your bricks"))
with st.container(key="panel_upload"):
    upload = st.file_uploader("Spread the bricks out on a plain table and take the photo from above.",
                              type=["jpg", "jpeg", "png"])
    names = backend.samples()
    # 按鈕依序叫 Photo 1、2、3…；原本編號 07 以後的是比較難的照片
    sample = st.pills("Or try one of our test photos", names, key="sample",
                      format_func=lambda n: f"Photo {names.index(n) + 1}" + (" (tricky)" if int(n[7:9]) >= 7 else ""))

sample_name = None
if upload is not None:
    raw = upload.getvalue()
    try:
        # exif_transpose：手機直拍的照片才不會躺著
        src = Image.open(io.BytesIO(raw))
        if backend.ENGINE == "onnx" and max(src.size) / 2 >= 3000:
            # 網站版：超大照片（例如 8000px）直接用一半的尺寸讀進來，省記憶體
            src.draft("RGB", (src.width // 2, src.height // 2))
        image = ImageOps.exif_transpose(src).convert("RGB")
    except Exception:
        st.error("This file can't be opened as an image. Please try another photo.")
        st.stop()
    image_id = hashlib.md5(raw).hexdigest()
elif sample:
    sample_name = sample
    raw = open(f"{backend.SAMPLE_DIR}/{sample}", "rb").read()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    image_id = sample
else:
    st.stop()

if backend.ENGINE == "onnx" and sample_name is None and max(image.size) > backend.MAX_WEB_SIDE:
    image.thumbnail((backend.MAX_WEB_SIDE, backend.MAX_WEB_SIDE))

if sample_name is None and (not backend.MODEL_READY or (backend.ENGINE == "onnx" and not backend.ALLOW_ONLINE_UPLOADS)):
    st.info("This online version can't recognize new photos. Pick a test photo above to see the results.")
    st.stop()

# 同一張圖只辨識一次；Streamlit 每次點擊都會重跑整支程式
if st.session_state.get("image_id") != image_id:
    for key in ("detections", "crops", "boxed"):     # 先丟掉上一張的資料，省記憶體
        st.session_state.pop(key, None)
    with st.spinner("Finding bricks..."):
        found = backend.detect(image, raw, sample_name) or []
        st.session_state.detections = found
        st.session_state.crops = [crop_uri(image, d["box"]) for d in found]
        boxed = draw_boxes(image, found)
        boxed.thumbnail((1800, 1800))     # 原圖最大 8000px，縮小再顯示比較快
        st.session_state.boxed = boxed
    st.session_state.image_id = image_id
    st.session_state.selected = None
detections = st.session_state.detections

# --------------------------------------------------------------- 2. Detection
st.html(visuals.step(2, "Bricks in your photo"))
if not detections:
    st.info("No bricks found. Try a brighter photo with the bricks spread apart.")
    st.stop()

sure = [d for d in detections if d["confidence"] >= CONFIDENCE_THRESHOLD]
with st.container(key="panel_detect"):
    left, right = st.columns([3, 1], gap="large", vertical_alignment="center")
    left.image(st.session_state.boxed, width="stretch")
    right.html(visuals.stats(len(detections), len({(d["part_num"], d["color_id"]) for d in sure}),
                             len(detections) - len(sure)))

# -------------------------------------------------------------- 3. Parts list
st.html(visuals.step(3, "Your parts list"))

# 模型可能回傳不在 PARTS / COLORS 裡的值，也要放進選項
part_options = [UNKNOWN] + sorted((set(PARTS) | {d["part_num"] for d in detections}) - {UNKNOWN})
color_options = sorted((set(COLORS) | {d["color_id"] for d in detections}) - {backend.ANY_COLOR})

table = pd.DataFrame([{
    "#": i,
    "Photo": st.session_state.crops[i - 1],
    "Part": d["part_num"] if d["confidence"] >= CONFIDENCE_THRESHOLD else UNKNOWN,
    "Color": d["color_id"],
    "Confidence": d["confidence"],
} for i, d in enumerate(detections, start=1)])

with st.container(key="panel_parts"):
    tray_col, edit_col = st.columns([4, 5], gap="medium")
    with edit_col:
        st.markdown("**Something wrong?** Double-click a part or color to change it.")
        edited = st.data_editor(
            table, key=f"editor_{image_id}", hide_index=True, width="stretch", row_height=46, height=420,
            disabled=["#", "Photo", "Confidence"],
            column_config={
                "#": st.column_config.NumberColumn(width=40),
                "Photo": st.column_config.ImageColumn(width=60),
                "Part": st.column_config.SelectboxColumn(
                    width=140,
                    options=part_options, format_func=part_label, required=True),
                "Color": st.column_config.SelectboxColumn(
                    width=115,
                    options=color_options, format_func=color_label, required=True),
                "Confidence": st.column_config.NumberColumn("Sure", format="percent", width=60),
            })
    no_part = edited["Part"] == UNKNOWN
    no_color = edited["Color"].astype(int) == backend.UNKNOWN_COLOR
    # 顏色 unknown 的積木也算進去：Amy 的推薦比顏色時不算它，any color 時才算
    counted = edited[~no_part]
    inventory = Counter((row["Part"], int(row["Color"])) for _, row in counted.iterrows())
    with tray_col:
        notes = []
        if no_part.any():
            n = int(no_part.sum())
            notes.append(f"- **{n} unknown part{'s' if n > 1 else ''}**: not counted until you pick the part.")
        if no_color.any():
            n = int(no_color.sum())
            notes.append(f"- **{n} unknown color{'s' if n > 1 else ''}**: pick the color for better color matches.")
        if notes:
            st.warning("Please check the table on the right.\n" + "\n".join(notes))
        st.html(visuals.brick_tray([(p, c, q) for (p, c), q in sorted(inventory.items())]))

# --------------------------------------------------------- 4. Recommendations
st.html(visuals.step(4, "What you can build"))
if not inventory:
    st.info("Pick the parts in the table to see what you can build.")
    st.stop()
results = [r for r in backend.recommend(dict(inventory)) if r["missing_count"] <= 3]
if not results:
    # Amy 的 closest_sets()：都推不出來時，改列最接近的套組
    results = backend.closest(dict(inventory))
    if not results:
        st.info("No model matches these parts yet. Add more bricks and try again.")
        st.stop()
    st.info("No model is within 3 missing parts yet. These are the closest ones.")


def choose(result):
    st.session_state.selected = result["set_num"]
    st.session_state.celebrate = result["missing_count"] == 0


results = results[:12]
for start in range(0, len(results), 3):
    for i, (col, r) in enumerate(zip(st.columns(3), results[start:start + 3]), start=start):
        state = "cardon" if r["set_num"] == st.session_state.get("selected") else "card"
        with col.container(key=f"{state}_{i}"):
            st.html(visuals.model_card(r))
            st.button("See parts", key=f"set_{r['set_num']}", width="stretch", on_click=choose, args=(r,))

# ----------------------------------------------------------- 5. Missing parts
chosen = next((r for r in results if r["set_num"] == st.session_state.get("selected")), None)
if chosen:
    n = chosen["missing_count"]
    st.html(visuals.step(5, f"{chosen['name']}: ready to build" if n == 0
                         else f"{chosen['name']}: {n} more to find"))
    with st.container(key="panel_missing"):
        pic, info = st.columns([1, 2], gap="large", vertical_alignment="center")
        pic.html(visuals.model_picture(chosen, 230))
        if n == 0:
            info.success("You have every part. Start building!")
            if st.session_state.pop("celebrate", False):
                st.balloons()
        else:
            info.markdown("**You still need these parts.**")
            info.html(visuals.brick_tray(
                [(m["part_num"], m["color_id"], m["qty"]) for m in chosen["missing"]]))
