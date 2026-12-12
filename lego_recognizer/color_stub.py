"""顏色模組的佔位版本：組員 B 的 color_module.py 還沒交之前先用這個，讓整個流程和網頁可以先接起來。

介面跟 handoff_B/B_HANDOFF.md 約定的一樣：
  detect_color(crop) -> {"color": "red", "conf": 0.82}
  crop：一顆積木的裁切圖（PIL.Image 或 numpy RGB 陣列）
B 的 color_module.py 放進這個資料夾後，recognize.py 會自動改用它，不用改其他程式。
"""


def detect_color(crop):
    return {'color': 'unknown', 'conf': 0.0}
