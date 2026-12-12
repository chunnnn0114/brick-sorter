# LEGO Color Module v0.1 — 組員整合初版

## 快速開始
保留本資料夾內 src/ 與 references/ 的相對位置；不需要完整資料集、YOLO 權重或 GPU。
使用原本的 Python 環境，缺套件再依 requirements.txt 安裝；避免覆蓋其他組員既有套件。
在本資料夾執行 `python test_color_module.py`。預期三種輸入均得到 red / 4，最後印出 PASS。

## A / D：程式整合
若把整個資料夾放在主專案底下，將下列路徑指向本資料夾的 src（或在 IDE 加入模組搜尋路徑）：
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path('LEGO_Color_Module_v0.1/src').resolve()))
from color_module import detect_color

# crop 是 YOLO 框裁切後的單顆積木 PIL Image
result = detect_color(crop)
# 若是 cv2.imread 或 OpenCV BGR 裁切：
# result = detect_color(crop_bgr, input_order='BGR')
```
NumPy 預設 uint8 RGB H×W×3；PIL 會轉成 RGB。每次傳一顆積木。不要傳整張多物件圖。
亦可將 src/*.py 及 references/*.csv 合併至主專案同名資料夾（保留既有檔案，避免名稱衝突）。

## C：欄位約定（待全組確認）
- color：A 的 10 個廣義名稱或 unknown；color_id：Rebrickable 精確色號（整數或 None）；color_name：標準名稱。
- conf：0–1 未校準啟發式分數，非正確率或機率；delta_e、margin 是色差及前兩名的距離差。
- status=matched 表示通過暫定拒絕門檻，不保證正確；status=unknown 時 color_id=None，不應計入已知庫存。
- status=group_unknown 時可能有精確色號，但廣義色未定義；先人工複核或依 C 確認規則處理，不要自動視為已確認。
- Part ID 由 A 提供，數量由整合程式依 (part_num, color_id) 計數。不得用 shape class index 當 Part ID，亦不得用廣義 color 當精確色號。
- 色號與廣義分類對照在 references/color_mapping.csv；其中 proposed / unknown 類別仍須與 C 確認，不可假設不同深淺的顏色能互換。

## 方法與限制
GrabCut 前景分割 → HSV 陰影/反光像素過濾 → K-means 最大色群 → CIE Lab / ΔE76 最近標準色。42 種候選色；Mean / Median 也可透過 method 參數使用。暫定拒絕門檻 ΔE>35 或 margin<3。大圖最長邊縮至 512px。前景分割依賴裁切內有少量背景。
此版本已跑通單張紅色積木及介面 smoke test；未完成批次準確率、真實多物件端到端驗證及門檻校準。僅供先行整合，不是最終驗證版本。
 samples/sample_3001_module_prediction.json 是使用者本機已執行的單顆顏色結果，不是 YOLO 零件分類或完整庫存預測。
