# LEGO Color Module v0.2 — 12/12 組員整合更新

## 快速開始
整包解壓縮；保留 src/、references/ 相對位置。不需大型資料集或 YOLO 權重。
原環境執行 `python test_color_module.py`，缺套件再依 requirements.txt 安裝。
若以新資料夾取代舊版，修改 sys.path 指向新 src；若保留舊路徑，可備份舊資料夾後整包替換。Streamlit / Python 需重新啟動，避免舊模組與色票快取。

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path('LEGO_Color_Module_v0.2/src').resolve()))
from color_module import detect_color
result = detect_color(crop)  # PIL 或 uint8 RGB NumPy；單顆積木
# OpenCV BGR: result = detect_color(crop_bgr, input_order='BGR')
```
原有函式名稱、輸入格式及 color/conf/color_id/color_name 欄位不變。

## A / C / D：重要輸出規則
| status | color | color_id | 推薦端處理 |
|---|---|---|---|
| matched | 十色系之一 | int | 可做精確及同色系比對（仍是模型預測） |
| group_only | 十色系之一 | None | **只做同色系比對**，不可當成精確色號 |
| group_unknown | unknown | int | C 確認的無色系顏色，只做精確比對 |
| unknown | unknown | None | 不計入顏色比對；形狀仍可用於換色模式 |

`group_only` 為新增狀態，請 C/D 接住；同色系模式應優先讀取 `color` 而非只依賴 color_id。None 寫到 JSON 為 null、寫到 CSV 留空；不可改成 0，0 是 Black。`exact_status` 區分精確色號是否有輸出。`conf` 是廣義色系啟發式分數，非正確機率；無廣義色系時為 0，不代表精確 ID 一定無效。勿用 conf=0 一律刪除 group_unknown。`group_status` 沿用 A_spec / proposed_extension / out_of_scope_pending_C 名稱以兼容既有程式；後者已經 C 確認維持 unknown。

色票：43 個資料集顏色保留原對照、White Glow 不參與不透明色票；新增 Brown(6)、Light Gray(7)、Dark Gray(8)，用既有 brown/gray 色系。新增三列的 dataset_color 留空，因不是 480 張渲染圖的原始標籤。實際候選色 45 個。proposed_extension 經 C 同意，只在同色系模式允許色系替代，不可把不同精確 ID 視為同一色。

## 演算法變更
保留 GrabCut + HSV 像素過濾；預設主色由 K-means 改 Mean（可指定 method='Median' 或 'K-means'）。對估計 RGB 乘 1.3 並限制 255，做暫定亮度補償；Lab 加權距離 sqrt((0.5*dL)^2+da^2+db^2)。weighted_distance 為決策距離，delta_e 是補償後與候選色的標準 CIE76；estimated_hex 為原始估計，corrected_hex 為補償後估計。色系 margin 與最接近的其他已知色系比較（預設 1），精確色號 margin 仍為 3。距離上限 35。未知色系候選不移除：只有其精確匹配不明確且已知色系距離差 <=3 時，允許色系備援，不輸出猜測的精確 ID。所有參數是開發用，未校準。可透過 brightness_gain=1.0 停用亮度補償。

## 480 張渲染圖開發比較（不是獨立測試）
A 提供的 v0.1 CSV：357 張十色系中正確 133、unknown 118、錯誤 106；123 張無色系中 85 張輸出 unknown。v0.2 重跑：357 張中正確 232、unknown 34、錯誤 91；123 張無色系中 80 張輸出 unknown。全部 480 張精確 ID 正確 83 -> 135（含拒絕為不正確），有 ID 的 340 -> 255；兩者判斷規則不同。這批資料參與開發與參數探索，不能宣稱最終泛化準確率；不同機器、並行執行的耗時不可直接比較。真實照片未具顏色標籤、未完成端到端驗證。亮度補償可能使真實照片過亮，需另行驗證。legacy 色號 6/7/8 不在本批 ground truth，新增可能與現代相近色互相混淆。

逐筆結果見 evaluation/color_eval_v0.2.csv。A 的原評估方式可直接跑 `python eval_color_render.py LEGO_Color_Module_v0.2 handoff_B/crops_render color_eval_v0.2.csv`（eval_color_render.py 為附上的 A 原版腳本；在父層執行時需指向該腳本實際路徑）。

零件分類 Part ID 與數量由 A / 整合端提供；本模組不生成完整 BOM。色系相同不代表精確色號相同。支援 24 種形狀的推薦範圍、缺料門檻及替代顏色規則由 C 決定，網站更新由 D 處理。
