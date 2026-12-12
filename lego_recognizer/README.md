1. 安裝（Python 3.10–3.12，建議先建 venv）：`pip install -r requirements.txt`
2. 試跑：`python recognize.py ../demo_raw/01_1_jhnC_original_1608585984103.jpg`；程式中用 `from recognize import recognize` → `recognize("照片.jpg", device="cpu")`
3. 組員 B 的 `color_module.py` 放進這個資料夾，`recognize()` 就會自動改用它（不用改程式）；沒有就用 `color_stub.py`，顏色一律 `"unknown"`。
