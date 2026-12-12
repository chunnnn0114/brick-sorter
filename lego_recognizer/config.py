"""精簡版設定（從 ~/lego_project/src/config.py 複製需要的部分）：路徑都相對於這個資料夾。"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = {"detector": HERE / "weights" / "detector.pt", "classifier": HERE / "weights" / "classifier.pt"}

DET_IMGSZ = 640      # 偵測器輸入大小（和訓練時相同）
CLS_IMGSZ = 224      # 分類器輸入大小（和訓練時相同）
UNKNOWN_CONF = 0.5   # 分類信心度低於此值標成 "unknown"（0.5 或 0.7 待組員 A 決定）
