"""
把 Rebrickable 的大 CSV 縮小，放上 GitHub 和網站才不會太大、太吃記憶體。

用法：
  1. 從 rebrickable.com/downloads 下載 inventories.csv、inventory_parts.csv、sets.csv
     （下載的是 .csv.gz 也可以直接用）放進 rebrickable_full 資料夾
  2. python prepare_data.py
  3. 會產生 data 資料夾，網頁就會自動改用 Amy 的推薦

只留下有機會被推薦的套組：
  - 24 種零件以外最多只有 3 片（原本的比對方式），或
  - 至少 80% 的零件是 24 種之一（Amy 的 supported_parts / min_coverage=0.8）
其他套組不管拍到什麼都不可能被推薦，所以拿掉不影響結果。
backend.py 的 PARTS 換成 24 種零件後，要重跑一次。
"""
import os
import sys

import pandas as pd

import recommender
from backend import PARTS

SRC = sys.argv[1] if len(sys.argv) > 1 else "rebrickable_full"
OUT = "data"
MAX_MISSING = 3
MIN_COVERAGE = 0.8


def read(*names, **kw):
    for name in names:
        for ext in (".csv", ".csv.gz"):
            path = os.path.join(SRC, name + ext)
            if os.path.exists(path):
                return pd.read_csv(path, **kw)
    sys.exit(f"Can't find {names[0]}.csv in {SRC}")


inv = read("inventories", "inventory")      # 網站上有時叫 inventory.csv
parts = read("inventory_parts", dtype={"part_num": str})
sets = read("sets")

# 先存成未篩的暫存資料夾，用 Amy 的 load_bom 算，結果才會和她一致
tmp = OUT + "_tmp"
os.makedirs(tmp, exist_ok=True)
inv.to_csv(f"{tmp}/inventories.csv", index=False)
parts.to_csv(f"{tmp}/inventory_parts.csv", index=False)
sets.to_csv(f"{tmp}/sets.csv", index=False)
bom, _ = recommender.load_bom(tmp)

is_ours = bom["part_num"].astype(str).isin(PARTS)
total = bom.groupby("set_num")["need"].sum()
unknown = bom[~is_ours].groupby("set_num")["need"].sum().reindex(total.index, fill_value=0)
coverage = 1 - unknown / total
keep = set(total.index[(unknown <= MAX_MISSING) | (coverage >= MIN_COVERAGE)])
keep &= set(sets["set_num"])                 # 人偶（fig-）也有零件表，但不是套組

latest = inv.sort_values("version").groupby("set_num", as_index=False).tail(1)
latest = latest[latest["set_num"].isin(keep)]
os.makedirs(OUT, exist_ok=True)
latest.to_csv(f"{OUT}/inventories.csv", index=False)
parts[parts["inventory_id"].isin(latest["id"])].to_csv(f"{OUT}/inventory_parts.csv", index=False)
sets[sets["set_num"].isin(keep)].to_csv(f"{OUT}/sets.csv", index=False)
for f in os.listdir(tmp):
    os.remove(os.path.join(tmp, f))
os.rmdir(tmp)

size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) / 1e6
print(f"Kept {len(keep)} of {sets['set_num'].nunique()} sets, {size:.1f} MB in {OUT}/")
