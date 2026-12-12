"""
BOM Matching & Set Recommendation Engine

Input : detected parts (part_num, color_id, quantity) from the detection module
Output: sets that can be built right now ("Directly Build"),
        sets that are only a few pieces short ("Almost There"),
        and the list of missing parts for a chosen set.
"""
import pandas as pd

DATA_DIR = "data"


# Step 1: Load and prepare the Rebrickable data
def load_bom(data_dir=DATA_DIR, ignore_stickers=True):
    """Return (bom, sets).Each row of bom = one part + color that a set needs, with its quantity."""
    inv = pd.read_csv(f"{data_dir}/inventories.csv")            # id, version, set_num
    inv = inv.sort_values("version").groupby("set_num", as_index=False).tail(1)  # keep only the latest version of each set

    parts = pd.read_csv(
        f"{data_dir}/inventory_parts.csv",
        usecols=["inventory_id", "part_num", "color_id", "quantity", "is_spare"],
    )
    parts = parts[~parts["is_spare"].astype(str).str.lower().isin(["true", "t", "1"])]  # exclude spare parts

    bom = parts.merge(inv[["id", "set_num"]], left_on="inventory_id", right_on="id")
    if ignore_stickers:                                          # stickers cannot be recognized
        bom = bom[~bom["part_num"].astype(str).str.startswith("sticker")]
    bom = (
        bom.groupby(["set_num", "part_num", "color_id"], as_index=False)["quantity"]
        .sum()
        .rename(columns={"quantity": "need"})
    )
    sets = pd.read_csv(f"{data_dir}/sets.csv")                   # set_num, name, year, num_parts, img_url
    return bom, sets


# Step 2: Read the detection results from the detection module 
def load_detections(path):
    """CSV format: one row per detected brick, with columns part_num,color_id.
    If a quantity column is present, it is summed instead."""
    df = pd.read_csv(path, dtype={"part_num": str})
    if "quantity" not in df.columns:
        df["quantity"] = 1
    return df.groupby(["part_num", "color_id"], as_index=False)["quantity"].sum().rename(columns={"quantity": "have"})


def detections_from_list(items):
    """items: a list such as [("3001", 4, 2), ...] = (part_num, color_id, quantity)."""
    return pd.DataFrame(items, columns=["part_num", "color_id", "have"]).astype({"part_num": str})


# Step 3: Core matching
def _compare(bom, owned, use_color=True):
    keys = ["part_num", "color_id"] if use_color else ["part_num"]
    b = bom.copy()
    b["part_num"] = b["part_num"].astype(str)
    if not use_color:
        b = b.groupby(["set_num", "part_num"], as_index=False)["need"].sum()
        owned = owned.groupby("part_num", as_index=False)["have"].sum()
    
    # Match each set's required parts with the parts we detected
    m = b.merge(owned[keys + ["have"]], on=keys, how="left")
    # Parts we don't have are NaN -> treat as 0
    m["have"] = m["have"].fillna(0)
    # Missing = required - owned (never negative)
    m["missing"] = (m["need"] - m["have"]).clip(lower=0)
    m["matched"] = m["need"] - m["missing"]
    return m


def recommend(bom, sets, owned, max_missing=3, min_parts=5, use_color=True):
    """Return two DataFrames: (direct_build, almost_there)."""
    m = _compare(bom, owned, use_color)
    s = m.groupby("set_num").agg(
        total_need=("need", "sum"),
        total_missing=("missing", "sum"),
        matched=("matched", "sum"),
    ).reset_index()
    s["match_rate"] = (s["matched"] / s["total_need"]).round(3)
    s = s.merge(sets[["set_num", "name", "year", "img_url"]], on="set_num", how="left")
    s = s[(s["total_need"] >= min_parts) & (s["matched"] > 0)]   # drop tiny sets 

    direct = s[s["total_missing"] == 0].sort_values("total_need", ascending=False)
    almost = s[(s["total_missing"] > 0) & (s["total_missing"] <= max_missing)] \
        .sort_values(["total_missing", "total_need"], ascending=[True, False])
    return direct.reset_index(drop=True), almost.reset_index(drop=True)


def missing_parts(bom, owned, set_num, use_color=True):
    """Parts that a given set is missing (the shopping list)."""
    m = _compare(bom[bom["set_num"] == set_num], owned, use_color)
    return m[m["missing"] > 0][["part_num"] + (["color_id"] if use_color else []) + ["need", "have", "missing"]] \
        .reset_index(drop=True)


# Test 
def print_table(df, cols, n=10):
    """Print a left-aligned table with a header row."""
    t = df[cols].head(n).copy()
    for c in cols:
        if pd.api.types.is_numeric_dtype(t[c]):
            t[c] = t[c].astype(int)
    t = t.astype(str)
    w = {c: max(len(c), t[c].str.len().max()) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for _, r in t.iterrows():
        print("  ".join(r[c].ljust(w[c]) for c in cols))


if __name__ == "__main__":
    import sys
    det_path = sys.argv[1] if len(sys.argv) > 1 else "sample/detections.csv"
    bom, sets = load_bom()
    owned = load_detections(det_path)
    direct, almost = recommend(bom, sets, owned)

    print(f"\n[Directly Build] {len(direct)} set(s)")
    if direct.empty:
        print("(none)")
    else:
        print_table(direct, ["set_num", "name", "total_need"])

    print(f"\n[Almost There - missing 3 or fewer] {len(almost)} set(s)")
    if almost.empty:
        print("(none)")
    else:
        print_table(almost, ["set_num", "name", "total_need", "total_missing"])

        sn = almost.loc[0, "set_num"]
        print(f"\n[Missing parts for {sn}]")
        print_table(missing_parts(bom, owned, sn), ["part_num", "color_id", "need", "have", "missing"])