"""
Module C: BOM Matching & Set Recommendation Engine

Input : detected parts (part_num, color_id, quantity) from the detection module
Output: sets that can be built right now ("Directly Build"),
        sets that are only a few pieces short ("Almost There"),
        and the list of missing parts for a chosen set.
"""
import pandas as pd

DATA_DIR = "data"

# The 24 part classes that the detection module (A) can recognize.
# These are A's folder names; Rebrickable sometimes uses another suffix (see RB_ALIASES / resolve_part_map).
A_CLASSES = [
    "3001", "3010", "3003", "3622", "3005", "2357",                 # Brick
    "3021", "3666", "3795", "6141",                                 # Plate
    "3068", "3069b", "2431", "87079",                               # Tile
    "3039", "3040b", "3037", "54200", "85984", "3660", "3665",      # Slope
    "15068", "11477", "93273",                                      # Curved
]
# Alternative Rebrickable part numbers for A's class names (verify with: python recommender.py --check-parts).
RB_ALIASES = {"3068": ("3068b",)}
SUPPORTED_PARTS = A_CLASSES + [a for alts in RB_ALIASES.values() for a in alts]


# Step 1: Load and prepare the Rebrickable data
def load_bom(data_dir=DATA_DIR, ignore_stickers=True, ignore_minifigs=True):
    """Return (bom, sets).
    Each row of bom = one part + color that a set needs, with its quantity."""
    inv = pd.read_csv(f"{data_dir}/inventories.csv")            # id, version, set_num
    inv = inv.sort_values("version").groupby("set_num", as_index=False).tail(1)  # keep only the latest version of each set

    parts = pd.read_csv(
        f"{data_dir}/inventory_parts.csv",
        usecols=["inventory_id", "part_num", "color_id", "quantity", "is_spare"],
    )
    parts = parts[~parts["is_spare"].astype(str).str.lower().isin(["true", "t", "1"])]  # exclude spare parts

    bom = parts.merge(inv[["id", "set_num"]], left_on="inventory_id", right_on="id")
    if ignore_minifigs:                                          # "fig-xxxx" entries are single minifigures, not sets
        bom = bom[~bom["set_num"].astype(str).str.startswith("fig-")]
    if ignore_stickers:                                          # stickers cannot be recognized from a photo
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
    """Read a detection CSV: one row per detected brick (or with a quantity column).

    Columns: part_num (required), color_id (optional, blank if unknown),
             color (optional broad family such as "red", or "unknown"), quantity (optional).
    Rows with a blank color_id are kept: they can still be matched by color family
    (when `color` is known) or by shape only."""
    df = pd.read_csv(path, dtype={"part_num": str})
    if "quantity" not in df.columns:
        df["quantity"] = 1
    return _aggregate_owned(df, "quantity")


def detections_from_list(items):
    """items: a list such as [("3001", 4, 2), ...] = (part_num, color_id, quantity)."""
    return _aggregate_owned(pd.DataFrame(items, columns=["part_num", "color_id", "quantity"]), "quantity")


def _aggregate_owned(df, qty_col):
    df = df.copy()
    df["part_num"] = df["part_num"].astype(str).str.strip()
    if "color_id" not in df.columns:
        df["color_id"] = float("nan")
    if "color" not in df.columns:
        df["color"] = ""
    df["color"] = df["color"].fillna("").astype(str).str.strip().str.lower()
    out = df.groupby(["part_num", "color_id", "color"], as_index=False, dropna=False)[qty_col].sum()
    return out.rename(columns={qty_col: "have"})


# Step 3: Core matching
def _compare(bom, owned, use_color=True, color_map=None):
    """Compare each set's BOM with the detected parts.

    Pieces whose color cannot be used at this level (color unknown) are not dropped: they act as
    wildcards that can fill any color of the same part, and are counted in `unconfirmed`."""
    keys = ["part_num", "color_id"] if use_color else ["part_num"]
    b = bom.copy()
    b["part_num"] = b["part_num"].astype(str)
    o = owned.copy()
    o["part_num"] = o["part_num"].astype(str).str.strip()
    wild = None
    if use_color:
        cid = pd.to_numeric(o["color_id"], errors="coerce") if "color_id" in o.columns \
            else pd.Series(float("nan"), index=o.index)
        fam = o["color"].fillna("").astype(str).str.strip().str.lower() if "color" in o.columns \
            else pd.Series("", index=o.index)
        known_fam = ~fam.isin(["", "unknown", "nan", "none"])
        if color_map:
            # Treat similar colors as the same color, e.g. {71: 'gray', 72: 'gray'}
            def key(c, f):
                if pd.notna(c):
                    return str(color_map.get(int(c), int(c)))        # family of the exact color (or the id itself)
                return f if f not in ("", "unknown", "nan", "none") else None   # group_only -> use the family

            o["color_id"] = [key(c, f) for c, f in zip(cid, fam)]
            b["color_id"] = b["color_id"].map(lambda c: str(color_map.get(c, c)))
        else:
            o["color_id"] = cid
            o = o[cid.notna() | ~known_fam]                 # a family alone cannot fill an exact color: dropped
        wild = o[o["color_id"].isna()]                      # color completely unknown: matches by part only
        o = o[o["color_id"].notna()].copy()
        if not color_map:
            o["color_id"] = o["color_id"].astype(int)
    b = b.groupby(["set_num"] + keys, as_index=False)["need"].sum()
    o = o.groupby(keys, as_index=False)["have"].sum()

    # Match each set's required parts with the parts we detected
    m = b.merge(o[keys + ["have"]], on=keys, how="left")
    # Parts we don't have are NaN -> treat as 0
    m["have"] = m["have"].fillna(0)
    # Missing = required - owned (never negative)
    m["missing"] = (m["need"] - m["have"]).clip(lower=0)
    m["unconfirmed"] = 0.0
    if wild is not None and len(wild):
        # Detected parts with unknown color fill the remaining need of the same part, in any color
        pool = wild.groupby("part_num")["have"].sum()
        m = m.sort_values(["set_num", "part_num"] + keys[1:], kind="stable").reset_index(drop=True)
        before = m.groupby(["set_num", "part_num"])["missing"].cumsum() - m["missing"]
        avail = (m["part_num"].map(pool).fillna(0) - before).clip(lower=0)
        used = avail.where(avail < m["missing"], m["missing"])
        m["unconfirmed"] = used
        m["have"] = m["have"] + used
        m["missing"] = m["missing"] - used
    m["matched"] = m["need"] - m["missing"]
    return m


def _summary(bom, sets, owned, min_parts, use_color, color_map, supported_parts, min_coverage):
    """One row per set: total_need, total_missing, matched, match_rate (+ coverage info)."""
    b = bom
    cov = unsup = None
    if supported_parts is not None:
        # Only judge sets whose pieces are mostly parts the detector can recognize,
        # and only compare those recognizable parts.
        sup = {str(p) for p in supported_parts}
        b = bom.copy()
        b["part_num"] = b["part_num"].astype(str)
        is_sup = b["part_num"].isin(sup)
        total = b.groupby("set_num")["need"].sum()
        sup_total = b[is_sup].groupby("set_num")["need"].sum().reindex(total.index, fill_value=0)
        cov = sup_total / total
        unsup = total - sup_total
        keep = cov[cov >= min_coverage].index
        b = b[is_sup & b["set_num"].isin(keep)]

    m = _compare(b, owned, use_color, color_map)
    s = m.groupby("set_num").agg(
        total_need=("need", "sum"),
        total_missing=("missing", "sum"),
        matched=("matched", "sum"),
        unconfirmed=("unconfirmed", "sum"),
    ).reset_index()
    s["match_rate"] = (s["matched"] / s["total_need"]).round(3)
    if cov is not None:
        s["coverage"] = s["set_num"].map(cov).round(3)
        s["unsupported"] = s["set_num"].map(unsup).astype(int)   # pieces the detector cannot recognize
    s = s.merge(sets[["set_num", "name", "year", "img_url"]], on="set_num", how="left")
    return s[(s["total_need"] >= min_parts) & (s["matched"] > 0)]   # drop tiny sets and sets with no overlap


def recommend(bom, sets, owned, max_missing=3, min_parts=5, use_color=True,
              color_map=None, supported_parts=None, min_coverage=0.8):
    """Return two DataFrames: (direct_build, almost_there).

    supported_parts: if given (e.g. SUPPORTED_PARTS), only sets with at least `min_coverage`
        of their pieces in these classes are considered, and only these parts are compared.
        The `unsupported` column tells how many pieces of the set are not covered.
    color_map: optional {color_id: group} dict that merges similar colors before matching
        (see load_color_groups).
    """
    s = _summary(bom, sets, owned, min_parts, use_color, color_map, supported_parts, min_coverage)
    direct = s[s["total_missing"] == 0].sort_values("total_need", ascending=False)
    almost = s[(s["total_missing"] > 0) & (s["total_missing"] <= max_missing)] \
        .sort_values(["total_missing", "total_need"], ascending=[True, False])
    return direct.reset_index(drop=True), almost.reset_index(drop=True)


def closest_sets(bom, sets, owned, n=5, min_parts=5, use_color=True,
                 color_map=None, supported_parts=None, min_coverage=0.8):
    """Fallback when nothing is buildable: the n sets with the highest match rate."""
    s = _summary(bom, sets, owned, min_parts, use_color, color_map, supported_parts, min_coverage)
    s = s.sort_values(["match_rate", "total_need"], ascending=[False, False])
    return s.head(n).reset_index(drop=True)


def missing_parts(bom, owned, set_num, use_color=True, color_map=None, supported_parts=None):
    """Parts that a given set is missing (the shopping list)."""
    b = bom[bom["set_num"] == set_num]
    if supported_parts is not None:
        b = b[b["part_num"].astype(str).isin({str(p) for p in supported_parts})]
    m = _compare(b, owned, use_color, color_map)
    return m[m["missing"] > 0][["part_num"] + (["color_id"] if use_color else []) + ["need", "have", "missing"]] \
        .reset_index(drop=True)


# Extra families added on the recommender side (the detection module's palette does not include these
# older / common Rebrickable colors, but real sets use them): 6 Brown, 7 Light Gray, 8 Dark Gray.
EXTRA_COLOR_GROUPS = {6: "brown", 7: "gray", 8: "gray"}


def load_color_groups(path="data/color_mapping.csv", extra=EXTRA_COLOR_GROUPS):
    """Read the detection module's color_mapping.csv -> {color_id: color_group}.
    Colors whose group is 'unknown' are left out, so they can only match exactly.
    `extra` adds families for colors that are missing from the mapping file."""
    m = pd.read_csv(path, encoding="utf-8-sig")
    m = m[m["color_group"].astype(str).str.lower() != "unknown"]
    groups = dict(zip(m["color_id"].astype(int), m["color_group"].astype(str)))
    for cid, g in (extra or {}).items():
        groups.setdefault(int(cid), g)
    return groups


COLOR_LEVELS = ["exact", "same color family", "any color"]


def color_options(level, color_groups=None):
    """Keyword arguments (use_color, color_map) for one color-matching level."""
    if level == "exact":
        return dict(use_color=True, color_map=None)
    if level == "same color family":
        return dict(use_color=True, color_map=color_groups)
    return dict(use_color=False, color_map=None)          # "any color"


def recommend_tiers(bom, sets, owned, color_groups=None, max_missing=3, min_parts=5,
                    supported_parts=None, min_coverage=0.8):
    """Try three color-matching levels from strict to loose and merge the results.

    Returns (direct_build, almost_there). Each set appears once, in its best category
    (Directly Build beats Almost There), at the strictest color level where it qualifies.
    The column `color_match` says which level that was:
      exact              - part and exact color ID match
      same color family  - colors only need to be in the same family (e.g. both gray)
      any color          - only the part shape matters (the user would have to recolor)
    """
    levels = COLOR_LEVELS if color_groups else [COLOR_LEVELS[0], COLOR_LEVELS[2]]
    best = {}
    for rank, level in enumerate(levels):
        d, a = recommend(bom, sets, owned, max_missing=max_missing, min_parts=min_parts,
                         supported_parts=supported_parts, min_coverage=min_coverage,
                         **color_options(level, color_groups))
        for cat, df in ((0, d), (1, a)):
            for _, r in df.iterrows():
                if r["set_num"] not in best or (cat, rank) < best[r["set_num"]][0]:
                    row = r.copy()
                    row["color_match"] = level
                    best[r["set_num"]] = ((cat, rank), cat, row)
    cols = list(d.columns) + ["color_match"]

    def build(cat, sort_cols, ascending):
        rows = [row for (_, c, row) in best.values() if c == cat]
        out = pd.DataFrame(rows, columns=cols)
        if out.empty:
            return out
        out["_rank"] = out["color_match"].map(levels.index)
        out = out.sort_values(["_rank"] + sort_cols, ascending=[True] + ascending).drop(columns="_rank")
        return out.reset_index(drop=True)

    return (build(0, ["total_need"], [False]),
            build(1, ["total_missing", "total_need"], [True, False]))


def resolve_part_map(bom, classes=A_CLASSES):
    """{A's class name: Rebrickable part_num} for classes that Rebrickable writes differently."""
    have = set(bom["part_num"].astype(str))
    out = {}
    for p in classes:
        if p in have:
            continue
        for alt in RB_ALIASES.get(p, ()):
            if alt in have:
                out[p] = alt
                break
    return out


def check_part_ids(bom, classes=A_CLASSES):
    """Print whether each of A's 24 classes exists in the Rebrickable BOM."""
    have = set(bom["part_num"].astype(str))
    mapping = resolve_part_map(bom, classes)
    bad = 0
    for p in classes:
        if p in have:
            status = "ok"
        elif p in mapping:
            status = f"use {mapping[p]}"
        else:
            status, bad = "NOT FOUND", bad + 1
        print(f"  {p:<8} {status}")
    print(f"{len(classes) - bad}/{len(classes)} classes found in the BOM")
    return mapping


def items_to_owned(items, part_map=None):
    """Turn A's recognize() list into the owned table.

    items: [{"part": "3001", "color": "red", "color_id": 4, "color_status": "matched", ...}, ...]
    part "unknown" is not matched; it is only counted. A missing color_id (None / null / NaN) stays empty:
    0 is Black and is never used as "no color"."""
    part_map = part_map or {}
    rows, info = [], dict(bricks=len(items), recognized=0, unrecognized=0,
                          exact_color=0, family_only=0, color_unknown=0)
    for it in items:
        part = it.get("part")
        if part is None or str(part).strip().lower() in ("", "unknown", "none", "nan"):
            info["unrecognized"] += 1
            continue
        part = part_map.get(str(part), str(part))
        cid = it.get("color_id")
        cid = float("nan") if cid is None or pd.isna(cid) else int(cid)
        color = str(it.get("color") or "").strip().lower()
        info["recognized"] += 1
        if cid == cid:
            info["exact_color"] += 1
        elif color not in ("", "unknown", "nan", "none"):
            info["family_only"] += 1
        else:
            info["color_unknown"] += 1
        rows.append((part, cid, color, 1))
    df = pd.DataFrame(rows, columns=["part_num", "color_id", "color", "quantity"])
    owned = _aggregate_owned(df, "quantity") if len(df) else df.rename(columns={"quantity": "have"})
    return owned, info


def closest_sets_tiers(bom, sets, owned, color_groups=None, n=6, min_parts=5,
                       supported_parts=None, min_coverage=0.8):
    """Closest sets over all color levels; the label is the strictest level that gives the best match."""
    levels = COLOR_LEVELS if color_groups else [COLOR_LEVELS[0], COLOR_LEVELS[2]]
    best = {}
    for level in levels:
        opts = color_options(level, color_groups)
        s = _summary(bom, sets, owned, min_parts, opts["use_color"], opts["color_map"],
                     supported_parts, min_coverage)
        for _, r in s.iterrows():
            if r["set_num"] not in best or r["matched"] > best[r["set_num"]][0]:
                row = r.copy()
                row["color_match"] = level
                best[r["set_num"]] = (r["matched"], row)
    out = pd.DataFrame([v[1] for v in best.values()])
    if out.empty:
        return out
    return out.sort_values(["match_rate", "total_need"], ascending=[False, False]).head(n).reset_index(drop=True)


def match_sets(items, bom, sets, color_groups=None, part_map=None, max_missing=3, min_parts=10,
               supported_parts=SUPPORTED_PARTS, min_coverage=0.8, n_closest=6):
    """One call for the web app: A's recognize() list in, recommendations out.

    Returns a dict:
      direct, almost : DataFrames (columns include color_match and unconfirmed)
      closest        : DataFrame, the closest sets (use it when direct and almost are both empty)
      owned          : the aggregated detected parts
      summary        : bricks, recognized, unrecognized (part unknown), exact_color,
                       family_only, color_unknown
    Pieces with an unknown color still match by part number; they are counted in `unconfirmed`.
    Pieces whose part is unknown are not matched and appear only in summary["unrecognized"]."""
    part_map = resolve_part_map(bom) if part_map is None else part_map
    owned, info = items_to_owned(items, part_map)
    empty = pd.DataFrame()
    if owned.empty:
        return {"direct": empty, "almost": empty, "closest": empty, "owned": owned, "summary": info}
    direct, almost = recommend_tiers(bom, sets, owned, color_groups=color_groups, max_missing=max_missing,
                                     min_parts=min_parts, supported_parts=supported_parts,
                                     min_coverage=min_coverage)
    closest = closest_sets_tiers(bom, sets, owned, color_groups=color_groups, n=n_closest,
                                 min_parts=min_parts, supported_parts=supported_parts,
                                 min_coverage=min_coverage)
    return {"direct": direct, "almost": almost, "closest": closest, "owned": owned, "summary": info}


def run_recognize(path, bom, sets, color_groups=None, min_parts=5, min_coverage=0.5):
    """Try match_sets on a recognize_outputs.json file ({photo name: [items]})."""
    import json
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    pmap = resolve_part_map(bom)
    for name, items in data.items():
        res = match_sets(items, bom, sets, color_groups=color_groups, part_map=pmap,
                         min_parts=min_parts, min_coverage=min_coverage)
        s = res["summary"]
        print(f"\n{name}: {s['bricks']} bricks | recognized {s['recognized']} | unrecognized {s['unrecognized']}"
              f" | color: exact {s['exact_color']}, family only {s['family_only']}, unknown {s['color_unknown']}")
        for label, key in (("Directly Build", "direct"), ("Almost There", "almost")):
            df = res[key]
            print(f"  {label}: {len(df)} set(s)")
            if len(df):
                cols = ["set_num", "name", "total_need", "total_missing", "color_match", "unconfirmed"]
                print_table(df, [c for c in cols if c in df.columns], n=3)
        if res["direct"].empty and res["almost"].empty and len(res["closest"]):
            print("  Closest:")
            print_table(res["closest"], ["set_num", "name", "total_need", "total_missing", "color_match", "unconfirmed"], n=3)


def demo_candidates(bom, sets, supported_parts=SUPPORTED_PARTS, min_coverage=0.8,
                    min_parts=6, max_parts=30, n=15):
    """Sets that are good demo targets: small, and mostly made of recognizable parts."""
    b = bom.copy()
    b["part_num"] = b["part_num"].astype(str)
    is_sup = b["part_num"].isin({str(p) for p in supported_parts})
    total = b.groupby("set_num")["need"].sum()
    sup_total = b[is_sup].groupby("set_num")["need"].sum().reindex(total.index, fill_value=0)
    kinds = b[is_sup].groupby("set_num").size().reindex(total.index, fill_value=0)
    c = pd.DataFrame({"supported": sup_total, "coverage": (sup_total / total).round(3),
                      "unsupported": total - sup_total, "kinds": kinds}).reset_index()
    c = c[(c["coverage"] >= min_coverage) & (c["supported"] >= min_parts) & (c["supported"] <= max_parts)]
    c = c.merge(sets[["set_num", "name", "year"]], on="set_num", how="left")
    return c.sort_values(["coverage", "kinds"], ascending=[False, False]).head(n).reset_index(drop=True)


# Command-line demo
def print_table(df, cols, n=10):
    """Print a left-aligned table with a header row."""
    def fmt(v):
        if pd.isna(v):
            return ""                                   # e.g. a set that is missing from sets.csv
        if isinstance(v, (int, float)) and float(v).is_integer():
            return str(int(v))
        if isinstance(v, float):
            return f"{v:.2f}"
        return str(v)

    rows = [[fmt(v) for v in r] for r in df[cols].head(n).itertuples(index=False, name=None)]
    w = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    print("  ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    for r in rows:
        print("  ".join(r[i].ljust(w[i]) for i in range(len(cols))))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="BOM matching & set recommendation")
    ap.add_argument("detections", nargs="?", default="sample/detections_full.csv")
    ap.add_argument("--supported", action="store_true",
                    help="only consider the 24 part classes the detector knows")
    ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--min-parts", type=int, default=5, help="ignore sets smaller than this")
    ap.add_argument("--color-mode", choices=["exact", "family", "any", "tiers"], default="exact",
                    help="exact color ID / same color family / ignore color / all three levels")
    ap.add_argument("--no-color", action="store_true", help="same as --color-mode any")
    ap.add_argument("--color-mapping", default="data/color_mapping.csv")
    ap.add_argument("--candidates", action="store_true", help="list good demo sets and exit")
    ap.add_argument("--check-parts", action="store_true", help="check A's 24 part numbers against Rebrickable")
    ap.add_argument("--recognize", help="try match_sets on a recognize_outputs.json file")
    args = ap.parse_args()
    mode = "any" if args.no_color else args.color_mode

    bom, sets = load_bom()
    if args.check_parts:
        check_part_ids(bom)
        raise SystemExit
    if args.recognize:
        import os
        groups = load_color_groups(args.color_mapping) if os.path.exists(args.color_mapping) else None
        run_recognize(args.recognize, bom, sets, color_groups=groups,
                      min_parts=args.min_parts, min_coverage=args.min_coverage)
        raise SystemExit
    if args.candidates:
        print("\n[Demo candidates] small sets made mostly of the 24 supported parts")
        print_table(demo_candidates(bom, sets, min_coverage=args.min_coverage),
                    ["set_num", "name", "supported", "coverage", "unsupported", "kinds"], n=15)
        raise SystemExit

    groups = load_color_groups(args.color_mapping) if mode in ("family", "tiers") else None
    kw = dict(supported_parts=SUPPORTED_PARTS if args.supported else None,
              min_coverage=args.min_coverage, min_parts=args.min_parts)
    owned = load_detections(args.detections)

    if mode == "tiers":
        direct, almost = recommend_tiers(bom, sets, owned, color_groups=groups, **kw)
        extra = ["color_match", "unconfirmed"]
    else:
        level = {"exact": "exact", "family": "same color family", "any": "any color"}[mode]
        kw.update(color_options(level, groups))
        direct, almost = recommend(bom, sets, owned, **kw)
        extra = []
    if args.supported:
        extra = ["unsupported"] + extra

    print(f"\n[Directly Build] {len(direct)} set(s)")
    if direct.empty:
        print("(none)")
    else:
        print_table(direct, ["set_num", "name", "total_need"] + extra)

    print(f"\n[Almost There - missing 3 or fewer] {len(almost)} set(s)")
    if almost.empty:
        print("(none)")
    else:
        print_table(almost, ["set_num", "name", "total_need", "total_missing"] + extra)

        sn = almost.loc[0, "set_num"]
        lvl = almost.loc[0, "color_match"] if mode == "tiers" else None
        mkw = color_options(lvl, groups) if lvl else dict(use_color=kw["use_color"], color_map=kw["color_map"])
        print(f"\n[Missing parts for {sn}]" + (f" ({lvl})" if lvl else ""))
        print_table(missing_parts(bom, owned, sn, supported_parts=kw["supported_parts"], **mkw),
                    ["part_num"] + (["color_id"] if mkw["use_color"] else []) + ["need", "have", "missing"])

    if direct.empty and almost.empty and mode != "tiers":
        print("\n[Closest sets by match rate]")
        near = closest_sets(bom, sets, owned, **kw)
        if near.empty:
            print("(none)")
        else:
            print_table(near, ["set_num", "name", "total_need", "total_missing", "match_rate"])
