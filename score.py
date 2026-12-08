import numpy as np
import pandas as pd


def build_expected(clean_df, manifests):
    expected = clean_df.copy()
    for m in manifests:
        if m["type"] == "missing_sentinel":
            expected.loc[m["rows"], m["col"]] = np.nan
    return expected


def same(e, f):
    if pd.isna(e) and pd.isna(f):
        return True
    if pd.isna(e) or pd.isna(f):
        return False
    if isinstance(e, (float, np.floating)):
        if not isinstance(f, (int, float, np.number)):
            return False
        return abs(e - f) < 1e-6
    return e == f


def score(expected, fixed, manifests):
    if fixed.shape != expected.shape:
        return {"repair_rate": 0.0, "damage_rate": 1.0, "error": "shape changed",
                "repair_by_type": {}, "damage_by_col": {}}

    corrupted = {}                                   # (row, col) -> corruption type
    for m in manifests:
        for r in m["rows"]:
            corrupted[(r, m["col"])] = m["type"]

    repaired = damaged = n_clean = 0
    damage_by_col = {}
    type_total, type_fixed = {}, {}
    for col in expected.columns:
        for r, (e, f) in enumerate(zip(expected[col], fixed[col])):
            ctype = corrupted.get((r, col))
            if ctype:
                ok = same(e, f)
                repaired += ok
                type_total[ctype] = type_total.get(ctype, 0) + 1
                type_fixed[ctype] = type_fixed.get(ctype, 0) + ok
            else:
                n_clean += 1
                if not same(e, f):
                    damaged += 1
                    damage_by_col[col] = damage_by_col.get(col, 0) + 1

    return {
        "repair_rate": repaired / len(corrupted),
        "damage_rate": damaged / n_clean,
        "repair_by_type": {t: type_fixed[t] / type_total[t] for t in type_total},
        "damage_by_col": damage_by_col,
    }