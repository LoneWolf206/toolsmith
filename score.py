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
        return {"repair_rate": 0.0, "damage_rate": 1.0, "error": "shape changed"}

    corrupted = set()
    for m in manifests:
        for r in m["rows"]:
            corrupted.add((r, m["col"]))

    repaired = damaged = n_clean = 0
    damage_by_col = {}
    for col in expected.columns:
        for r, (e, f) in enumerate(zip(expected[col], fixed[col])):
            if (r, col) in corrupted:
                repaired += same(e, f)
            else:
                n_clean += 1
                if not same(e, f):
                    damaged += 1
                    damage_by_col[col] = damage_by_col.get(col, 0) + 1

    return {
        "repair_rate": repaired / len(corrupted),
        "damage_rate": damaged / n_clean,
        "damage_by_col": damage_by_col,
    }


if __name__ == "__main__":
    from corrupt import load_clean, make_task
    clean = load_clean()
    plan = [("dates", "Order Date", 0.2),
            ("category_typos", "City", 0.2),
            ("missing_sentinel", "Sales", 0.1)]
    messy, manifests = make_task(clean, plan, seed=42)
    expected = build_expected(clean, manifests)

    print("Lazy agent:", score(expected, messy, manifests))
    print("Perfect agent:", score(expected, expected, manifests))